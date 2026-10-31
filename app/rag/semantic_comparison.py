"""Conservative, evidence-linked value comparison for document versions."""
from datetime import date
from decimal import Decimal, InvalidOperation
import re
import unicodedata


_ENTITY_HEADERS = {"entity", "property", "building", "floor", "level", "location", "asset", "site", "block"}
_FIELD_ALIASES = {
    "ws": "workstations", "workstation": "workstations", "workstations": "workstations",
    "sq ft": "area", "sqft": "area", "square feet": "area", "square foot": "area",
    "sqm": "area", "m2": "area", "square meters": "area", "square metres": "area",
    "price": "currency amount", "amount": "currency amount", "cost": "currency amount",
    "date": "date", "report date": "report date", "publication date": "report date",
    "percent": "percentage", "percentage": "percentage", "rate": "percentage",
}
_UNITS = {
    "workstation": ("workstations", Decimal(1)), "workstations": ("workstations", Decimal(1)),
    "ws": ("workstations", Decimal(1)), "work station": ("workstations", Decimal(1)),
    "sqft": ("m2", Decimal("0.09290304")), "sq ft": ("m2", Decimal("0.09290304")),
    "square feet": ("m2", Decimal("0.09290304")), "sqm": ("m2", Decimal(1)),
    "m2": ("m2", Decimal(1)), "square meters": ("m2", Decimal(1)),
    "square metres": ("m2", Decimal(1)), "acre": ("m2", Decimal(4046.8564224)),
    "acres": ("m2", Decimal(4046.8564224)),
    "%": ("percent", Decimal(1)), "percent": ("percent", Decimal(1)),
    "percentage": ("percent", Decimal(1)),
}
_NUMBER_UNIT = re.compile(
    r"(?P<currency>\$|€|£|USD|EUR|GBP)?\s*(?P<number>-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent(?:age)?|workstations?|ws|sq\s*ft|sqft|square feet|"
    r"sqm|m2|square meters|square metres|acres?)?\b", re.I
)


def _label(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    text = re.sub(r"\b(?:reported|total|number of)\b", "", text)
    text = re.sub(r"[^a-z0-9% ]+", " ", text)
    text = " ".join(text.split())
    return _FIELD_ALIASES.get(text, text)


def _entity(value: object, fallback: str) -> str:
    text = _label(value) or _label(fallback)
    floor = re.fullmatch(r"(?:floor|level)\s*(\d+|one|two|three|four|five|ground|basement)", text)
    if floor:
        ordinal = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                   "ground": "0", "basement": "-1"}
        return f"floor:{ordinal.get(floor.group(1), floor.group(1))}"
    return text


def _date_value(text: str) -> str | None:
    for pattern in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y",
                    "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"):
        try:
            from datetime import datetime
            return datetime.strptime(text.strip(), pattern).date().isoformat()
        except ValueError:
            continue
    return None


def normalize_value(value: object, field: str) -> tuple[str | None, Decimal | None, str | None]:
    """Return display-normalized value, numeric value for deltas, and unit key."""
    original = str(value or "").strip()
    if not original:
        return None, None, None
    parsed_date = _date_value(original)
    if parsed_date:
        return parsed_date, None, "date"
    match = _NUMBER_UNIT.search(original)
    if not match:
        return _label(original), None, None
    try:
        amount = Decimal(match.group("number").replace(",", ""))
    except InvalidOperation:
        return _label(original), None, None
    currency = match.group("currency")
    unit = (match.group("unit") or "").casefold().replace("  ", " ").strip()
    if currency:
        currency_key = {"$": "USD", "€": "EUR", "£": "GBP"}.get(currency, currency.upper())
        return f"{currency_key} {amount.normalize()}", amount, currency_key
    if unit in _UNITS:
        key, factor = _UNITS[unit]
        amount *= factor
        return f"{amount.normalize()} {key}", amount, key
    if _label(field) == "percentage":
        return f"{amount.normalize()} percent", amount, "percent"
    return str(amount.normalize()), amount, "number"


def _facts(document) -> tuple[dict, set]:
    """Extract explicit table cells and labeled lines, retaining exact evidence."""
    metadata = document.doc_metadata or {}
    pages = metadata.get("pages") or []
    fallback_name = getattr(document, "filename", "document")
    facts: dict[tuple[str, str], list[dict]] = {}
    comparable_tables: set[tuple[str, str]] = set()
    for page in pages:
        page_number = page.get("page_number")
        if not isinstance(page_number, int) or page_number < 1:
            continue
        for table_index, table in enumerate(page.get("tables") or [], start=1):
            headers = [str(value or "").strip() for value in table.get("headers") or []]
            rows = table.get("rows") or []
            if len(headers) < 2:
                continue
            entity_index = next((index for index, name in enumerate(headers)
                                 if _label(name) in _ENTITY_HEADERS), None)
            schema = "|".join(_label(name) for index, name in enumerate(headers) if index != entity_index)
            for row_index, row in enumerate(rows):
                cells = [str(value or "").strip() for value in row]
                if len(cells) != len(headers):
                    continue
                entity = _entity(cells[entity_index], fallback_name) if entity_index is not None else _entity(fallback_name, fallback_name)
                for index, (header, raw_value) in enumerate(zip(headers, cells)):
                    if index == entity_index or not raw_value:
                        continue
                    field = _label(header)
                    if not field:
                        continue
                    evidence = " | ".join(cells)
                    fact = {"field": field, "entity": entity, "value": raw_value,
                            "document_id": str(document.id), "document_name": fallback_name,
                            "version_number": getattr(document, "version_number", 1) or 1,
                            "page_number": page_number,
                            "table_id": table.get("table_index", table_index),
                            "passage_id": f"table-{table_index}-row-{row_index + 1}",
                            "evidence": evidence}
                    facts.setdefault((entity, field), []).append(fact)
                    comparable_tables.add((field, schema))
        text = page.get("text") or ""
        for line in text.splitlines():
            clean = line.strip(" -*\t")
            match = re.match(r"(?P<label>[A-Za-z][A-Za-z0-9 /_-]{1,48})\s*[:=]\s*(?P<value>\S.*)$", clean)
            if not match:
                continue
            field = _label(match.group("label"))
            value = match.group("value").strip()
            if not field or not value:
                continue
            fact = {"field": field, "entity": _entity(fallback_name, fallback_name),
                    "value": value, "document_id": str(document.id), "document_name": fallback_name,
                    "version_number": getattr(document, "version_number", 1) or 1,
                    "page_number": page_number, "table_id": None,
                    "passage_id": f"page-{page_number}-text", "evidence": clean}
            facts.setdefault((fact["entity"], field), []).append(fact)
    return facts, comparable_tables


def compare_document_versions(previous, newer) -> dict:
    """Compare exact values only when both evidence identity and field align."""
    old_facts, old_tables = _facts(previous)
    new_facts, new_tables = _facts(newer)
    changes = []
    old_keys, new_keys = set(old_facts), set(new_facts)
    old_fields = {field for _, field in old_keys}
    new_fields = {field for _, field in new_keys}
    common_table_fields = {field for field, schema in old_tables & new_tables}

    def emit(key, classification, old=None, new=None, explanation=""):
        old = old or {}
        new = new or {}
        old_norm = normalize_value(old.get("value"), key[1]) if old else (None, None, None)
        new_norm = normalize_value(new.get("value"), key[1]) if new else (None, None, None)
        delta = None
        if old_norm[1] is not None and new_norm[1] is not None and old_norm[2] == new_norm[2]:
            delta = str((new_norm[1] - old_norm[1]).normalize())
        changes.append({
            "entity": key[0], "field": key[1], "classification": classification,
            "previous_value": old.get("value"), "new_value": new.get("value"),
            "previous_normalized_value": old_norm[0], "new_normalized_value": new_norm[0],
            "difference": delta, "explanation": explanation,
            "previous_source": old or None, "new_source": new or None,
        })

    for key in sorted(old_keys | new_keys):
        olds, news = old_facts.get(key, []), new_facts.get(key, [])
        if olds and news:
            old_norms = {normalize_value(item["value"], key[1])[0] for item in olds}
            new_norms = {normalize_value(item["value"], key[1])[0] for item in news}
            if len(old_norms) != 1 or len(new_norms) != 1:
                emit(key, "Unable to determine", olds[0], news[0], "The source contains conflicting values for this entity and field.")
            elif old_norms == new_norms:
                emit(key, "Unchanged", olds[0], news[0], "Values are equivalent after conservative normalization.")
            else:
                old_unit = normalize_value(olds[0]["value"], key[1])[2]
                new_unit = normalize_value(news[0]["value"], key[1])[2]
                if old_unit and new_unit and old_unit == new_unit:
                    emit(key, "Modified", olds[0], news[0], "The aligned field changed between the cited versions.")
                else:
                    emit(key, "Unable to determine", olds[0], news[0], "The values use incompatible or unrecognized units.")
        elif olds:
            classification = "Removed" if key[1] in common_table_fields else "Unable to determine"
            reason = "The comparable table in the newer version omits this row." if classification == "Removed" else "The newer source does not establish that this value was removed."
            emit(key, classification, olds[0], explanation=reason)
        elif news:
            classification = "Added" if key[1] in common_table_fields else "Unable to determine"
            reason = "The comparable table in the previous version omits this row." if classification == "Added" else "The previous source does not establish that this value was newly added."
            emit(key, classification, new=news[0], explanation=reason)

    return {"method": "explicit table-cell and labeled-text alignment with conservative unit normalization",
            "changes": changes,
            "summary": f"Compared {len(old_keys)} previous and {len(new_keys)} new entity-field values; unestablished absences are marked Unable to determine."}
