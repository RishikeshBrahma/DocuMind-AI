"""Conservative completeness checks for explicit multi-source value questions."""
from __future__ import annotations

from dataclasses import dataclass
import re

from app.rag.citations import canonical_document_id


_CITATION = re.compile(
    r"\[\s*Doc(?:ument)?\s*([0-9a-fA-F][0-9a-fA-F-]*)\s*,?\s*Page\s*(\d+)\s*\]",
    re.IGNORECASE,
)
_SCALAR = re.compile(r"^[+-]?\d+(?:[.,]\d+)?%?$")
_MULTI_SOURCE_QUESTION = re.compile(
    r"\b(?:compare|comparison|between|across|disagree(?:ment)?|"
    r"conflict(?:ing)?|difference\w*|counts?|values|numbers|figures)\b",
    re.IGNORECASE,
)
_GENERIC_LABELS = {"field", "value", "metric", "result"}


@dataclass(frozen=True)
class SourceValue:
    """A simple scalar value explicitly paired with a field in a retrieved passage."""

    field: str
    value: str
    document_id: int | str
    page_number: int
    entity: str


@dataclass(frozen=True)
class SourceField:
    """An explicitly labeled field for an identified entity, with no scalar value."""

    field: str
    document_id: int | str
    page_number: int
    entity: str


@dataclass(frozen=True)
class ComparisonTarget:
    """An explicitly labeled entity/field present in at least two documents."""

    entity: str
    field: str
    document_ids: tuple[int | str, ...]
    source_pages: tuple[tuple[int | str, int], ...]


@dataclass(frozen=True)
class CompletenessResult:
    """Coverage and source-citation gaps for a detected comparison question."""

    claims: tuple[SourceValue, ...]
    missing_values: tuple[SourceValue, ...]
    missing_citations: tuple[SourceValue, ...]
    missing_source_values: tuple[SourceField, ...]

    @property
    def complete(self) -> bool:
        return not self.missing_values and not self.missing_citations and not self.missing_source_values


def check_multi_source_completeness(
    question: str, answer: str, passages: list[dict]
) -> CompletenessResult | None:
    """Check explicit multi-source questions against retrieved scalar table claims.

    Returns ``None`` outside the narrow supported contract: an explicit comparison
    or plural-values question with a field and entity named in the question, and
    explicit matching entity/field labels in at least two retrieved documents.
    A field-only mention in one source is retained as an unresolved source value;
    it is not treated as a known value or a conflict.
    """
    if not _MULTI_SOURCE_QUESTION.search(question):
        return None

    question_words = _words(question)
    entities = _entities_by_document(passages)
    fields = _retrieved_fields(passages, entities)
    claims = _retrieved_scalar_claims(passages, entities)

    # Group only explicit field labels under the same explicit entity label
    # named in the question. A shared number or field name alone is insufficient.
    field_groups: dict[tuple[str, str], list[SourceField]] = {}
    for source_field in fields:
        if (_words(source_field.entity).issubset(question_words)
                and _words(source_field.field).issubset(question_words)):
            key = (_normalize(source_field.entity), _normalize(source_field.field))
            field_groups.setdefault(key, []).append(source_field)

    active_groups = {
        key for key, group in field_groups.items()
        if len({canonical_document_id(item.document_id) for item in group}) >= 2
        and any(
            _normalize(claim.entity) == key[0] and _normalize(claim.field) == key[1]
            for claim in claims
        )
    }
    if not active_groups:
        return None

    relevant = tuple(
        claim for claim in claims
        if (_normalize(claim.entity), _normalize(claim.field)) in active_groups
    )
    relevant_fields = tuple(
        source_field for key in active_groups for source_field in field_groups[key]
    )
    valued_documents = {
        (_normalize(claim.entity), _normalize(claim.field), canonical_document_id(claim.document_id))
        for claim in relevant
    }
    missing_source_values = tuple({
        (item.field, item.document_id, item.page_number, item.entity): item
        for item in relevant_fields
        if (_normalize(item.entity), _normalize(item.field), canonical_document_id(item.document_id))
        not in valued_documents
    }.values())

    prose = _CITATION.sub("", answer)
    missing_values: list[SourceValue] = []
    missing_citations: list[SourceValue] = []
    citation_segments = _citation_segments(answer)

    for claim in relevant:
        value_pattern = _scalar_pattern(claim.value)
        if not value_pattern.search(prose):
            missing_values.append(claim)
        if not any(
            canonical_document_id(document_id) == canonical_document_id(claim.document_id)
            and page_number == claim.page_number
            and value_pattern.search(segment)
            for document_id, page_number, segment in citation_segments
        ):
            missing_citations.append(claim)

    return CompletenessResult(
        claims=relevant,
        missing_values=tuple(missing_values),
        missing_citations=tuple(missing_citations),
        missing_source_values=missing_source_values,
    )


def find_multi_source_comparison_targets(
    question: str, passages: list[dict]
) -> tuple[ComparisonTarget, ...]:
    """Find conservative entity/field targets suitable for table evidence lookup.

    A target requires a comparison-style question, an explicit ``Entity:`` label,
    and that same labeled field in at least two retrieved documents. This is used
    only to expand table evidence in those already-retrieved documents.
    """
    if not _MULTI_SOURCE_QUESTION.search(question):
        return ()

    question_words = _words(question)
    entities = _entities_by_document(passages)
    fields = _retrieved_fields(passages, entities)
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for source_field in fields:
        if (_words(source_field.entity).issubset(question_words)
                and _words(source_field.field).issubset(question_words)):
            key = (_normalize(source_field.entity), _normalize(source_field.field))
            group = grouped.setdefault(key, {
                "entity": source_field.entity,
                "field": source_field.field,
                "document_ids": set(),
                "source_pages": set(),
            })
            group["document_ids"].add(canonical_document_id(source_field.document_id))
            group["source_pages"].add((canonical_document_id(source_field.document_id), source_field.page_number))

    targets = []
    for group in grouped.values():
        document_ids = tuple(sorted(group["document_ids"]))
        if len(document_ids) >= 2:
            targets.append(ComparisonTarget(
                entity=group["entity"],
                field=group["field"],
                document_ids=document_ids,
                source_pages=tuple(sorted(group["source_pages"])),
            ))
    return tuple(targets)


def _entities_by_document(passages: list[dict]) -> dict[str, str]:
    """Map each passage's canonical document id to its single explicit entity label."""
    candidates: dict[str, set[str]] = {}
    for passage in passages:
        if not isinstance(passage, dict) or not isinstance(passage.get("document_id"), (int, str)):
            continue
        text = passage.get("text")
        if not isinstance(text, str):
            continue
        for match in re.finditer(r"^\s*Entity\s*:\s*(.*?)\s*$", text, re.IGNORECASE | re.MULTILINE):
            entity = match.group(1).strip()
            if entity:
                candidates.setdefault(
                    canonical_document_id(passage["document_id"]), set()
                ).add(_normalize(entity))
    # Conflicting entity labels for one document are ambiguous and cannot be merged.
    return {
        document_id: next(iter(labels))
        for document_id, labels in candidates.items()
        if len(labels) == 1
    }


def _retrieved_fields(passages: list[dict], entities: dict[str, str]) -> tuple[SourceField, ...]:
    fields: dict[tuple[str, str, int], SourceField] = {}
    for passage in passages:
        if not isinstance(passage, dict):
            continue
        document_id = passage.get("document_id")
        page_number = passage.get("page_number")
        text = passage.get("text")
        entity = (
            entities.get(canonical_document_id(document_id))
            if isinstance(document_id, (int, str)) else None
        )
        if (entity is None or type(page_number) is not int or not isinstance(text, str)):
            continue
        labels = {field for field, _ in _field_value_pairs(text)}
        for line in text.splitlines():
            label = line.strip().strip("|").strip()
            if ":" not in label and "|" not in label and _is_field(label):
                labels.add(label)
        for label in labels:
            key = (_normalize(label), canonical_document_id(document_id), page_number)
            fields[key] = SourceField(label, canonical_document_id(document_id), page_number, entity)
    return tuple(fields.values())


def _retrieved_scalar_claims(
    passages: list[dict], entities: dict[str, str] | None = None
) -> tuple[SourceValue, ...]:
    entities = entities or _entities_by_document(passages)
    claims: dict[tuple[str, str, str, int], SourceValue] = {}
    for passage in passages:
        if not isinstance(passage, dict):
            continue
        document_id = passage.get("document_id")
        page_number = passage.get("page_number")
        entity = (
            entities.get(canonical_document_id(document_id))
            if isinstance(document_id, (int, str)) else None
        )
        if not isinstance(document_id, (int, str)) or type(page_number) is not int:
            continue
        if entity is None:
            continue
        text = passage.get("text")
        if not isinstance(text, str):
            continue
        for field, value in _field_value_pairs(text):
            key = (_normalize(field), value.casefold(), canonical_document_id(document_id), page_number)
            claims[key] = SourceValue(field, value, canonical_document_id(document_id), page_number, entity)
    return tuple(claims.values())


def _field_value_pairs(text: str) -> tuple[tuple[str, str], ...]:
    """Read only explicit two-cell, key:value, or adjacent label/scalar rows."""
    rows: list[tuple[str, str]] = []
    lines = [line.strip().strip("|").strip() for line in text.splitlines()]
    for line in lines:
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) == 2 and _is_field(cells[0]) and _SCALAR.fullmatch(cells[1]):
            rows.append((cells[0], cells[1]))
        else:
            match = re.fullmatch(r"([A-Za-z][A-Za-z _-]{0,39})\s*:\s*(\S+)", line)
            if match and _is_field(match.group(1)) and _SCALAR.fullmatch(match.group(2)):
                rows.append((match.group(1), match.group(2)))

    for label, value in zip(lines, lines[1:]):
        if _is_field(label) and _SCALAR.fullmatch(value):
            rows.append((label, value))
    return tuple(rows)


def _is_field(value: str) -> bool:
    normalized = _normalize(value)
    return (bool(normalized) and normalized not in _GENERIC_LABELS
            and any(char.isalpha() for char in normalized) and len(normalized) <= 40)


def _words(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _scalar_pattern(value: str) -> re.Pattern:
    return re.compile(rf"(?<![\w]){re.escape(value)}(?![\w])", re.IGNORECASE)


def _citation_segments(answer: str) -> tuple[tuple[int | str, int, str], ...]:
    """Associate each citation with the prose since the preceding citation."""
    matches = list(_CITATION.finditer(answer))
    segments = []
    previous_end = 0
    for match in matches:
        segments.append((canonical_document_id(match.group(1)), int(match.group(2)), answer[previous_end:match.start()]))
        previous_end = match.end()
    return tuple(segments)
