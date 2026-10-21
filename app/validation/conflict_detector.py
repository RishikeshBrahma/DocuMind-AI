"""Detect field disagreements only between records for the same entity."""
import hashlib
import json
from typing import Any

from loguru import logger


class ConflictDetector:
    """Compare original extraction claims and retain their source context."""

    COMPARABLE_FIELDS = [
        "title", "authors", "abstract", "publication_date", "doi",
        "key_findings", "conclusions", "methodology", "trial_id",
        "patent_number", "sponsor", "condition", "intervention",
        "primary_outcome", "enrollment", "assignee",
    ]
    IDENTITY_FIELDS = ("doi", "trial_id", "patent_number")
    ENTITY_FIELD = "entity"

    def detect(
        self,
        extractions: list,
        *,
        documents: dict[int, Any] | None = None,
        contexts: dict[int, dict] | None = None,
        resolutions: dict[str, dict] | None = None,
    ) -> list[dict]:
        """Return field conflicts, keeping the legacy list-only interface."""
        conflicts, _ = self.detect_with_ambiguities(
            extractions, documents=documents, contexts=contexts, resolutions=resolutions
        )
        return conflicts

    def detect_with_ambiguities(
        self,
        extractions: list,
        *,
        documents: dict[int, Any] | None = None,
        contexts: dict[int, dict] | None = None,
        resolutions: dict[str, dict] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Return conflicts and pairs whose identity signals contradict.

        Identity precedence is exact shared stable identifier, then exact
        explicit ``entity`` label, then exact title only if no entity or
        identifier signal contradicts. Equal field names or values never imply
        identity. Matching entity labels can keep a pair together despite
        different stable IDs, but those disagreements are attached to every
        resulting claim conflict and retained in the identity evidence.
        """
        documents = documents or {}
        contexts = contexts or {}
        resolutions = resolutions or {}
        conflicts = []
        ambiguities = []
        for index, first in enumerate(extractions):
            for second in extractions[index + 1:]:
                if first.document_id == second.document_id:
                    continue
                raw_a = contexts.get(first.id, {}).get("raw_extracted_data", first.extracted_data)
                raw_b = contexts.get(second.id, {}).get("raw_extracted_data", second.extracted_data)
                identity = self._identity_decision(raw_a, raw_b)
                if identity["status"] == "ambiguous":
                    ambiguities.append(self._ambiguity_record(
                        first, second, documents, contexts, identity
                    ))
                    continue
                if not identity["matched"]:
                    continue
                for field in self.COMPARABLE_FIELDS:
                    value_a, value_b = raw_a.get(field), raw_b.get(field)
                    if not self._different(value_a, value_b):
                        continue
                    context_a, context_b = contexts.get(first.id, {}), contexts.get(second.id, {})
                    claim_a = self._claim(first, value_a, documents, context_a, field)
                    claim_b = self._claim(second, value_b, documents, context_b, field)
                    conflict_id = self._conflict_id(identity["entity_key"], field, claim_a, claim_b)
                    resolution = resolutions.get(conflict_id)
                    conflicts.append({
                        "conflict_id": conflict_id,
                        "entity_key": identity["entity_key"],
                        "identity_status": identity["status"],
                        "identity_evidence": self._identity_evidence(
                            first, second, documents, contexts
                        ),
                        "identity_ambiguities": identity["signals"],
                        "field": field,
                        "conflict_type": "value_mismatch" if not isinstance(value_a, list) else "list_mismatch",
                        "status": "resolved" if resolution else "unresolved",
                        "claims": [claim_a, claim_b],
                        # Keep the original response keys for clients already using them.
                        "document_a": claim_a["document_id"], "value_a": value_a,
                        "document_b": claim_b["document_id"], "value_b": value_b,
                        "resolution": resolution,
                    })
                    if isinstance(value_a, list) and isinstance(value_b, list):
                        set_a = {self._canonical(value) for value in value_a}
                        set_b = {self._canonical(value) for value in value_b}
                        conflicts[-1]["only_in_a"] = sorted(set_a - set_b)
                        conflicts[-1]["only_in_b"] = sorted(set_b - set_a)
        logger.info("Conflict detection: {} conflicts and {} identity ambiguities found",
                    len(conflicts), len(ambiguities))
        return conflicts, ambiguities

    def _entity_key(self, data_a: dict, data_b: dict) -> str | None:
        """Compatibility helper returning a key only for an unambiguous match."""
        decision = self._identity_decision(data_a, data_b)
        return decision["entity_key"] if decision["matched"] else None

    def _identity_decision(self, data_a: dict, data_b: dict) -> dict:
        title_a, title_b = self._canonical(data_a.get("title")), self._canonical(data_b.get("title"))
        entity_a = self._explicit_entity(data_a)
        entity_b = self._explicit_entity(data_b)
        ids_a = self._stable_identifiers(data_a)
        ids_b = self._stable_identifiers(data_b)
        shared_ids = [field for field in self.IDENTITY_FIELDS
                      if ids_a.get(field) and ids_a.get(field) == ids_b.get(field)]
        differing_ids = [field for field in self.IDENTITY_FIELDS
                         if ids_a.get(field) and ids_b.get(field) and ids_a[field] != ids_b[field]]
        entity_disagrees = bool(entity_a and entity_b and entity_a != entity_b)
        signals = []
        for field in differing_ids:
            signals.append({"type": "stable_identifier_disagreement", "field": field,
                            "value_a": data_a.get(field), "value_b": data_b.get(field)})
        if entity_disagrees:
            signals.append({"type": "explicit_entity_disagreement", "field": self.ENTITY_FIELD,
                            "value_a": data_a.get(self.ENTITY_FIELD),
                            "value_b": data_b.get(self.ENTITY_FIELD)})

        if shared_ids:
            # A matching stable identifier is the strongest identity signal,
            # but contradictory secondary signals remain visible.
            field = shared_ids[0]
            return {"matched": True, "entity_key": f"{field}:{ids_a[field]}",
                    "status": "shared_identifier_with_conflicting_signals" if signals else "shared_identifier",
                    "signals": signals}

        if entity_a and entity_a == entity_b:
            return {"matched": True, "entity_key": f"entity:{entity_a}",
                    "status": "explicit_entity_match_with_identifier_disagreement" if signals
                    else "explicit_entity_match", "signals": signals}

        same_title = bool(title_a and title_a == title_b)
        if same_title and (differing_ids or entity_disagrees):
            if entity_disagrees:
                reason = "identical titles but explicit entity labels disagree"
            else:
                reason = "identical titles but stable identifiers disagree"
            return {"matched": False, "entity_key": None, "status": "ambiguous",
                    "reason": reason, "signals": signals}

        if same_title:
            return {"matched": True, "entity_key": f"title:{title_a}",
                    "status": "title_match_without_conflicting_identifiers", "signals": []}

        return {"matched": False, "entity_key": None, "status": "distinct", "signals": []}

    def _explicit_entity(self, data: dict) -> str:
        value = data.get(self.ENTITY_FIELD)
        return self._canonical(value) if isinstance(value, str) else ""

    def _stable_identifiers(self, data: dict) -> dict[str, str]:
        return {field: self._canonical(data.get(field)) for field in self.IDENTITY_FIELDS
                if self._canonical(data.get(field))}

    def _identity_evidence(self, first, second, documents, contexts) -> list[dict]:
        return [self._identity_source(extraction, documents, contexts)
                for extraction in (first, second)]

    def _identity_source(self, extraction, documents, contexts) -> dict:
        context = contexts.get(extraction.id, {})
        raw = context.get("raw_extracted_data", extraction.extracted_data or {})
        provenance = context.get("provenance", {})
        document = documents.get(extraction.document_id)
        fields = ("title", self.ENTITY_FIELD, *self.IDENTITY_FIELDS)
        return {
            "document_id": extraction.document_id,
            "filename": getattr(document, "filename", None),
            "signals": {
                field: {
                    "value": raw.get(field),
                    "page_number": provenance.get(field, {}).get("page_number"),
                    "evidence_snippet": provenance.get(field, {}).get("evidence_snippet"),
                    "verification_status": provenance.get(field, {}).get("verification_status", "unavailable"),
                }
                for field in fields if raw.get(field) is not None
            },
        }

    def _ambiguity_record(self, first, second, documents, contexts, identity: dict) -> dict:
        evidence = self._identity_evidence(first, second, documents, contexts)
        payload = json.dumps(sorted([first.document_id, second.document_id]), separators=(",", ":"))
        ambiguity_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return {
            "ambiguity_id": ambiguity_id,
            "status": "ambiguous",
            "reason": identity["reason"],
            "signals": identity["signals"],
            "documents": evidence,
        }

    def _different(self, value_a: Any, value_b: Any) -> bool:
        if value_a is None or value_b is None:
            return False
        return self._canonical(value_a) != self._canonical(value_b)

    def _canonical(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            value = sorted(self._canonical(item) for item in value)
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, dict):
            return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).casefold()
        return str(value).strip().casefold()

    def _claim(self, extraction, value, documents, context, field) -> dict:
        document = documents.get(extraction.document_id)
        provenance = context.get("provenance", {}).get(field, {})
        current_data = extraction.extracted_data or {}
        reviewed_value = current_data.get(field) if current_data.get(field) != value else None
        return {
            "document_id": extraction.document_id,
            "filename": getattr(document, "filename", None),
            "value": value,
            "reviewed_value": reviewed_value,
            "review_status": getattr(extraction, "review_status", "pending"),
            "page_number": provenance.get("page_number"),
            "evidence_snippet": provenance.get("evidence_snippet"),
            "verification_status": provenance.get("verification_status", "unavailable"),
            "reviewed_page_number": provenance.get("reviewed_page_number"),
            "reviewed_evidence_snippet": provenance.get("reviewed_evidence_snippet"),
            "reviewed_verification_status": provenance.get("reviewed_verification_status"),
        }

    def _conflict_id(self, entity_key: str, field: str, claim_a: dict, claim_b: dict) -> str:
        identities = sorted([
            (claim_a["document_id"], self._canonical(claim_a["value"])),
            (claim_b["document_id"], self._canonical(claim_b["value"])),
        ])
        payload = json.dumps([entity_key, field, identities], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
