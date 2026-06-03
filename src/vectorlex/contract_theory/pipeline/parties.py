"""Party resolution.

Identifies the distinct parties to a contract and the surface forms used to
refer to them across the document. Output feeds attribution: every clause's
beneficiary/obligated/risk_bearer references a party_id, so getting party
canonicalization right is load-bearing.

Approach:
  1. Pick a representative sample of text. By preference: the concatenation
     of the first ~3 clauses (almost always the recital + the start of
     Section 1, which is where parties are formally defined).
  2. Single LLM call returns canonical_name, role, surface_forms, and
     is_counterparty per party.
  3. Returned PartyResolution is unpersisted. Caller is responsible for
     db.parties.insert_parties.

Notes:
  - Three clauses of input is enough on a well-segmented contract. If
     segmentation is poor we fall back to full_text[:5000].
  - We trust the LLM's surface_forms list. A later pass could scan all clause
     bodies for additional aliases, but for v1 the recital's defined terms
     cover almost all real cases.
"""

from __future__ import annotations

import json
import logging
import uuid

from ...core.config import settings as core_settings
from ...core.db.documents import get_document
from ...core.llm.client import get_client
from ...core.llm.json_repair import safe_parse
from ..models.clauses import Clause
from ..models.parties import Party, PartyResolution
from ..prompts import PARTY_RESOLUTION_PROMPT

logger = logging.getLogger(__name__)


_SAMPLE_CLAUSE_COUNT = 3
_FALLBACK_TEXT_CHARS = 5_000


def resolve_parties(
    document_id: str,
    clauses: list[Clause] | None = None,
    full_text: str | None = None,
) -> PartyResolution:
    """Identify the distinct parties to a contract.

    If clauses is provided, the text of the first 3 clauses is used as the LLM
    sample. Otherwise, full_text[:5000] is used. If neither is provided, the
    document is loaded from the DB and its full_text is used.

    Returns an unpersisted PartyResolution. Caller persists via
    db.parties.insert_parties.
    """
    sample = _build_sample(document_id, clauses, full_text)
    if not sample.strip():
        logger.warning("Empty sample for party resolution on %s", document_id)
        return PartyResolution(document_id=document_id, parties=[])

    parties = _call_llm(sample, document_id)
    return PartyResolution(document_id=document_id, parties=parties)


def _build_sample(
    document_id: str,
    clauses: list[Clause] | None,
    full_text: str | None,
) -> str:
    if clauses:
        head = clauses[:_SAMPLE_CLAUSE_COUNT]
        sample = "\n\n".join((c.text or "").strip() for c in head if c.text)
        if sample.strip():
            return sample[:_FALLBACK_TEXT_CHARS]

    if full_text:
        return full_text[:_FALLBACK_TEXT_CHARS]

    doc = get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")
    text = doc.get("full_text") or ""
    return text[:_FALLBACK_TEXT_CHARS]


def _call_llm(sample: str, document_id: str) -> list[Party]:
    """One-shot LLM call. Returns Party objects with id=None (caller assigns
    on insert).
    """
    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": PARTY_RESOLUTION_PROMPT},
            {"role": "user", "content": sample},
        ],
        response_format={"type": "json_object"},
        max_tokens=core_settings.max_tokens,
        temperature=0,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = safe_parse(raw)
    raw_parties = parsed.get("parties")
    if not isinstance(raw_parties, list):
        logger.warning(
            "Party resolution returned no parties array for %s; keys=%s",
            document_id,
            list(parsed.keys()),
        )
        return []

    out: list[Party] = []
    seen_canonical: set[str] = set()
    for p in raw_parties:
        if not isinstance(p, dict):
            continue
        canonical = (p.get("canonical_name") or "").strip()
        if not canonical:
            continue
        if canonical.lower() in seen_canonical:
            continue
        seen_canonical.add(canonical.lower())

        role = (p.get("role") or "unknown").strip().lower() or "unknown"
        surfaces_raw = p.get("surface_forms") or []
        if not isinstance(surfaces_raw, list):
            surfaces_raw = []
        surface_forms = _normalize_surface_forms(canonical, surfaces_raw)
        is_counterparty = p.get("is_counterparty")
        if is_counterparty is None:
            is_counterparty = True

        out.append(
            Party(
                id=str(uuid.uuid4()),
                document_id=document_id,
                canonical_name=canonical,
                role=role,
                surface_forms=surface_forms,
                is_counterparty=bool(is_counterparty),
            )
        )
    return out


def _normalize_surface_forms(canonical: str, surfaces: list) -> list[str]:
    """Strip, dedupe (case-insensitive), guarantee the canonical_name is included."""
    seen: dict[str, str] = {}
    # Always include the canonical name as a surface form
    seen[canonical.lower()] = canonical
    for s in surfaces:
        if not isinstance(s, str):
            continue
        v = s.strip()
        if not v:
            continue
        key = v.lower()
        if key not in seen:
            seen[key] = v
    return list(seen.values())
