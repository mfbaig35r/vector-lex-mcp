"""Clause attribution.

For each clause, identify which party is the beneficiary, which is obligated,
which bears the risk, and which party the clause favors overall. The
favorability_delta in [0, 1] is the magnitude of the asymmetry.

This is the most consequential LLM call in the contract-theory pipeline. The
ContractProfile's per-party scoring is computed from attributions.

Design:
  - Batched LLM calls (default 10 clauses per batch) to control latency.
  - Each batch payload includes the FULL party list so the LLM can resolve
    surface forms to party_ids.
  - Clause text is clamped to ~2000 chars for the LLM (full text stays on the
    Clause model).
  - On batch failure, the affected clauses get neutral attributions (all None,
    delta=0) so downstream validation can flag them as missing.
  - LLM-returned party_ids are validated against the input set; invalid ids
    are dropped with a warning.
  - Asymmetry re-check (v1.2). A clause whose canonical type is in
    NEVER_NEUTRAL_CLAUSE_TYPES that comes back neutral gets one focused
    single-clause call. A favored result replaces the neutral one; a "mutual"
    result keeps it neutral and sets confirmed_mutual; a failure keeps the
    first pass.

The output is unpersisted. Caller writes via db.attributions.insert_attributions.
"""

from __future__ import annotations

import json
import logging
import uuid

from ...core.config import settings as core_settings
from ...core.llm.client import get_client
from ...core.llm.json_repair import safe_parse
from ..config import NEVER_NEUTRAL_CLAUSE_TYPES
from ..models.attribution import ClauseAttribution
from ..models.clauses import Clause
from ..models.parties import Party
from ..prompts import ASYMMETRY_REPROMPT, ATTRIBUTION_PROMPT

logger = logging.getLogger(__name__)

_LLM_CLAUSE_TEXT_LIMIT = 2000
_DEFAULT_BATCH_SIZE = 10


def attribute_clauses(
    clauses: list[Clause],
    parties: list[Party],
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> list[ClauseAttribution]:
    """Run attribution for every clause that has text. Returns one
    ClauseAttribution per attempted clause; clauses with empty text get a
    neutral attribution so per-clause coverage is always 1:1.
    """
    if not clauses:
        return []
    if not parties:
        logger.warning("attribute_clauses called with no parties; returning neutral attributions")
        return [_neutral_attribution(c) for c in clauses if c.id]

    valid_party_ids = {p.id for p in parties if p.id}

    classifiable = [c for c in clauses if c.id and (c.text or "").strip()]

    out: list[ClauseAttribution] = []
    handled_clause_ids: set[str] = set()

    for batch_start in range(0, len(classifiable), batch_size):
        batch = classifiable[batch_start : batch_start + batch_size]
        try:
            results = _attribute_batch(batch, parties)
        except Exception as exc:
            logger.warning(
                f"Attribution batch {batch_start}-{batch_start + len(batch)} "
                f"failed: {exc}; emitting neutral attributions"
            )
            for c in batch:
                out.append(_neutral_attribution(c))
                handled_clause_ids.add(c.id)  # type: ignore[arg-type]
            continue

        results_by_index = {r.get("clause_index"): r for r in results if isinstance(r, dict)}
        for c in batch:
            r = results_by_index.get(c.clause_index)
            if r is None:
                out.append(_neutral_attribution(c))
                handled_clause_ids.add(c.id)  # type: ignore[arg-type]
                continue
            out.append(_build_attribution(c, r, valid_party_ids))
            handled_clause_ids.add(c.id)  # type: ignore[arg-type]

    # Cover any clauses that were excluded from classification (empty text)
    # so downstream coverage validation sees one attribution per clause.
    for c in clauses:
        if c.id and c.id not in handled_clause_ids:
            out.append(_neutral_attribution(c))

    return _recheck_stragglers(clauses, parties, out, valid_party_ids)


def _identify_stragglers(
    clauses: list[Clause],
    attributions: list[ClauseAttribution],
) -> list[Clause]:
    """Clauses of a never-neutral type, with text, that came back neutral."""
    attr_by_clause = {a.clause_id: a for a in attributions}
    stragglers = []
    for c in clauses:
        if c.clause_type_canonical not in NEVER_NEUTRAL_CLAUSE_TYPES:
            continue
        if not (c.text or "").strip():
            continue
        a = attr_by_clause.get(c.id)  # type: ignore[arg-type]
        if a and a.favored_party_id is None:
            stragglers.append(c)
    return stragglers


def _recheck_stragglers(
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    valid_party_ids: set[str | None],
) -> list[ClauseAttribution]:
    stragglers = _identify_stragglers(clauses, attributions)
    if not stragglers:
        return attributions

    replaced: dict[str, ClauseAttribution] = {}
    for c in stragglers:
        try:
            raw = _reattribute_single(c, parties)
        except Exception as exc:
            logger.warning("asymmetry re-check failed for clause %s: %s", c.clause_index, exc)
            continue
        a = _build_attribution(c, raw, valid_party_ids)
        if a.favored_party_id is None:
            a.confirmed_mutual = raw.get("mutual") is True
        replaced[c.id] = a  # type: ignore[index]

    logger.info(
        "asymmetry re-check: %d stragglers, %d now favored, %d confirmed mutual",
        len(stragglers),
        sum(1 for a in replaced.values() if a.favored_party_id),
        sum(1 for a in replaced.values() if a.confirmed_mutual),
    )
    return [replaced.get(a.clause_id, a) for a in attributions]


def _reattribute_single(clause: Clause, parties: list[Party]) -> dict:
    payload = {
        "parties": [
            {
                "party_id": p.id,
                "canonical_name": p.canonical_name,
                "role": p.role,
                "surface_forms": p.surface_forms,
            }
            for p in parties
            if p.id
        ],
        "clause": {
            "heading": clause.heading,
            "clause_type_canonical": clause.clause_type_canonical,
            "text": (clause.text or "")[:_LLM_CLAUSE_TEXT_LIMIT],
        },
    }
    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": ASYMMETRY_REPROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_object"},
        max_tokens=1024,
        temperature=0,
    )
    parsed = safe_parse(response.choices[0].message.content or "{}")
    return parsed if isinstance(parsed, dict) else {}


def _attribute_batch(batch: list[Clause], parties: list[Party]) -> list[dict]:
    payload = {
        "parties": [
            {
                "party_id": p.id,
                "canonical_name": p.canonical_name,
                "role": p.role,
                "surface_forms": p.surface_forms,
            }
            for p in parties
            if p.id
        ],
        "clauses": [
            {
                "clause_index": c.clause_index,
                "heading": c.heading,
                "clause_type_canonical": c.clause_type_canonical,
                "text": (c.text or "")[:_LLM_CLAUSE_TEXT_LIMIT],
            }
            for c in batch
        ],
    }

    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": ATTRIBUTION_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_object"},
        max_tokens=core_settings.max_tokens,
        temperature=0,
    )

    raw = response.choices[0].message.content or "{}"
    parsed = safe_parse(raw)
    attributions = parsed.get("attributions")
    if not isinstance(attributions, list):
        logger.warning(
            "Attribution batch returned no attributions array; keys=%s",
            list(parsed.keys()),
        )
        return []
    return attributions


def _build_attribution(
    clause: Clause,
    raw: dict,
    valid_party_ids: set[str | None],
) -> ClauseAttribution:
    def _pid(key: str) -> str | None:
        v = raw.get(key)
        if v is None:
            return None
        if not isinstance(v, str):
            return None
        return v if v in valid_party_ids else None

    beneficiary = _pid("beneficiary_party_id")
    obligated = _pid("obligated_party_id")
    risk_bearer = _pid("risk_bearer_party_id")
    favored = _pid("favored_party_id")

    delta_raw = raw.get("favorability_delta")
    try:
        delta = float(delta_raw) if delta_raw is not None else 0.0
    except (TypeError, ValueError):
        delta = 0.0
    # Clamp and enforce: no favored party implies no asymmetry.
    if favored is None:
        delta = 0.0
    delta = max(0.0, min(1.0, delta))

    rationale = raw.get("rationale")
    if isinstance(rationale, str):
        rationale = rationale.strip() or None
    else:
        rationale = None

    return ClauseAttribution(
        id=str(uuid.uuid4()),
        clause_id=clause.id,  # type: ignore[arg-type]
        beneficiary_party_id=beneficiary,
        obligated_party_id=obligated,
        risk_bearer_party_id=risk_bearer,
        favored_party_id=favored,
        favorability_delta=delta,
        rationale=rationale,
        source_span_start=clause.char_start,
        source_span_end=clause.char_end,
    )


def _neutral_attribution(clause: Clause) -> ClauseAttribution:
    return ClauseAttribution(
        id=str(uuid.uuid4()),
        clause_id=clause.id,  # type: ignore[arg-type]
        beneficiary_party_id=None,
        obligated_party_id=None,
        risk_bearer_party_id=None,
        favored_party_id=None,
        favorability_delta=0.0,
        rationale=None,
        source_span_start=clause.char_start,
        source_span_end=clause.char_end,
    )
