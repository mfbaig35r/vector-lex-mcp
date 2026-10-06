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
  - Second opinion (v1.2). Every clause whose canonical type is in
    NEVER_NEUTRAL_CLAUSE_TYPES gets one focused single-clause call that lists
    each party's terms before deciding, without seeing the first pass. It
    corrects errors in both directions: a neutral result on an asymmetric
    clause, and a one-sided result on a reciprocal one (Annie's [33]: each
    party indemnifies the other, read as favoring the customer at 0.75).
    Reconciled conservatively, see _reconcile: only a "mutual" verdict or a
    neutral first pass is overridden; a party-vs-party disagreement is kept
    and flagged, because the second opinion was not stable on mixed clauses.

The output is unpersisted. Caller writes via db.attributions.insert_attributions.
"""

from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor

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
_SECOND_OPINION_WORKERS = 4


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

    return _second_opinion(clauses, parties, out, valid_party_ids)


def _second_opinion(
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    valid_party_ids: set[str | None],
) -> list[ClauseAttribution]:
    targets = [
        c
        for c in clauses
        if c.id and c.clause_type_canonical in NEVER_NEUTRAL_CLAUSE_TYPES and (c.text or "").strip()
    ]
    if not targets:
        return attributions

    def _check(c: Clause) -> tuple[Clause, dict | None]:
        try:
            return c, _reattribute_single(c, parties)
        except Exception as exc:
            logger.warning("second opinion failed for clause %s: %s", c.clause_index, exc)
            return c, None

    with ThreadPoolExecutor(max_workers=_SECOND_OPINION_WORKERS) as pool:
        results = list(pool.map(_check, targets))

    first_by_clause = {a.clause_id: a for a in attributions}
    replaced: dict[str, ClauseAttribution] = {}
    for c, raw in results:
        first = first_by_clause.get(c.id)  # type: ignore[arg-type]
        if first is None or raw is None:
            continue
        final = _reconcile(first, _build_attribution(c, raw, valid_party_ids), raw)
        if final is not first:
            logger.info(
                "second opinion changed clause %s (%s): %s -> %s",
                c.clause_index,
                c.clause_type_canonical,
                first.favored_party_id or "neutral",
                "mutual" if final.confirmed_mutual else (final.favored_party_id or "neutral"),
            )
            replaced[c.id] = final  # type: ignore[index]

    logger.info("second opinion: %d clauses checked, %d changed", len(targets), len(replaced))
    return [replaced.get(a.clause_id, a) for a in attributions]


def _reconcile(
    first: ClauseAttribution,
    second: ClauseAttribution,
    raw: dict,
) -> ClauseAttribution:
    """Pick the final attribution.

    second says mutual                 -> second, confirmed_mutual
                                          (fixes reciprocal clauses read as
                                          one-sided; stable across runs)
    first neutral, second favors       -> second (the Issue 2 re-check)
    both favor the same party          -> first (no churn on magnitude)
    they favor different parties       -> first, direction_disputed
                                          (the second opinion flipped
                                          between parties across calls on
                                          mixed clauses, so it is not
                                          trusted to overrule)
    second null without mutual=true    -> first (not a verdict)
    """
    if second.favored_party_id is None:
        if raw.get("mutual") is True:
            second.confirmed_mutual = True
            return second
        return first
    if first.favored_party_id is None:
        return second
    if second.favored_party_id != first.favored_party_id:
        return first.model_copy(update={"direction_disputed": True})
    return first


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
