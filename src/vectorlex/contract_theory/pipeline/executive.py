"""Executive findings extraction.

Turns a completed analysis (profile, attributions, theory findings) into the
buyer-facing read: a headline plus "working" and "push back" bullets.

Design:
  - Key facts are computed here, not by the LLM. Every number a reader sees
    (balance, favorability, risk share, obligation counts) comes from the
    profile, and the LLM is told to use only those.
  - Two gates, same spirit as the theory layer's "no bare opinions" rule:
      1. Citation gate. Every bullet must cite real clause_ids; a bullet
         without one is dropped.
      2. Number gate. Every number in the headline must appear in the key
         facts; every number in a bullet must appear in the key facts or in
         the text of a clause the bullet cites. The gate is typed: "45%"
         must match a percentage fact and a bare "45" must match a count, so
         a derived total cannot pass by colliding with an unrelated
         percentage. A failing bullet is dropped.
      3. Point-of-view gate. The read is written by a neutral analyst, so
         a "working" bullet may not cite a critical finding, or any clause
         a critical finding rests on: the analysis already judged it the
         most serious concern in the contract.
  - Ids the LLM pastes into bullet text ("(finding_id: <uuid>)") are
    stripped before the gates run; they belong in their own fields.
  - Coverage. Every critical finding must appear under push_back. If the
    LLM leaves one out, its own summary (already clause-sourced by the
    theory layer) is added first, marked source='finding_summary'.
         A failing headline is replaced by a deterministic headline built
         from the key facts, and headline_source records that.
  - Single LLM call. Failure returns None; the orchestrator carries on.
"""

from __future__ import annotations

import json
import logging
import re
import uuid

from ...core.config import settings as core_settings
from ...core.llm.client import get_client
from ...core.llm.json_repair import safe_parse
from ..models.attribution import ClauseAttribution
from ..models.clauses import Clause
from ..models.executive import ExecutiveBullet, ExecutiveFindings
from ..models.parties import Party
from ..models.scoring import ContractProfile
from ..models.theory import TheoryFinding
from ..prompts import EXECUTIVE_FINDINGS_PROMPT
from .theory import _clause_payload

logger = logging.getLogger(__name__)

_MAX_BULLETS = 3
# Minimum favorability gap between the top two parties before the contract is
# described as favoring one of them rather than as balanced.
_FAVORED_GAP = 0.05
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# A ( ) or [ ] group that carries an id, e.g. "(finding_id: <uuid>, <uuid>)"
# or "[Finding ID: <uuid>]".
_ID_GROUP_RE = re.compile(r"\s*[(\[][^()\[\]]*" + _UUID + r"[^()\[\]]*[)\]]")
_BARE_ID_RE = re.compile(r"\s*" + _UUID)
# The label the LLM leaves when it has no id to paste: "[Finding ID:]".
_EMPTY_ID_LABEL_RE = re.compile(r"\s*[(\[]\s*(?:finding|clause)[ _]?ids?\s*:?\s*[)\]]", re.I)
_TOKEN_RE = re.compile(r"(\d+(?:[.,]\d+)*)(\s*(?:%|percent\b))?")


def extract_executive_findings(
    document_id: str,
    profile: ContractProfile,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    findings: list[TheoryFinding],
    document_intent: str = "primary_contract",
) -> ExecutiveFindings | None:
    """Single LLM call. Returns None when there is nothing to summarize or the
    call fails. Otherwise returns an ExecutiveFindings whose bullets all cite
    real clauses and whose numbers all trace to key facts or cited clauses.
    """
    if not clauses or not attributions:
        return None

    key_facts = build_key_facts(profile, clauses, parties)
    payload = _build_payload(key_facts, clauses, parties, attributions, findings, document_intent)

    try:
        raw = _call_llm(payload)
    except Exception as exc:
        logger.warning("Executive findings extraction failed: %s", exc)
        return None

    clause_by_id = {c.id: c for c in clauses if c.id}
    valid_finding_ids = {f.id for f in findings if f.id}
    critical = [f for f in findings if f.id and f.severity == "critical"]
    critical_finding_ids = {f.id for f in critical}
    critical_clause_ids = {c for f in critical for c in f.source_clause_ids}
    fact_pcts, fact_counts = _fact_numbers(key_facts)

    headline = raw.get("headline")
    headline = headline.strip() if isinstance(headline, str) else ""
    headline_source = "generated"
    stray = _unsourced(headline, fact_pcts, fact_counts)
    if not headline or stray:
        logger.warning(
            "executive headline for %s failed the number gate %s or was empty; using fallback",
            document_id,
            sorted(stray),
        )
        headline = fallback_headline(key_facts)
        headline_source = "fallback"

    facts = (fact_pcts, fact_counts)
    working = _build_bullets(
        raw.get("working"),
        clause_by_id,
        valid_finding_ids,
        facts,
        forbidden_finding_ids=critical_finding_ids,
        forbidden_clause_ids=critical_clause_ids,
    )
    push_back = _build_bullets(raw.get("push_back"), clause_by_id, valid_finding_ids, facts)
    push_back = _ensure_critical_coverage(push_back, findings, clause_by_id, facts)

    logger.info(
        "executive findings for %s: headline=%s, working=%d, push_back=%d",
        document_id,
        headline_source,
        len(working),
        len(push_back),
    )
    return ExecutiveFindings(
        id=str(uuid.uuid4()),
        document_id=document_id,
        profile_id=profile.id,
        headline=headline,
        headline_source=headline_source,
        working=working,
        push_back=push_back,
        key_facts=key_facts,
        model=core_settings.openai_model,
    )


def build_key_facts(
    profile: ContractProfile,
    clauses: list[Clause],
    parties: list[Party],
) -> dict:
    """The numbers the executive read is allowed to state. Percentages are
    whole numbers so the LLM can quote them exactly."""
    role_by_id = {p.id: p.role for p in parties if p.id}
    party_facts = [
        {
            "party_id": pa.party_id,
            "canonical_name": pa.canonical_name,
            "role": role_by_id.get(pa.party_id, "unknown"),
            "favorability_pct": _pct(pa.favorability),
            "risk_exposure_pct": _pct(pa.risk_exposure),
            "obligation_count": pa.obligation_count,
            "right_count": pa.right_count,
        }
        for pa in profile.party_analysis
    ]

    favored = None
    ranked = sorted(profile.party_analysis, key=lambda pa: pa.favorability, reverse=True)
    if ranked and (
        len(ranked) == 1 or ranked[0].favorability - ranked[1].favorability >= _FAVORED_GAP
    ):
        favored = {"party_id": ranked[0].party_id, "canonical_name": ranked[0].canonical_name}

    return {
        "clause_count": len(clauses),
        # Clauses assigning an obligation / a right to some party. Lets the
        # read say "N of M obligations" with M computed here, not by the LLM.
        "obligation_total": sum(p["obligation_count"] for p in party_facts),
        "right_total": sum(p["right_count"] for p in party_facts),
        "balance_pct": _pct(profile.overall_balance_score),
        "balance_confidence_pct": _pct(profile.balance_confidence),
        "favored_party": favored,
        "parties": party_facts,
    }


def fallback_headline(key_facts: dict) -> str:
    """Deterministic headline from key facts. Used when the LLM headline fails
    the number gate. Every number here comes from key_facts by construction."""
    balance = key_facts["balance_pct"]
    confidence = key_facts["balance_confidence_pct"]
    parties = key_facts.get("parties") or []
    favored = key_facts.get("favored_party")

    if favored:
        fav = next((p for p in parties if p["party_id"] == favored["party_id"]), None)
        fav_pct = fav["favorability_pct"] if fav else None
        first = f"Structurally favorable to {favored['canonical_name']}"
        if fav_pct is not None:
            first += f": {fav_pct}% of favorability flows to {favored['canonical_name']}"
        first += f" (balance {balance}%, confidence {confidence}%)."
    else:
        first = (
            f"Broadly balanced between the parties (balance {balance}%, confidence {confidence}%)."
        )

    sentences = [first]
    risk_bearer = max(parties, key=lambda p: p["risk_exposure_pct"], default=None)
    if risk_bearer and risk_bearer["risk_exposure_pct"] > 0:
        sentences.append(
            f"{risk_bearer['canonical_name']} is obligated in "
            f"{risk_bearer['obligation_count']} of {key_facts['clause_count']} clauses "
            f"and bears {risk_bearer['risk_exposure_pct']}% of the allocated risk."
        )
    return " ".join(sentences)


def _build_payload(
    key_facts: dict,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    findings: list[TheoryFinding],
    document_intent: str,
) -> dict:
    attr_by_clause = {a.clause_id: a for a in attributions if a.clause_id}
    return {
        "document_intent": document_intent,
        "key_facts": key_facts,
        "parties": [
            {"party_id": p.id, "canonical_name": p.canonical_name, "role": p.role}
            for p in parties
            if p.id
        ],
        "findings": [
            {
                "finding_id": f.id,
                "framework": f.framework,
                "severity": f.severity,
                "finding_type": f.finding_type,
                "summary": f.summary,
                "source_clause_ids": f.source_clause_ids,
                "affected_party_id": f.affected_party_id,
            }
            for f in findings
            if f.id
        ],
        "clauses": [
            _clause_payload(c, attr_by_clause.get(c.id))  # type: ignore[arg-type]
            for c in clauses
            if c.id
        ],
    }


def _call_llm(payload: dict) -> dict:
    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": EXECUTIVE_FINDINGS_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_object"},
        max_tokens=core_settings.max_tokens,
        temperature=0,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = safe_parse(raw)
    if not isinstance(parsed, dict):
        return {}
    return parsed


def _build_bullets(
    raw_bullets: object,
    clause_by_id: dict[str, Clause],
    valid_finding_ids: set[str | None],
    facts: tuple[set[str], set[str]],
    forbidden_finding_ids: frozenset[str] | set[str] = frozenset(),
    forbidden_clause_ids: frozenset[str] | set[str] = frozenset(),
) -> list[ExecutiveBullet]:
    if not isinstance(raw_bullets, list):
        return []

    out: list[ExecutiveBullet] = []
    for raw in raw_bullets:
        if len(out) >= _MAX_BULLETS:
            break
        if not isinstance(raw, dict):
            continue
        text = _strip_ids(raw.get("text"))
        if not text:
            continue

        source_ids = [s for s in _str_list(raw.get("source_clause_ids")) if s in clause_by_id]
        if not source_ids:
            logger.debug("dropping executive bullet with no valid source_clause_ids: %r", text)
            continue

        stray = _bullet_stray(text, source_ids, clause_by_id, facts)
        if stray:
            logger.warning("dropping executive bullet with unsourced numbers %s: %r", stray, text)
            continue

        finding_ids = [f for f in _str_list(raw.get("finding_ids")) if f in valid_finding_ids]
        if forbidden_finding_ids.intersection(finding_ids) or forbidden_clause_ids.intersection(
            source_ids
        ):
            logger.warning("dropping executive bullet citing a critical finding: %r", text)
            continue
        out.append(
            ExecutiveBullet(text=text, source_clause_ids=source_ids, finding_ids=finding_ids)
        )
    return out


def _ensure_critical_coverage(
    push_back: list[ExecutiveBullet],
    findings: list[TheoryFinding],
    clause_by_id: dict[str, Clause],
    facts: tuple[set[str], set[str]],
) -> list[ExecutiveBullet]:
    """Prepend a bullet for each critical finding push_back does not cite.
    Critical items go first, then the LLM's bullets, capped at _MAX_BULLETS."""
    covered = {f for b in push_back for f in b.finding_ids}
    added: list[ExecutiveBullet] = []
    for f in findings:
        if f.severity != "critical" or not f.id or f.id in covered:
            continue
        source_ids = [c for c in f.source_clause_ids if c in clause_by_id]
        text = (f.summary or "").strip()
        if not source_ids or not text:
            continue
        stray = _bullet_stray(text, source_ids, clause_by_id, facts)
        if stray:
            logger.warning("critical finding %s summary has unsourced numbers %s", f.id, stray)
            continue
        logger.warning("critical finding %s missing from push_back; adding its summary", f.id)
        added.append(
            ExecutiveBullet(
                text=text,
                source_clause_ids=source_ids,
                finding_ids=[f.id],
                source="finding_summary",
            )
        )
    return (added + push_back)[:_MAX_BULLETS]


def _bullet_stray(
    text: str,
    source_ids: list[str],
    clause_by_id: dict[str, Clause],
    facts: tuple[set[str], set[str]],
) -> set[str]:
    # Numbers quoted from a cited clause are verbatim source, so they may
    # appear with or without a percent sign.
    cited = _numbers_in(
        *((clause_by_id[s].heading or "") + " " + clause_by_id[s].text for s in source_ids)
    )
    return _unsourced(text, facts[0] | cited, facts[1] | cited)


def _fact_numbers(key_facts: dict) -> tuple[set[str], set[str]]:
    """(percentages, counts) the read may quote. Digits in party names count
    as plain numbers (a name like "3M Company" must not trip the gate)."""
    parties = key_facts.get("parties") or []
    pcts = {str(key_facts["balance_pct"]), str(key_facts["balance_confidence_pct"])}
    counts = {
        str(key_facts["clause_count"]),
        str(key_facts["obligation_total"]),
        str(key_facts["right_total"]),
    }
    for p in parties:
        pcts |= {str(p["favorability_pct"]), str(p["risk_exposure_pct"])}
        counts |= {str(p["obligation_count"]), str(p["right_count"])}
        counts |= _numbers_in(p["canonical_name"])
    return pcts, counts


def _unsourced(text: str, pcts: set[str], counts: set[str]) -> set[str]:
    """Numbers in text that no allowed value supports. "N%" / "N percent"
    must be in pcts; a bare N must be in counts."""
    stray = set()
    for raw, pct_suffix in _TOKEN_RE.findall(text):
        num = raw.replace(",", "")
        if pct_suffix:
            if num not in pcts:
                stray.add(f"{num}%")
        elif num not in counts:
            stray.add(num)
    return stray


def _numbers_in(*texts: str) -> set[str]:
    """Numeric tokens with thousands separators stripped ("1,000" -> "1000")."""
    return {m.replace(",", "") for t in texts for m in _NUMBER_RE.findall(t)}


def _strip_ids(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = _ID_GROUP_RE.sub("", text)
    text = _BARE_ID_RE.sub("", text)
    text = _EMPTY_ID_LABEL_RE.sub("", text)
    # Tidy the punctuation a removed id can leave behind: "thin ." -> "thin."
    return re.sub(r"\s+([.,;:])", r"\1", text).strip()


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str)]


def _pct(x: float) -> int:
    return round(x * 100)
