"""ContractProfile scoring.

Aggregates clause attributions into per-party scores and an overall balance
number. This is pure arithmetic over the attribution records; no LLM calls.

Scoring conventions:

  favorability    [0, 1]  Bayesian-smoothed share of total favorability_delta
                          flowing to this party. Uses a balanced prior of
                          strength `balance_smoothing_strength` (default 1.0)
                          per party, so small-sample contracts pull toward
                          1/N rather than producing extreme values.

  favorability_confidence [0, 1]
                          Exponential decay over total observed favorability
                          mass: 1 - exp(-party_delta / scale). 0 means we
                          have no signal for this party; 1 means we have
                          plenty.

  risk_exposure   [0, 1]  Fraction of risk_bearer assignments that point at
                          this party. 0.0 for everyone when no clause assigns
                          a risk_bearer.
  obligation_count int    Number of clauses where this party is obligated.
  right_count      int    Number of clauses where this party is beneficiary.
  leverage_score  [0, 1]  Fraction of TOTAL attributions where this party is
                          STRONGLY favored (favorability_delta >= 0.6). A
                          proxy for the share of unilateral provisions
                          tilting toward this party.

  overall_balance_score [0, 1]
    1.0 = perfectly balanced (favorability equal across parties)
    0.0 = entirely one-sided (one party holds all favorability)
    Computed from the SMOOTHED favorabilities so small contracts do not
    produce extreme reads.

  balance_confidence [0, 1]
    Minimum favorability_confidence across parties. The balance read is only
    as confident as the least-observed party.

The output ContractProfile is unpersisted. Caller writes via
db.profiles.upsert_profile.
"""

from __future__ import annotations

import logging
import math

from ..config import contract_theory_settings
from ..models.attribution import ClauseAttribution
from ..models.clauses import Clause
from ..models.parties import Party
from ..models.scoring import ContractProfile, PartyAnalysis

logger = logging.getLogger(__name__)


_HIGH_FAVOR_THRESHOLD = 0.6


def compute_contract_profile(
    document_id: str,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    benchmark_corpus: str | None = None,
    document_intent: str = "primary_contract",
) -> ContractProfile:
    """Aggregate attributions into a ContractProfile."""
    n_parties = sum(1 for p in parties if p.id)
    total_delta = sum(
        a.favorability_delta for a in attributions if a.favored_party_id
    )

    smoothing_c = contract_theory_settings.balance_smoothing_strength
    confidence_scale = contract_theory_settings.balance_confidence_scale

    party_analyses = [
        _compute_party_analysis(
            party=p,
            attributions=attributions,
            total_attributions=len(attributions),
            total_delta=total_delta,
            n_parties=n_parties,
            smoothing_c=smoothing_c,
            confidence_scale=confidence_scale,
        )
        for p in parties
        if p.id
    ]

    overall = _compute_balance_score(party_analyses)
    balance_confidence = _compute_balance_confidence(party_analyses)

    logger.info(
        "computed profile for %s: balance=%.3f, confidence=%.3f, parties=%d, attributions=%d",
        document_id,
        overall,
        balance_confidence,
        len(party_analyses),
        len(attributions),
    )

    return ContractProfile(
        document_id=document_id,
        overall_balance_score=overall,
        balance_confidence=balance_confidence,
        document_intent=document_intent,
        party_analysis=party_analyses,
        scoring_method="attribution_aggregate_smoothed",
        benchmark_corpus=benchmark_corpus,
    )


def _compute_party_analysis(
    party: Party,
    attributions: list[ClauseAttribution],
    total_attributions: int,
    total_delta: float,
    n_parties: int,
    smoothing_c: float,
    confidence_scale: float,
) -> PartyAnalysis:
    pid = party.id

    party_delta = sum(
        a.favorability_delta for a in attributions if a.favored_party_id == pid
    )

    # Bayesian-smoothed favorability with a balanced prior of strength c per party.
    # Pulls toward 1/N when the sample is small.
    if n_parties == 0:
        favorability = 1.0
    else:
        favorability = (party_delta + smoothing_c) / (total_delta + n_parties * smoothing_c)

    favorability_confidence = _confidence_from_mass(party_delta, confidence_scale)

    total_risk_bearer = sum(1 for a in attributions if a.risk_bearer_party_id)
    party_risk = sum(1 for a in attributions if a.risk_bearer_party_id == pid)
    risk_exposure = (party_risk / total_risk_bearer) if total_risk_bearer else 0.0

    obligation_count = sum(1 for a in attributions if a.obligated_party_id == pid)
    right_count = sum(1 for a in attributions if a.beneficiary_party_id == pid)

    strong_favor_count = sum(
        1
        for a in attributions
        if a.favored_party_id == pid and a.favorability_delta >= _HIGH_FAVOR_THRESHOLD
    )
    leverage = (strong_favor_count / total_attributions) if total_attributions else 0.0

    return PartyAnalysis(
        party_id=pid,  # type: ignore[arg-type]
        canonical_name=party.canonical_name,
        favorability=round(favorability, 3),
        favorability_confidence=round(favorability_confidence, 3),
        risk_exposure=round(risk_exposure, 3),
        obligation_count=obligation_count,
        right_count=right_count,
        leverage_score=round(leverage, 3),
        benchmark_percentile=None,
    )


def _compute_balance_score(party_analyses: list[PartyAnalysis]) -> float:
    """1 - sum(|favorability_P - 1/N|) across parties. Clamped to [0, 1]."""
    n = len(party_analyses)
    if n < 2:
        return 1.0
    equal_share = 1.0 / n
    imbalance = sum(abs(pa.favorability - equal_share) for pa in party_analyses)
    return round(max(0.0, min(1.0, 1.0 - imbalance)), 3)


def _compute_balance_confidence(party_analyses: list[PartyAnalysis]) -> float:
    """Confidence in the balance read is only as good as the least-observed
    party. Take the min across per-party favorability_confidence.
    """
    if not party_analyses:
        return 0.0
    return round(min(pa.favorability_confidence for pa in party_analyses), 3)


def _confidence_from_mass(observed_mass: float, scale: float) -> float:
    """Exponential decay: confidence rises from 0 to 1 as observed_mass grows."""
    if observed_mass <= 0 or scale <= 0:
        return 0.0
    return 1.0 - math.exp(-observed_mass / scale)
