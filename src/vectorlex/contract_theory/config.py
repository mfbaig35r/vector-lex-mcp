from __future__ import annotations

from pydantic_settings import BaseSettings


CANONICAL_CLAUSE_TYPES: tuple[str, ...] = (
    "pricing",
    "payment_terms",
    "discounts_rebates",
    "indemnification",
    "limitation_of_liability",
    "insurance",
    "warranties",
    "dispute_resolution",
    "governing_law",
    "jurisdiction",
    "arbitration",
    "service_levels",
    "deliverables",
    "performance_metrics",
    "termination_for_convenience",
    "termination_for_cause",
    "exclusivity",
    "non_compete",
    "renewal",
    "confidentiality",
    "ip_ownership",
    "data_rights",
    "ai_training_rights",
    "most_favored_nation",
    "assignment",
    "change_of_control",
    "notice",
    "force_majeure",
    "audit_rights",
    "sanctions_anti_corruption",
)


# Clause types that allocate risk or authority directionally. A neutral
# attribution on one of these is usually a miss, so attribution re-checks it
# with a focused single-clause call. Genuinely mutual instances exist (mutual
# assignment restrictions are common); the re-check may confirm them.
NEVER_NEUTRAL_CLAUSE_TYPES: frozenset[str] = frozenset(
    {
        "indemnification",
        "insurance",
        "exclusivity",
        "non_compete",
        "limitation_of_liability",
        "termination_for_cause",
        "termination_for_convenience",
        "ip_ownership",
        "audit_rights",
        "ai_training_rights",
        "most_favored_nation",
        "assignment",
    }
)


CONTRACT_DOCUMENT_TYPES: tuple[str, ...] = (
    "msa",
    "master_services_agreement",
    "sow",
    "statement_of_work",
    "nda",
    "confidentiality_agreement",
    "supply_agreement",
    "manufacturing_agreement",
    "distribution_agreement",
    "saas_agreement",
    "license_agreement",
    "employment_agreement",
    "services_agreement",
    "purchase_agreement",
    "joint_venture_agreement",
    "outsourcing_agreement",
    "exhibit_10",
)


# Maps the freetext document_type produced by the classifier to a coarser
# document_intent that the theory-findings prompt understands:
#   primary_contract    establishes the relationship
#   modification        modifies an existing relationship
#   scoped_engagement   scopes a deliverable under a master agreement
DOCUMENT_INTENT_MAP: dict[str, str] = {
    "msa": "primary_contract",
    "master_services_agreement": "primary_contract",
    "supply_agreement": "primary_contract",
    "manufacturing_agreement": "primary_contract",
    "distribution_agreement": "primary_contract",
    "saas_agreement": "primary_contract",
    "license_agreement": "primary_contract",
    "employment_agreement": "primary_contract",
    "services_agreement": "primary_contract",
    "purchase_agreement": "primary_contract",
    "joint_venture_agreement": "primary_contract",
    "outsourcing_agreement": "primary_contract",
    "nda": "primary_contract",
    "confidentiality_agreement": "primary_contract",
    "exhibit_10": "primary_contract",
    "contract": "primary_contract",
    "sow": "scoped_engagement",
    "statement_of_work": "scoped_engagement",
    "work_order": "scoped_engagement",
    "amendment": "modification",
    "addendum": "modification",
    "renewal": "modification",
    "side_letter": "modification",
    "letter_agreement": "modification",
}


def derive_document_intent(document_type: str | None) -> str:
    """Resolve a freetext document_type to a coarse intent label.

    Defaults to 'primary_contract' for unknown types so theory findings still
    run their full prompt; the modification-specific constraints only kick in
    when we explicitly recognize a modification document.
    """
    if not document_type:
        return "primary_contract"
    return DOCUMENT_INTENT_MAP.get(document_type.lower().strip(), "primary_contract")


class ContractTheorySettings(BaseSettings):
    contract_theory_enabled: bool = False
    attribution_coverage_threshold: float = 0.90
    party_normalization_threshold: float = 0.95
    scoring_evidence_threshold: float = 1.0
    # Fraction of NEVER_NEUTRAL clauses that end attribution either favoring a
    # party or confirmed mutual. Below this is a warning, never a failure.
    asymmetry_recognition_threshold: float = 0.90
    benchmark_corpus: str = "sec_exhibit10"

    # Bayesian prior strength on per-party favorability. Higher = pull balance
    # harder toward neutral when sample size is small. c=1.0 is a weak prior
    # (one pseudo-clause of full favor for each party).
    balance_smoothing_strength: float = 1.0

    # Scale for the exponential-decay confidence on per-party favorability:
    # confidence = 1 - exp(-party_observed_delta / scale). Balance confidence
    # is the min across parties, so this scale governs how much per-party
    # mass we need to be confident.
    # At party_mass=scale we're at ~0.63 confidence; at 2*scale at ~0.86;
    # at 3*scale at ~0.95.
    # Default 2.5 is calibrated against real-contract attribution magnitudes:
    # a smaller counterparty with ~4-5 moderate-favor clauses reaches ~0.85.
    balance_confidence_scale: float = 2.5

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


contract_theory_settings = ContractTheorySettings()
