-- Vector Lex MCP — Contract Theory schema
-- Isolated under contract_theory.*; drop with DROP SCHEMA contract_theory CASCADE.
-- Only foreign keys into public are document_id -> public.documents and
-- source_chunk_ids referencing public.document_chunks (stored as UUID[], not FK).

CREATE SCHEMA IF NOT EXISTS contract_theory;

-- Parties: canonical entities per document; surface_forms hold every alias
-- the LLM observed in the contract text.
CREATE TABLE contract_theory.parties (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id         UUID NOT NULL,
    canonical_name  TEXT NOT NULL,
    role            VARCHAR(100),
    surface_forms   TEXT[] NOT NULL DEFAULT '{}',
    is_counterparty BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, canonical_name)
);
CREATE INDEX idx_ct_parties_document_id ON contract_theory.parties(document_id);
CREATE INDEX idx_ct_parties_user_id     ON contract_theory.parties(user_id);

-- Clauses: tree-structured. clause_type_raw is the LLM's free string,
-- clause_type_canonical is the normalized bucket (nullable until normalized).
CREATE TABLE contract_theory.clauses (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id             UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id                 UUID NOT NULL,
    parent_clause_id        UUID REFERENCES contract_theory.clauses(id) ON DELETE CASCADE,
    clause_index            INTEGER NOT NULL,
    clause_path             TEXT,
    heading                 TEXT,
    text                    TEXT NOT NULL,
    clause_type_raw         VARCHAR(150),
    clause_type_canonical   VARCHAR(100),
    enforceability          VARCHAR(50) NOT NULL DEFAULT 'unknown',
    page_start              INTEGER,
    page_end                INTEGER,
    char_start              INTEGER,
    char_end                INTEGER,
    source_chunk_ids        UUID[] NOT NULL DEFAULT '{}',
    cross_references        UUID[] NOT NULL DEFAULT '{}',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_clauses_document_id     ON contract_theory.clauses(document_id);
CREATE INDEX idx_ct_clauses_user_id         ON contract_theory.clauses(user_id);
CREATE INDEX idx_ct_clauses_parent          ON contract_theory.clauses(parent_clause_id);
CREATE INDEX idx_ct_clauses_type_canonical  ON contract_theory.clauses(clause_type_canonical);

-- Attributions: who benefits, who's burdened, who carries the risk.
-- favorability_delta is in [-1.0, 1.0]; positive favors favored_party_id.
CREATE TABLE contract_theory.attributions (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    clause_id               UUID NOT NULL REFERENCES contract_theory.clauses(id) ON DELETE CASCADE,
    beneficiary_party_id    UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    obligated_party_id      UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    risk_bearer_party_id    UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    favored_party_id        UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    favorability_delta      FLOAT NOT NULL DEFAULT 0.0,
    rationale               TEXT,
    source_span_start       INTEGER,
    source_span_end         INTEGER,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_attr_clause_id  ON contract_theory.attributions(clause_id);
CREATE INDEX idx_ct_attr_favored    ON contract_theory.attributions(favored_party_id);

-- Risk transfers: directional edges. magnitude is a free string so we can
-- capture "unlimited", "capped", "low/medium/high" without an enum.
CREATE TABLE contract_theory.risk_transfers (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    clause_id       UUID NOT NULL REFERENCES contract_theory.clauses(id) ON DELETE CASCADE,
    from_party_id   UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    to_party_id     UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    risk_type       VARCHAR(100) NOT NULL,
    condition_event TEXT,
    magnitude       VARCHAR(50) NOT NULL DEFAULT 'unknown',
    cap_value       NUMERIC,
    cap_currency    VARCHAR(10),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_risk_clause_id  ON contract_theory.risk_transfers(clause_id);
CREATE INDEX idx_ct_risk_from       ON contract_theory.risk_transfers(from_party_id);
CREATE INDEX idx_ct_risk_to         ON contract_theory.risk_transfers(to_party_id);

-- Incentive mechanisms: rewards, penalties, termination rights, fee adjustments.
CREATE TABLE contract_theory.incentive_mechanisms (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    clause_id           UUID NOT NULL REFERENCES contract_theory.clauses(id) ON DELETE CASCADE,
    target_party_id     UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    behavior            TEXT NOT NULL,
    mechanism_type      VARCHAR(50) NOT NULL,
    measurability       VARCHAR(50) NOT NULL DEFAULT 'unknown',
    enforceability      VARCHAR(50) NOT NULL DEFAULT 'unknown',
    magnitude           TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_inc_clause_id   ON contract_theory.incentive_mechanisms(clause_id);
CREATE INDEX idx_ct_inc_target      ON contract_theory.incentive_mechanisms(target_party_id);

-- Theory findings: framework-level conclusions tied back to source clauses.
CREATE TABLE contract_theory.theory_findings (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id             UUID NOT NULL,
    framework           VARCHAR(100) NOT NULL,
    finding_type        VARCHAR(100) NOT NULL,
    severity            VARCHAR(20) NOT NULL DEFAULT 'medium',
    summary             TEXT NOT NULL,
    rationale           TEXT,
    source_clause_ids   UUID[] NOT NULL DEFAULT '{}',
    affected_party_id   UUID REFERENCES contract_theory.parties(id) ON DELETE SET NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_findings_document   ON contract_theory.theory_findings(document_id);
CREATE INDEX idx_ct_findings_framework  ON contract_theory.theory_findings(framework);
CREATE INDEX idx_ct_findings_severity   ON contract_theory.theory_findings(severity);

-- Profile: one row per analyzed document. party_analysis stores per-party
-- favorability, risk_exposure, obligation_count, leverage_score, percentile.
CREATE TABLE contract_theory.profiles (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id             UUID NOT NULL UNIQUE REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id                 UUID NOT NULL,
    overall_balance_score   FLOAT NOT NULL DEFAULT 0.5,
    party_analysis          JSONB NOT NULL DEFAULT '[]',
    scoring_method          VARCHAR(50) NOT NULL DEFAULT 'distributional',
    benchmark_corpus        VARCHAR(100),
    computed_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_profiles_user_id ON contract_theory.profiles(user_id);

-- Pairwise comparisons between two contracts of the same user.
CREATE TABLE contract_theory.comparisons (
    id                              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                         UUID NOT NULL,
    doc_a                           UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    doc_b                           UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    clause_deltas                   JSONB NOT NULL DEFAULT '[]',
    party_deltas                    JSONB NOT NULL DEFAULT '{}',
    risk_movement                   JSONB NOT NULL DEFAULT '{}',
    overall_favorability_shift      FLOAT NOT NULL DEFAULT 0.0,
    computed_at                     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_a, doc_b)
);
CREATE INDEX idx_ct_comparisons_user ON contract_theory.comparisons(user_id);
CREATE INDEX idx_ct_comparisons_docs ON contract_theory.comparisons(doc_a, doc_b);

-- Profile validation: every clause attributed, every score sourced.
-- Mirrors public.document_validations discipline.
CREATE TABLE contract_theory.profile_validations (
    id                              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    profile_id                      UUID NOT NULL REFERENCES contract_theory.profiles(id) ON DELETE CASCADE,
    attribution_coverage            FLOAT,
    party_normalization_coverage    FLOAT,
    scoring_evidence_coverage       FLOAT,
    passed                          BOOLEAN,
    warnings                        TEXT[],
    missing_clause_ids              UUID[],
    created_at                      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_ct_pval_profile ON contract_theory.profile_validations(profile_id);
