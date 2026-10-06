-- Vector Lex MCP — Contract Theory v1.2: executive findings
-- One buyer-facing summary per profile: a headline plus "working" and
-- "push back" bullets. Every bullet cites contract_theory.clauses ids
-- (stored in JSONB, not FK, matching theory_findings.source_clause_ids).
-- Additive and backward compatible: profiles without a row render as before.

CREATE TABLE IF NOT EXISTS contract_theory.executive_findings (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    profile_id          UUID NOT NULL UNIQUE REFERENCES contract_theory.profiles(id) ON DELETE CASCADE,
    document_id         UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    user_id             UUID NOT NULL,
    headline            TEXT NOT NULL,
    -- 'generated' when the LLM headline passed the number gate,
    -- 'fallback' when it was replaced by the deterministic key-facts headline.
    headline_source     VARCHAR(20) NOT NULL DEFAULT 'generated',
    -- [{text, source_clause_ids, finding_ids}, ...]
    working             JSONB NOT NULL DEFAULT '[]',
    push_back           JSONB NOT NULL DEFAULT '[]',
    -- The deterministic numbers the headline and bullets were allowed to cite.
    key_facts           JSONB NOT NULL DEFAULT '{}',
    model               VARCHAR(100),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_ct_exec_document ON contract_theory.executive_findings(document_id);
