-- Vector Lex MCP — Contract Theory v1.1
-- Additive columns on contract_theory.profiles for document intent and
-- balance-score confidence. Both backward compatible; existing rows
-- default sensibly.

ALTER TABLE contract_theory.profiles
    ADD COLUMN IF NOT EXISTS document_intent VARCHAR(40) NOT NULL DEFAULT 'primary_contract';

ALTER TABLE contract_theory.profiles
    ADD COLUMN IF NOT EXISTS balance_confidence FLOAT NOT NULL DEFAULT 0.0;

-- Widen clause_type_raw to TEXT. The LLM produces freeform clause-type labels
-- which can legitimately exceed 150 characters on amendment-style clauses
-- where the heading itself is a long modification reference (e.g., "1. In
-- Section 5 of the Agreement entitled..."). A capped VARCHAR has no
-- correctness value here; the column is opaque metadata.
ALTER TABLE contract_theory.clauses
    ALTER COLUMN clause_type_raw TYPE TEXT;
