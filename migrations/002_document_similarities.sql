-- Pre-computed IDF-weighted Jaccard similarity between documents.
-- Populated by recompute_similarities() after each document is processed.

CREATE TABLE IF NOT EXISTS document_similarities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id UUID NOT NULL,
  doc_a UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  doc_b UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  similarity DOUBLE PRECISION NOT NULL,
  shared_concepts TEXT[] NOT NULL DEFAULT '{}',
  computed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (doc_a, doc_b)
);

CREATE INDEX idx_doc_sim_user ON document_similarities(user_id);
CREATE INDEX idx_doc_sim_docs ON document_similarities(doc_a, doc_b);
