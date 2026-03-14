-- Vector Lex MCP — Initial Schema
-- Run in Supabase SQL Editor
-- Requires: pgvector extension

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_id             UUID NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    user_id             UUID NOT NULL,
    document_title      TEXT,
    document_type       VARCHAR(100),
    filing_party        VARCHAR(100),
    case_number         VARCHAR(255),
    court               VARCHAR(255),
    judge               VARCHAR(255),
    filing_date         DATE,
    is_transcript       BOOLEAN DEFAULT FALSE,
    attorneys           JSONB DEFAULT '[]',
    page_count          INTEGER,
    source_filename     TEXT NOT NULL,
    full_text           TEXT,
    structured_content  JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_documents_user_id     ON documents(user_id);
CREATE INDEX idx_documents_file_id     ON documents(file_id);
CREATE INDEX idx_documents_type        ON documents(document_type);
CREATE INDEX idx_documents_filing_date ON documents(filing_date);

CREATE TABLE document_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    user_id         UUID NOT NULL,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    token_estimate  INTEGER,
    section_type    VARCHAR(100),
    section_heading TEXT,
    page_start      INTEGER,
    page_end        INTEGER,
    speakers        TEXT[],
    topic           VARCHAR(255),
    key_concepts    TEXT[],
    relevance       VARCHAR(20),
    embedding       vector(1536),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_chunks_document_id ON document_chunks(document_id);
CREATE INDEX idx_chunks_user_id     ON document_chunks(user_id);
CREATE INDEX idx_chunks_embedding   ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE document_validations (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id             UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    structuring_coverage    FLOAT,
    chunking_coverage       FLOAT,
    end_to_end_coverage     FLOAT,
    passed                  BOOLEAN,
    warnings                TEXT[],
    missing_segments        TEXT[],
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_validations_document_id ON document_validations(document_id);

CREATE TABLE memories (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL,
    memory_type     VARCHAR(50) NOT NULL,
    title           TEXT NOT NULL,
    query           TEXT,
    content         JSONB NOT NULL,
    document_ids    UUID[],
    tags            TEXT[],
    parent_id       UUID REFERENCES memories(id),
    superseded_by   UUID REFERENCES memories(id),
    pinned          BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_memories_user_id ON memories(user_id);
CREATE INDEX idx_memories_type    ON memories(memory_type);
CREATE INDEX idx_memories_pinned  ON memories(pinned) WHERE pinned = TRUE;

CREATE TABLE search_log (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL,
    query_text      TEXT NOT NULL,
    filters         JSONB,
    top_k           INTEGER,
    result_count    INTEGER,
    top_chunk_ids   UUID[],
    memory_id       UUID REFERENCES memories(id),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_search_log_user_id ON search_log(user_id);
