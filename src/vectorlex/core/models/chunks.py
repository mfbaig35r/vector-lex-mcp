from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    token_estimate: int
    section_type: str | None = None
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    speakers: list[str] | None = None
    # LLM-enriched fields
    topic: str | None = None
    key_concepts: list[str] = Field(default_factory=list)
    relevance: str | None = None
    # Embedding (set after embed_texts call)
    embedding: list[float] | None = None


class ChunkedDocument(BaseModel):
    document_id: str
    chunk_count: int
    chunks: list[DocumentChunk]
