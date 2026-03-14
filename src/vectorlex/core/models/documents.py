from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class Attorney(BaseModel):
    name: str
    bar_number: str | None = None
    firm: str | None = None
    representing: str | None = None


class DocumentMetadata(BaseModel):
    source_filename: str
    document_title: str | None = None
    case_number: str | None = None
    court: str | None = None
    judge: str | None = None
    filing_date: date | None = None
    document_type: str = "unknown"
    filing_party: str = "unknown"
    is_transcript: bool = False
    attorneys: list[Attorney] = Field(default_factory=list)
    page_count: int = 0


class Section(BaseModel):
    heading: str | None = None
    section_type: str = "general"
    content: str = ""
    subsections: list[Section] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None


class TranscriptTurn(BaseModel):
    speaker: str
    role: str = "unknown"
    content: str
    page: int | None = None
    line_start: int | None = None


class LegalDocument(BaseModel):
    metadata: DocumentMetadata
    sections: list[Section] = Field(default_factory=list)
    transcript_turns: list[TranscriptTurn] = Field(default_factory=list)
    full_text: str = ""
    legal_citations: list[str] = Field(default_factory=list)
    exhibit_references: list[str] = Field(default_factory=list)
    court_orders: list[str] | None = None
