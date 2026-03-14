from __future__ import annotations

from pydantic import BaseModel, Field


class PageText(BaseModel):
    page_number: int
    text: str


class ExtractionResult(BaseModel):
    pages: list[PageText] = Field(default_factory=list)
    full_text: str = ""
    page_count: int = 0
    is_transcript: bool = False
