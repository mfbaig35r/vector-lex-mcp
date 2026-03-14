from __future__ import annotations

from pydantic import BaseModel, Field


class ValidationReport(BaseModel):
    structuring_coverage: float = 0.0
    chunking_coverage: float = 0.0
    end_to_end_coverage: float = 0.0
    missing_segments: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    passed: bool = False
