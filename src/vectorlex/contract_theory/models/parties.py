from __future__ import annotations

from pydantic import BaseModel, Field


class Party(BaseModel):
    id: str | None = None
    document_id: str
    canonical_name: str
    role: str = "unknown"
    surface_forms: list[str] = Field(default_factory=list)
    is_counterparty: bool = True


class PartyResolution(BaseModel):
    document_id: str
    parties: list[Party] = Field(default_factory=list)

    @property
    def party_count(self) -> int:
        return len(self.parties)

    def find_by_surface_form(self, surface: str) -> Party | None:
        needle = surface.strip().lower()
        for party in self.parties:
            if party.canonical_name.lower() == needle:
                return party
            if any(s.strip().lower() == needle for s in party.surface_forms):
                return party
        return None
