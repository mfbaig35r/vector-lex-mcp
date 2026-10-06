"""In-memory session management for RAG chat."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

SESSION_TTL = 3600  # 1 hour
MAX_HISTORY_PAIRS = 20  # 20 user/assistant turn-pairs = 40 messages


@dataclass
class Session:
    session_id: str
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


_sessions: dict[str, Session] = {}


def _evict_stale() -> None:
    """Remove sessions older than TTL."""
    now = time.time()
    stale = [sid for sid, s in _sessions.items() if now - s.last_active > SESSION_TTL]
    for sid in stale:
        del _sessions[sid]


def get_or_create_session(session_id: str | None = None) -> tuple[str, list[dict]]:
    """Return (session_id, messages). Creates a new session if needed."""
    _evict_stale()

    if session_id and session_id in _sessions:
        session = _sessions[session_id]
        session.last_active = time.time()
        return session.session_id, session.messages

    new_id = session_id or str(uuid.uuid4())
    session = Session(session_id=new_id)
    _sessions[new_id] = session
    return new_id, session.messages


def trim_history(messages: list[dict]) -> list[dict]:
    """Keep only the last MAX_HISTORY_PAIRS user/assistant turn-pairs."""
    pairs: list[dict] = [m for m in messages if m["role"] in ("user", "assistant")]
    if len(pairs) <= MAX_HISTORY_PAIRS * 2:
        return messages
    kept = pairs[-(MAX_HISTORY_PAIRS * 2) :]
    return kept
