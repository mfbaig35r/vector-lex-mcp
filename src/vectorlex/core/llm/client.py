"""Shared OpenAI client singleton and embedding helper."""

from __future__ import annotations

from openai import OpenAI

from ..config import settings

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Return a lazily-initialized OpenAI client singleton."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed texts via OpenAI. Returns list of embedding vectors."""
    resp = get_client().embeddings.create(
        input=texts,
        model=settings.embedding_model,
    )
    return [item.embedding for item in resp.data]
