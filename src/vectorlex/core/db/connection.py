"""PostgreSQL connection with pgvector support."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator

import psycopg
from pgvector.psycopg import register_vector

from ..config import settings

logger = logging.getLogger(__name__)

_conn: psycopg.Connection | None = None


def get_connection() -> psycopg.Connection:
    """Return a lazily-initialized PostgreSQL connection with pgvector registered."""
    global _conn
    if _conn is not None and not _conn.closed:
        return _conn

    logger.info("Connecting to PostgreSQL")
    _conn = psycopg.connect(settings.database_url, autocommit=True, prepare_threshold=None)
    register_vector(_conn)
    return _conn


@contextmanager
def db_cursor() -> Generator[psycopg.Cursor, None, None]:
    """Context manager that yields a cursor and commits on success."""
    conn = get_connection()
    with conn.cursor() as cur:
        yield cur


@contextmanager
def db_transaction() -> Generator[psycopg.Cursor, None, None]:
    """Context manager for explicit transactions (autocommit is off within)."""
    conn = get_connection()
    with conn.transaction():
        with conn.cursor() as cur:
            yield cur


def close():
    """Close the PostgreSQL connection."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None
