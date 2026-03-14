"""FastAPI dependencies — auth and common."""

from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from vectorlex.core.config import settings

_bearer = HTTPBearer()


async def verify_processor_secret(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> str:
    """Verify the processor secret bearer token."""
    if credentials.credentials != settings.processor_secret:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid processor secret",
        )
    return credentials.credentials
