"""FastAPI application."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from vectorlex.contract_theory.config import contract_theory_settings as _ct_settings

from .routes import console, documents, health, process, rag, search

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vector Lex API",
    description="Legal document intelligence — processing, search, and RAG",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(process.router)
app.include_router(documents.router)
app.include_router(search.router)
app.include_router(rag.router)
app.include_router(console.router)

# Contract theory (opt-in, env-gated)
if _ct_settings.contract_theory_enabled:
    from vectorlex.contract_theory.api.routes import router as _ct_router

    app.include_router(_ct_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(
        status_code=500,
        content={"error": str(exc)},
    )
