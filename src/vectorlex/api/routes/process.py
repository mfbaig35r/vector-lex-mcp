"""Document processing endpoint — triggers the ingestion pipeline."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends

from vectorlex.core.pipeline.orchestrator import run_pipeline
from ..deps import verify_processor_secret

router = APIRouter(tags=["processing"])


@router.post("/process/{file_id}")
async def process_file(
    file_id: str,
    background_tasks: BackgroundTasks,
    _secret: str = Depends(verify_processor_secret),
):
    """Trigger the document processing pipeline for a file.

    Runs asynchronously in a background task. Check file_processing_runs
    table for status updates.
    """
    background_tasks.add_task(run_pipeline, file_id)
    return {"status": "processing", "file_id": file_id}
