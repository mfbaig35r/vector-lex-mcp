"""Pipeline orchestrator — download from S3, process PDF, store in Supabase."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

from ..config import settings
from ..db.documents import (
    create_processing_run,
    complete_processing_run,
    get_file_record,
    insert_document,
    insert_validation,
    update_file_processing_status,
)
from ..db.chunks import insert_chunks
from ..db.similarities import recompute_similarities
from ..llm.client import embed_texts
from ..models.documents import LegalDocument
from ..models.validation import ValidationReport
from ..storage.s3 import download_file
from ..validation.checks import (
    validate_extraction,
    validate_structuring,
    validate_chunking,
    validate_end_to_end,
)
from .chunking import chunk_document
from .classification import classify_document
from .extraction import extract_pdf
from .structuring import parse_structure_result, structure_document

logger = logging.getLogger(__name__)


def run_pipeline(
    file_id: str,
    on_progress: Callable[[str, dict], None] | None = None,
) -> dict:
    """Run the full ingestion pipeline for a file_id.

    Stages: download → extract → classify → structure → validate →
            chunk → embed → store in Supabase.

    If on_progress is provided, it is called at each stage boundary with
    (stage_name, data_dict). Existing callers that omit on_progress are
    unaffected.

    Returns a summary dict with document_id, status, and validation info.
    """

    def _emit(stage: str, data: dict | None = None) -> None:
        if on_progress:
            on_progress(stage, data or {})

    # Look up file record
    file_rec = get_file_record(file_id)
    if not file_rec:
        raise ValueError(f"File {file_id} not found in files table")

    user_id = file_rec["user_id"]
    storage_key = file_rec["storage_key"]
    filename = file_rec["filename"]

    # Create processing run
    run_id = create_processing_run(file_id)
    update_file_processing_status(file_id, "processing")

    pdf_path: Path | None = None
    try:
        # --- Download from S3 ---
        _emit("download", {"filename": filename})
        t0 = time.monotonic()
        suffix = Path(filename).suffix or ".pdf"
        pdf_path = download_file(storage_key, suffix=suffix)
        logger.info(f"Downloaded {filename} to {pdf_path}")
        _emit("download_done", {"duration": round(time.monotonic() - t0, 2)})

        # --- Stage 1: Extraction ---
        _emit("extraction", {"filename": filename})
        t0 = time.monotonic()
        extraction = extract_pdf(pdf_path)
        validate_extraction(extraction)
        logger.info(f"Extracted {extraction.page_count} pages from {filename}")
        _emit(
            "extraction_done",
            {
                "pages": extraction.page_count,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 2: Classification ---
        _emit("classification", {"filename": filename})
        t0 = time.monotonic()
        pages_text = [p.text for p in extraction.pages]
        metadata = classify_document(
            filename=filename,
            pages_text=pages_text,
            page_count=extraction.page_count,
        )
        if extraction.is_transcript:
            metadata.is_transcript = True
        logger.info(f"Classified {filename} as {metadata.document_type}")
        _emit(
            "classification_done",
            {
                "document_type": metadata.document_type,
                "filing_party": metadata.filing_party,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 3: Structuring ---
        _emit("structuring", {"filename": filename})
        t0 = time.monotonic()
        structure_result = structure_document(
            full_text=extraction.full_text,
            document_type=metadata.document_type,
            is_transcript=metadata.is_transcript,
            filename=filename,
            pages_text=pages_text,
        )
        sections, transcript_turns, citations, exhibits, orders = parse_structure_result(
            structure_result, metadata.is_transcript
        )

        doc = LegalDocument(
            metadata=metadata,
            sections=sections,
            transcript_turns=transcript_turns,
            full_text=extraction.full_text,
            legal_citations=citations,
            exhibit_references=exhibits,
            court_orders=orders,
        )

        # Build structured_content for JSONB storage
        structured_content = {
            "sections": [s.model_dump() for s in sections],
            "transcript_turns": [t.model_dump() for t in transcript_turns],
            "legal_citations": citations,
            "exhibit_references": exhibits,
            "court_orders": orders,
        }

        # --- Stage 3b: Validate structuring ---
        struct_report = validate_structuring(doc, threshold=settings.structuring_coverage_threshold)
        for w in struct_report.warnings:
            logger.warning(w)
        _emit(
            "structuring_done",
            {
                "sections": len(sections),
                "coverage": struct_report.structuring_coverage,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 4: Store document ---
        _emit("store_document", {"filename": filename})
        t0 = time.monotonic()
        metadata_dict = metadata.model_dump()
        metadata_dict["attorneys"] = [a.model_dump() for a in metadata.attorneys]
        document_id = insert_document(
            file_id=file_id,
            user_id=user_id,
            source_filename=filename,
            full_text=extraction.full_text,
            metadata=metadata_dict,
            structured_content=structured_content,
        )
        logger.info(f"Stored document {document_id}")
        _emit(
            "store_document_done",
            {
                "document_id": document_id,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 5: Chunking ---
        _emit("chunking", {"document_id": document_id})
        t0 = time.monotonic()
        chunked = chunk_document(doc, document_id=document_id, enrich=settings.enrich_chunks)
        logger.info(f"Created {chunked.chunk_count} chunks for {filename}")

        # --- Stage 5b: Validate chunking ---
        chunk_report = validate_chunking(
            doc, chunked, threshold=settings.chunking_coverage_threshold
        )
        for w in chunk_report.warnings:
            logger.warning(w)

        e2e_report = validate_end_to_end(extraction.full_text, chunked, threshold=0.93)
        for w in e2e_report.warnings:
            logger.warning(w)
        _emit(
            "chunking_done",
            {
                "chunks": chunked.chunk_count,
                "coverage": chunk_report.chunking_coverage,
                "e2e_coverage": e2e_report.end_to_end_coverage,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 6: Embed + store chunks ---
        _emit("embedding", {"chunks": chunked.chunk_count})
        t0 = time.monotonic()
        chunk_texts = [c.text for c in chunked.chunks]
        embeddings = embed_texts(chunk_texts)

        chunk_dicts = []
        for chunk, emb in zip(chunked.chunks, embeddings):
            d = chunk.model_dump()
            d["embedding"] = emb
            chunk_dicts.append(d)

        insert_chunks(document_id, user_id, chunk_dicts)
        logger.info(f"Stored {len(chunk_dicts)} embedded chunks")
        _emit(
            "embedding_done",
            {
                "embedded": len(chunk_dicts),
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 7: Store validation ---
        _emit("validation", {"document_id": document_id})
        t0 = time.monotonic()
        combined_report = ValidationReport(
            structuring_coverage=struct_report.structuring_coverage,
            chunking_coverage=chunk_report.chunking_coverage,
            end_to_end_coverage=e2e_report.end_to_end_coverage,
            missing_segments=struct_report.missing_segments,
            warnings=struct_report.warnings + chunk_report.warnings + e2e_report.warnings,
            passed=struct_report.passed and chunk_report.passed and e2e_report.passed,
        )

        insert_validation(
            document_id=document_id,
            structuring_coverage=combined_report.structuring_coverage,
            chunking_coverage=combined_report.chunking_coverage,
            end_to_end_coverage=combined_report.end_to_end_coverage,
            passed=combined_report.passed,
            warnings=combined_report.warnings,
            missing_segments=combined_report.missing_segments,
        )
        _emit(
            "validation_done",
            {
                "passed": combined_report.passed,
                "duration": round(time.monotonic() - t0, 2),
            },
        )

        # --- Stage 8: Recompute document similarities ---
        _emit("similarities", {"user_id": user_id})
        t0 = time.monotonic()
        recompute_similarities(user_id)
        _emit("similarities_done", {"duration": round(time.monotonic() - t0, 2)})

        # --- Done ---
        complete_processing_run(run_id, status="succeeded")
        update_file_processing_status(file_id, "processed")

        logger.info(
            f"Pipeline complete for {filename}: "
            f"structuring={struct_report.structuring_coverage:.1%}, "
            f"chunking={chunk_report.chunking_coverage:.1%}, "
            f"e2e={e2e_report.end_to_end_coverage:.1%}"
        )

        result = {
            "document_id": document_id,
            "file_id": file_id,
            "status": "succeeded",
            "chunks": chunked.chunk_count,
            "validation": combined_report.model_dump(),
        }
        _emit("complete", result)
        return result

    except Exception as e:
        logger.exception(f"Pipeline failed for {filename}")
        complete_processing_run(run_id, status="failed", error=str(e))
        update_file_processing_status(file_id, "failed")
        error_result = {
            "file_id": file_id,
            "status": "failed",
            "error": str(e),
        }
        _emit("error", error_result)
        return error_result

    finally:
        # Clean up temp file
        if pdf_path and pdf_path.exists():
            try:
                os.unlink(pdf_path)
            except OSError:
                pass
