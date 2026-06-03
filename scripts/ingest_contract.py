#!/usr/bin/env python
"""End-to-end ingestion of a contract PDF through vectorlex + contract_theory.

Steps:
  1. Upload the PDF to Supabase S3 under contracts/<uuid>.pdf
  2. Insert a row in the `files` table pointing at the storage_key
  3. Run core.pipeline.orchestrator.run_pipeline (extract -> classify ->
     structure -> chunk -> embed -> store)
  4. Run contract_theory.pipeline.orchestrator.analyze_contract on the
     resulting document_id

Usage:
  uv run python scripts/ingest_contract.py \\
      --pdf path/to/contract.pdf \\
      --user-id 0aea2f64-... \\
      [--skip-analysis]
"""

from __future__ import annotations

import argparse
import logging
import mimetypes
import sys
import uuid
from pathlib import Path

import boto3

from vectorlex.contract_theory.pipeline.orchestrator import analyze_contract
from vectorlex.core.config import settings
from vectorlex.core.db.connection import db_cursor
from vectorlex.core.db.documents import get_document_by_file_id
from vectorlex.core.pipeline.orchestrator import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("ingest_contract")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to the contract PDF")
    parser.add_argument("--user-id", required=True, help="Owning user UUID")
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip the contract-theory analysis step",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        print(f"file not found: {pdf_path}", file=sys.stderr)
        return 2

    # --- 1. upload ---
    file_uuid = str(uuid.uuid4())
    storage_key = f"contracts/{file_uuid}{pdf_path.suffix.lower()}"
    size_bytes = pdf_path.stat().st_size
    mime_type = mimetypes.guess_type(pdf_path.name)[0] or "application/pdf"

    logger.info(f"uploading {pdf_path.name} ({size_bytes} bytes) -> s3://{settings.s3_bucket}/{storage_key}")
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key_id,
        aws_secret_access_key=settings.s3_secret_access_key,
        region_name=settings.s3_region,
    )
    s3.upload_file(
        str(pdf_path),
        settings.s3_bucket,
        storage_key,
        ExtraArgs={"ContentType": mime_type},
    )
    logger.info("upload complete")

    # --- 2. files row ---
    file_id = str(uuid.uuid4())
    sanitized = pdf_path.name.replace(" ", "_")
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO files (
                id, user_id, filename, sanitized_filename, storage_key,
                mime_type, mime_type_hint, size_bytes, size_bytes_claimed,
                extension, upload_status, processing_status, uploaded_at
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, 'uploaded', 'pending', NOW()
            )
            """,
            [
                file_id,
                args.user_id,
                pdf_path.name,
                sanitized,
                storage_key,
                mime_type,
                mime_type,
                size_bytes,
                size_bytes,
                pdf_path.suffix.lstrip(".").lower(),
            ],
        )
    logger.info(f"inserted files row: file_id={file_id}")

    # --- 3. core ingestion ---
    logger.info("running core ingestion pipeline (extract -> classify -> structure -> chunk -> embed)")

    def on_progress(stage, data):
        kvs = " ".join(f"{k}={v}" for k, v in data.items() if k != "filename")
        logger.info(f"[core/{stage}] {kvs}")

    result = run_pipeline(file_id, on_progress=on_progress)
    if result.get("status") != "succeeded":
        logger.error(f"core ingestion failed: {result}")
        return 1
    document_id = result["document_id"]
    logger.info(f"core ingestion succeeded: document_id={document_id}")
    logger.info(
        f"validation: structuring={result['validation']['structuring_coverage']:.1%} "
        f"chunking={result['validation']['chunking_coverage']:.1%} "
        f"e2e={result['validation']['end_to_end_coverage']:.1%}"
    )

    if args.skip_analysis:
        logger.info("skipping contract-theory analysis")
        print(f"file_id={file_id}")
        print(f"document_id={document_id}")
        return 0

    # --- 4. contract-theory analysis ---
    logger.info("running contract-theory analysis pipeline")

    def ct_progress(stage, data):
        kvs = " ".join(f"{k}={v}" for k, v in data.items() if k not in ("document_id",))
        logger.info(f"[ct/{stage}] {kvs}")

    summary = analyze_contract(document_id, on_progress=ct_progress)
    if summary.get("status") != "succeeded":
        logger.error(f"contract-theory analysis failed: {summary}")
        return 1

    print()
    print("=== INGESTION COMPLETE ===")
    print(f"file_id:           {file_id}")
    print(f"document_id:       {document_id}")
    print(f"profile_id:        {summary['profile_id']}")
    print(f"balance_score:     {summary['balance_score']}")
    print(f"clauses:           {summary['clause_count']}")
    print(f"parties:           {summary['party_count']}")
    print(f"attributions:      {summary['attribution_count']}")
    print(f"findings:          {summary['finding_count']}")
    print(f"validation_passed: {summary['validation_passed']}")
    print(f"duration:          {summary['duration_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
