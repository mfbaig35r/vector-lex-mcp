"""Download files from Supabase S3-compatible storage."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import boto3

from ..config import settings

logger = logging.getLogger(__name__)

_client = None


def _get_s3_client():
    """Return a lazily-initialized boto3 S3 client for Supabase storage."""
    global _client
    if _client is None:
        _client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
        )
    return _client


def download_file(storage_key: str, suffix: str = ".pdf") -> Path:
    """Download a file from S3 to a temp file. Returns the local path.

    Caller is responsible for cleaning up the temp file.
    """
    client = _get_s3_client()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp.name)
    tmp.close()

    logger.info(f"Downloading s3://{settings.s3_bucket}/{storage_key} -> {tmp_path}")
    client.download_file(settings.s3_bucket, storage_key, str(tmp_path))

    return tmp_path
