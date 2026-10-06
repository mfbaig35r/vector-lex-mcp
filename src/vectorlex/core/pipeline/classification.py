"""LLM-based document classification and metadata extraction."""

from __future__ import annotations

import logging
from datetime import date

from ..config import settings
from ..llm.client import get_client
from ..llm.json_repair import safe_parse
from ..llm.prompts import CLASSIFICATION_PROMPT
from ..models.documents import Attorney, DocumentMetadata

logger = logging.getLogger(__name__)


def classify_document(
    filename: str,
    pages_text: list[str],
    page_count: int,
) -> DocumentMetadata:
    """Classify a document using LLM analysis of the first two pages.

    Returns DocumentMetadata with all extracted fields. Falls back to
    unknown values on failure — never crashes the pipeline.
    """
    preview = "\n\n".join(pages_text[:2])
    user_msg = f"Filename: {filename}\n\n--- DOCUMENT TEXT (first 2 pages) ---\n{preview}"

    try:
        result = _call_llm(user_msg)
    except Exception as e:
        logger.error(f"Classification failed for {filename}: {e}")
        return _fallback_metadata(filename, page_count)

    return _parse_result(result, filename, page_count)


def _call_llm(user_msg: str, retry: bool = True) -> dict:
    """Call LLM for classification. Retries once on failure."""
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": CLASSIFICATION_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            max_tokens=1024,
            temperature=0,
        )
        raw = response.choices[0].message.content or "{}"
        result = safe_parse(raw)
        if result:
            return result
        raise ValueError("Empty parse result")
    except Exception:
        if retry:
            logger.warning("Classification retry with simpler prompt")
            return _call_llm(user_msg, retry=False)
        raise


def _parse_result(
    result: dict,
    filename: str,
    page_count: int,
) -> DocumentMetadata:
    """Parse LLM JSON result into DocumentMetadata."""
    # Filing date
    filing_date = None
    date_str = result.get("filing_date")
    if date_str:
        try:
            filing_date = date.fromisoformat(date_str)
        except (ValueError, TypeError):
            pass

    # Attorneys
    attorneys: list[Attorney] = []
    for a in result.get("attorneys", []):
        if isinstance(a, dict) and a.get("name"):
            attorneys.append(
                Attorney(
                    name=a["name"],
                    bar_number=a.get("bar_number"),
                    representing=a.get("representing"),
                )
            )

    return DocumentMetadata(
        source_filename=filename,
        document_title=result.get("document_title"),
        case_number=result.get("case_number"),
        court=result.get("court"),
        judge=result.get("judge"),
        filing_date=filing_date,
        document_type=result.get("document_type") or "unknown",
        filing_party=result.get("filing_party") or "unknown",
        is_transcript=bool(result.get("is_transcript", False)),
        attorneys=attorneys,
        page_count=page_count,
    )


def _fallback_metadata(filename: str, page_count: int) -> DocumentMetadata:
    """Return metadata with all unknown fields."""
    return DocumentMetadata(
        source_filename=filename,
        page_count=page_count,
    )
