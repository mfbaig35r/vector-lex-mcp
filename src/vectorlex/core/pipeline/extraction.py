"""PDF text extraction using pdfplumber, with vision OCR fallback for scanned pages."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pdfplumber

from ..models.extraction import ExtractionResult, PageText

logger = logging.getLogger(__name__)

# Pages with fewer chars than this are considered empty (likely scanned)
_EMPTY_PAGE_THRESHOLD = 20


def extract_pdf(pdf_path: str | Path) -> ExtractionResult:
    """Extract text from a PDF page-by-page.

    Uses pdfplumber for text-based pages. If more than half the pages are
    empty (scanned images), falls back to vision OCR for those pages.
    """
    pdf_path = Path(pdf_path)
    pages: list[PageText] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append(PageText(page_number=i, text=text))

    # Detect scanned pages
    empty_pages = [p for p in pages if len(p.text.strip()) < _EMPTY_PAGE_THRESHOLD]

    if len(empty_pages) > len(pages) * 0.5 and len(pages) > 1:
        logger.info(
            f"{pdf_path.name}: {len(empty_pages)}/{len(pages)} pages empty, "
            f"running vision OCR"
        )
        pages = _ocr_empty_pages(pdf_path, pages)

    full_text = "\n\n".join(p.text for p in pages)
    is_transcript = _detect_transcript(full_text, pages)

    return ExtractionResult(
        pages=pages,
        full_text=full_text,
        page_count=len(pages),
        is_transcript=is_transcript,
    )


def _ocr_empty_pages(pdf_path: Path, pages: list[PageText]) -> list[PageText]:
    """Run vision OCR on pages that pdfplumber couldn't extract text from."""
    from ..llm.ocr import ocr_pdf_pages

    empty_page_nums = [
        p.page_number for p in pages
        if len(p.text.strip()) < _EMPTY_PAGE_THRESHOLD
    ]

    if not empty_page_nums:
        return pages

    ocr_results = ocr_pdf_pages(pdf_path, empty_page_nums)

    updated: list[PageText] = []
    for page in pages:
        if page.page_number in ocr_results:
            updated.append(PageText(
                page_number=page.page_number,
                text=ocr_results[page.page_number],
            ))
        else:
            updated.append(page)

    ocr_count = sum(1 for pn in empty_page_nums if pn in ocr_results)
    logger.info(f"OCR recovered {ocr_count} pages for {pdf_path.name}")
    return updated


def _detect_transcript(full_text: str, pages: list[PageText]) -> bool:
    """Detect if a document is a transcript based on line-numbered Q&A format."""
    line_number_pattern = re.compile(r"^\d{1,2}\s+\S", re.MULTILINE)
    qa_pattern = re.compile(r"^\d{1,2}\s+(Q\s|A\s|Q\.|A\.)", re.MULTILINE)
    speaker_pattern = re.compile(
        r"^\d{1,2}\s+(THE COURT|MR\.|MS\.|MRS\.)", re.MULTILINE
    )

    mid = len(pages) // 2
    sample_pages = pages[1:5] + pages[mid : mid + 3]
    sample_text = "\n".join(p.text for p in sample_pages)

    line_matches = len(line_number_pattern.findall(sample_text))
    qa_matches = len(qa_pattern.findall(sample_text))
    speaker_matches = len(speaker_pattern.findall(sample_text))

    filename_hint = any(
        kw in (pages[0].text if pages else "").upper()
        for kw in ["TRANSCRIPT", "DEPOSITION"]
    )

    return (line_matches > 20 and (qa_matches > 2 or speaker_matches > 5)) or filename_hint
