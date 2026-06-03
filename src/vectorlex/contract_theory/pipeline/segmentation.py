"""Clause segmentation: turn a document's Section tree into a flat list of
Clause records with hierarchy preserved via parent_clause_id and clause_path.

Pipeline:
  1. Load the document's structured_content from the public.documents row.
  2. Walk the Section tree depth-first, allocating a Clause per substantive
     section. Skippable sections (TOC, signature blocks, exhibit indices)
     are bypassed but their subsections are still recursed.
  3. Assign source_chunk_ids by page-range overlap with public.document_chunks.
  4. Classify clauses in batches via LLM. The LLM assigns clause_type_raw,
     clause_type_canonical (constrained to CANONICAL_CLAUSE_TYPES or null),
     and enforceability.

Notes:
  - Section labels in vectorlex.core are court-document-flavored. We ignore
    section_type during the walk and rely on heading/content/page_range only.
    The LLM call assigns contract-specific clause types independently.
  - char_start/char_end are left None for now; page-range coverage is the
    span signal we propagate to attribution.
"""

from __future__ import annotations

import json
import logging
import uuid

from ...core.config import settings as core_settings
from ...core.db.chunks import get_chunks_for_document
from ...core.db.documents import get_document
from ...core.llm.client import get_client
from ...core.llm.json_repair import safe_parse
from ..config import CANONICAL_CLAUSE_TYPES
from ..models.clauses import Clause, ClauseTree
from ..prompts import CLAUSE_CLASSIFICATION_PROMPT

logger = logging.getLogger(__name__)

_CANONICAL_SET = frozenset(CANONICAL_CLAUSE_TYPES)

_SKIP_SECTION_TYPES = frozenset(
    {
        "caption",
        "header",
        "signature",
        "exhibit_list",
        "index",
    }
)

_SKIP_HEADING_KEYWORDS = (
    "table of contents",
    "signatures",
    "signature page",
    "execution",
    "exhibit list",
    "index of exhibits",
)

# Clamp per-clause text sent to the LLM to control token cost. The Clause.text
# in the DB still holds the full content; only the classification call sees a
# truncated copy.
_LLM_CLAUSE_TEXT_LIMIT = 2000

# Batch size for classification calls. Tuned for gpt-4o token budgets assuming
# average clause length under _LLM_CLAUSE_TEXT_LIMIT.
_DEFAULT_BATCH_SIZE = 12


def segment_contract(document_id: str) -> ClauseTree:
    """Contract-aware end-to-end segmentation. Bypasses the court-flavored
    structured_content stored on documents and runs structure_contract over
    full_text instead. This is the entry point used by the analyze_contract
    orchestrator.
    """
    # Imported lazily so segment_document remains usable when contract-theory
    # structuring isn't needed.
    from .structuring import structure_contract

    doc = get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")

    full_text = doc.get("full_text") or ""
    if not full_text.strip():
        logger.warning("Document %s has no full_text; segmentation will be empty", document_id)
        return ClauseTree(document_id=document_id, clauses=[], root_clause_ids=[])

    sections_dicts = structure_contract(full_text=full_text)
    logger.info(
        "structure_contract produced %d root sections (%d total nodes)",
        len(sections_dicts),
        _count_section_nodes(sections_dicts),
    )

    counter = [0]
    clauses = _walk_sections(sections_dicts, document_id, counter, parent_id=None, parent_path="")
    logger.info(f"Built {len(clauses)} clause skeletons for document {document_id}")

    chunks = get_chunks_for_document(document_id)
    _assign_source_chunks(clauses, chunks)

    classify_clauses(clauses)

    root_ids = [c.id for c in clauses if not c.parent_clause_id and c.id]
    return ClauseTree(
        document_id=document_id,
        clauses=clauses,
        root_clause_ids=root_ids,
    )


def _count_section_nodes(sections: list[dict]) -> int:
    n = 0
    for s in sections:
        n += 1
        n += _count_section_nodes(s.get("subsections") or [])
    return n


def segment_document(document_id: str) -> ClauseTree:
    """End-to-end segmentation for a single document. Returns an unpersisted
    ClauseTree. Caller is responsible for inserting via db.clauses.insert_clauses.

    Uses core's court-flavored structured_content. For contract-theory analysis
    on commercial contracts, call segment_contract instead.
    """
    doc = get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")

    structured = doc.get("structured_content") or {}
    raw_sections = structured.get("sections") or []

    # 1. Deterministic skeleton walk
    counter = [0]
    clauses = _walk_sections(raw_sections, document_id, counter, parent_id=None, parent_path="")
    logger.info(
        f"Built {len(clauses)} clause skeletons from "
        f"{len(raw_sections)} root sections for document {document_id}"
    )

    # 2. Source chunk mapping by page overlap
    chunks = get_chunks_for_document(document_id)
    _assign_source_chunks(clauses, chunks)

    # 3. LLM classification in batches
    classify_clauses(clauses)

    # 4. Build root list
    root_ids = [c.id for c in clauses if not c.parent_clause_id and c.id]

    return ClauseTree(
        document_id=document_id,
        clauses=clauses,
        root_clause_ids=root_ids,
    )


# ---------------------------------------------------------------------------
# Skeleton walk
# ---------------------------------------------------------------------------


def _walk_sections(
    sections: list[dict],
    document_id: str,
    counter: list[int],
    parent_id: str | None,
    parent_path: str,
) -> list[Clause]:
    """Depth-first walk over a Section tree (in dict form from JSONB).

    counter is a single-element list used as a mutable integer for clause_index.
    """
    out: list[Clause] = []
    for i, section in enumerate(sections, start=1):
        path = f"{parent_path}.{i}" if parent_path else str(i)
        subsections = section.get("subsections") or []

        if _should_skip(section):
            out.extend(
                _walk_sections(subsections, document_id, counter, parent_id, path)
            )
            continue

        heading = section.get("heading") or None
        content = section.get("content") or ""
        page_range = section.get("page_range") or [None, None]
        page_start = page_range[0] if isinstance(page_range, list) and len(page_range) >= 1 else None
        page_end = page_range[1] if isinstance(page_range, list) and len(page_range) >= 2 else None

        clause = Clause(
            id=str(uuid.uuid4()),
            document_id=document_id,
            parent_clause_id=parent_id,
            clause_index=counter[0],
            clause_path=path,
            heading=heading,
            text=content,
            page_start=page_start,
            page_end=page_end,
            char_start=section.get("char_start"),
            char_end=section.get("char_end"),
        )
        counter[0] += 1
        out.append(clause)
        out.extend(_walk_sections(subsections, document_id, counter, clause.id, path))
    return out


def _should_skip(section: dict) -> bool:
    section_type = (section.get("section_type") or "").lower()
    if section_type in _SKIP_SECTION_TYPES:
        return False if section.get("subsections") else True
    heading = (section.get("heading") or "").lower()
    if any(kw in heading for kw in _SKIP_HEADING_KEYWORDS):
        return False if section.get("subsections") else True
    content = section.get("content") or ""
    if not content.strip() and not section.get("subsections"):
        return True
    return False


# ---------------------------------------------------------------------------
# Source chunk mapping
# ---------------------------------------------------------------------------


def _assign_source_chunks(clauses: list[Clause], chunks: list[dict]) -> None:
    """Mutate clauses in place: set source_chunk_ids to chunk IDs whose
    page range overlaps the clause's page range.
    """
    if not chunks:
        return
    for clause in clauses:
        if clause.page_start is None or clause.page_end is None:
            continue
        overlapping: list[str] = []
        for chunk in chunks:
            ks = chunk.get("page_start")
            ke = chunk.get("page_end")
            if ks is None or ke is None:
                continue
            if not (clause.page_end < ks or clause.page_start > ke):
                overlapping.append(chunk["id"])
        clause.source_chunk_ids = overlapping


# ---------------------------------------------------------------------------
# LLM classification
# ---------------------------------------------------------------------------


def classify_clauses(
    clauses: list[Clause],
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> list[Clause]:
    """Assign clause_type_raw, clause_type_canonical, and enforceability to
    each clause via batched LLM calls. Mutates and returns the same list.

    Clauses with empty text are skipped (left with raw=None, canonical=None,
    enforceability="unknown") and counted as a soft failure for later validation.
    """
    if not clauses:
        return clauses

    classifiable = [c for c in clauses if (c.text or "").strip()]
    if not classifiable:
        logger.warning("No classifiable clauses; all text fields empty")
        return clauses

    by_index = {c.clause_index: c for c in classifiable}

    for batch_start in range(0, len(classifiable), batch_size):
        batch = classifiable[batch_start : batch_start + batch_size]
        try:
            results = _classify_batch(batch)
        except Exception as exc:
            logger.warning(
                f"Classification batch {batch_start}-{batch_start + len(batch)} "
                f"failed: {exc}; leaving clauses unclassified"
            )
            continue

        for result in results:
            idx = result.get("clause_index")
            target = by_index.get(idx)
            if not target:
                continue
            raw = (result.get("clause_type_raw") or "").strip() or None
            canonical = result.get("clause_type_canonical")
            if canonical is not None:
                canonical = str(canonical).strip().lower() or None
                if canonical and canonical not in _CANONICAL_SET:
                    canonical = None
            enforceability = (result.get("enforceability") or "unknown").strip().lower()
            if enforceability not in {"enforceable", "ambiguous", "unenforceable", "unknown"}:
                enforceability = "unknown"

            target.clause_type_raw = raw
            target.clause_type_canonical = canonical
            target.enforceability = enforceability

    return clauses


def _classify_batch(batch: list[Clause]) -> list[dict]:
    """Send one batch of clauses to the LLM and parse the classification array."""
    payload = {
        "clauses": [
            {
                "clause_index": c.clause_index,
                "clause_path": c.clause_path,
                "heading": c.heading,
                "text": (c.text or "")[:_LLM_CLAUSE_TEXT_LIMIT],
            }
            for c in batch
        ]
    }

    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": CLAUSE_CLASSIFICATION_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_object"},
        max_tokens=core_settings.max_tokens,
        temperature=0,
    )

    raw = response.choices[0].message.content or "{}"
    parsed = safe_parse(raw)
    classifications = parsed.get("classifications")
    if not isinstance(classifications, list):
        logger.warning("LLM returned no classifications array; got keys=%s", list(parsed.keys()))
        return []
    return classifications
