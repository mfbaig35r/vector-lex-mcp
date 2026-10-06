#!/usr/bin/env python
"""Standalone segmentation test harness.

Runs the contract-theory segmentation pipeline against a raw PDF without
touching Supabase or S3. Useful for iterating on segmentation quality before
committing to a full ingestion run.

Pipeline:
  1. extract_pdf(path)                          -- core extraction
  2. classify_document(...)                     -- core classification
  3. structure_document(...)                    -- core structuring
  4. parse_structure_result(...)                -- normalize sections
  5. contract_theory._walk_sections             -- clause skeleton
  6. contract_theory.classify_clauses           -- LLM clause classification

Output: JSON to stdout (or --out) with the clause tree, a summary block,
and the raw section_type/heading distribution so we can eyeball whether
the court-flavored structuring prompt produces a usable tree on a contract.

Usage:
  uv run python scripts/test_segmentation.py path/to/contract.pdf
  uv run python scripts/test_segmentation.py path/to/contract.pdf --out out.json
  uv run python scripts/test_segmentation.py path/to/contract.pdf --skip-classify
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from vectorlex.contract_theory.pipeline.attribution import attribute_clauses
from vectorlex.contract_theory.pipeline.parties import resolve_parties
from vectorlex.contract_theory.pipeline.segmentation import (
    _walk_sections,
    classify_clauses,
)
from vectorlex.contract_theory.pipeline.structuring import structure_contract
from vectorlex.contract_theory.validation.checks import (
    build_contract_validation_report,
)
from vectorlex.core.pipeline.classification import classify_document
from vectorlex.core.pipeline.extraction import extract_pdf
from vectorlex.core.pipeline.structuring import (
    parse_structure_result,
    structure_document,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("test_segmentation")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to a contract PDF")
    parser.add_argument("--out", help="Write JSON output to this path instead of stdout")
    parser.add_argument(
        "--skip-classify",
        action="store_true",
        help="Skip the LLM clause-classification pass (deterministic skeleton only)",
    )
    parser.add_argument(
        "--document-id",
        default="test-doc",
        help="Synthetic document_id to stamp on clauses (default: test-doc)",
    )
    parser.add_argument(
        "--use-contract-structuring",
        action="store_true",
        help=(
            "Use contract_theory.pipeline.structuring.structure_contract instead "
            "of core.pipeline.structuring.structure_document. Faster, contract-"
            "tuned, with char-offset anchoring."
        ),
    )
    parser.add_argument(
        "--skip-parties",
        action="store_true",
        help="Skip the party resolution pass (otherwise runs after segmentation)",
    )
    parser.add_argument(
        "--skip-attribution",
        action="store_true",
        help="Skip the attribution pass (otherwise runs after party resolution)",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        print(f"file not found: {pdf_path}", file=sys.stderr)
        return 2

    # --- Stage 1: extraction ---
    logger.info("extracting %s", pdf_path.name)
    extraction = extract_pdf(pdf_path)
    pages_text = [p.text for p in extraction.pages]
    logger.info("extracted %d pages (%d chars)", extraction.page_count, len(extraction.full_text))

    # --- Stage 2: classification ---
    logger.info("classifying document")
    metadata = classify_document(
        filename=pdf_path.name,
        pages_text=pages_text,
        page_count=extraction.page_count,
    )
    logger.info(
        "document_type=%s filing_party=%s",
        metadata.document_type,
        metadata.filing_party,
    )

    # --- Stage 3: structuring ---
    if args.use_contract_structuring:
        logger.info("structuring with contract-aware step (char-window LLM, marker anchoring)")
        sections_dicts = structure_contract(
            full_text=extraction.full_text,
            pages_text=pages_text,
        )
    else:
        logger.info("structuring (court-flavored prompt; results may be quirky on contracts)")
        structure_raw = structure_document(
            full_text=extraction.full_text,
            document_type=metadata.document_type,
            is_transcript=metadata.is_transcript,
            filename=pdf_path.name,
            pages_text=pages_text,
        )
        sections_objs, _turns, citations, exhibits, orders = parse_structure_result(
            structure_raw, metadata.is_transcript
        )
        sections_dicts = [s.model_dump() for s in sections_objs]
        _normalize_page_range(sections_dicts)

    logger.info(
        "got %d root sections, %d total nodes",
        len(sections_dicts),
        _count_nodes(sections_dicts),
    )

    section_type_dist = _collect_section_types(sections_dicts)
    logger.info("section_type distribution: %s", dict(section_type_dist.most_common()))

    # --- Stage 4: clause skeleton walk ---
    counter = [0]
    clauses = _walk_sections(
        sections_dicts,
        document_id=args.document_id,
        counter=counter,
        parent_id=None,
        parent_path="",
    )
    logger.info("built %d clause skeletons", len(clauses))

    # --- Stage 5: clause classification (optional) ---
    if not args.skip_classify:
        logger.info("classifying clauses via LLM")
        classify_clauses(clauses)

    # --- Stage 6: party resolution (optional) ---
    parties: list = []
    if not args.skip_parties:
        logger.info("resolving parties via LLM")
        try:
            party_resolution = resolve_parties(
                document_id=args.document_id,
                clauses=clauses,
                full_text=extraction.full_text,
            )
            parties = party_resolution.parties
            logger.info(
                "resolved %d parties: %s",
                len(parties),
                [p.canonical_name for p in parties],
            )
        except Exception as exc:
            logger.warning("party resolution failed: %s", exc)

    # --- Stage 7: attribution (optional) ---
    attributions: list = []
    if not args.skip_attribution and parties:
        logger.info("attributing %d clauses across %d parties", len(clauses), len(parties))
        try:
            attributions = attribute_clauses(clauses, parties)
            attributed = sum(1 for a in attributions if a.favored_party_id)
            logger.info(
                "produced %d attributions (%d with favored_party_id)",
                len(attributions),
                attributed,
            )
        except Exception as exc:
            logger.warning("attribution failed: %s", exc)

    # --- Validation gates ---
    val_report = build_contract_validation_report(
        clauses=clauses,
        attributions=attributions,
        parties=parties,
        findings=[],
    )

    # --- Output ---
    summary = _summarize(clauses, section_type_dist, parties, attributions, val_report)
    output = {
        "pdf": str(pdf_path),
        "document_type_detected": metadata.document_type,
        "filing_party_detected": metadata.filing_party,
        "page_count": extraction.page_count,
        "full_text_chars": len(extraction.full_text),
        "root_sections": len(sections_dicts),
        "total_section_nodes": _count_nodes(sections_dicts),
        "section_type_distribution": dict(section_type_dist.most_common()),
        "summary": summary,
        "validation": val_report.model_dump(),
        "parties": [p.model_dump() for p in parties],
        "attributions": [a.model_dump() for a in attributions],
        "clauses": [c.model_dump() for c in clauses],
    }

    payload = json.dumps(output, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(payload)
        logger.info("wrote %s", args.out)
    else:
        print(payload)

    return 0


def _normalize_page_range(sections: list[dict]) -> None:
    """Section dicts from parse_structure_result have page_start/page_end fields,
    not page_range. The walker expects page_range = [start, end]. Convert in place.
    """
    for s in sections:
        if "page_range" not in s or s.get("page_range") is None:
            ps = s.get("page_start")
            pe = s.get("page_end")
            if ps is not None or pe is not None:
                s["page_range"] = [ps, pe]
        if s.get("subsections"):
            _normalize_page_range(s["subsections"])


def _count_nodes(sections: list[dict]) -> int:
    n = 0
    for s in sections:
        n += 1
        n += _count_nodes(s.get("subsections") or [])
    return n


def _collect_section_types(sections: list[dict], acc: Counter | None = None) -> Counter:
    if acc is None:
        acc = Counter()
    for s in sections:
        acc[s.get("section_type") or "<none>"] += 1
        _collect_section_types(s.get("subsections") or [], acc)
    return acc


def _summarize(
    clauses, section_type_dist: Counter, parties=None, attributions=None, val_report=None
) -> dict:
    """Compact, human-readable summary that prints first in the output for eyeball
    checks before scrolling the full clause list.
    """
    canonical = Counter(c.clause_type_canonical for c in clauses if c.clause_type_canonical)
    raw_samples = [
        {"path": c.clause_path, "heading": c.heading, "raw": c.clause_type_raw}
        for c in clauses[:10]
    ]
    enforceability = Counter(c.enforceability for c in clauses)
    unclassified = sum(1 for c in clauses if not c.clause_type_raw and not c.clause_type_canonical)
    party_summary = []
    if parties:
        party_summary = [
            {
                "canonical_name": p.canonical_name,
                "role": p.role,
                "surface_forms": p.surface_forms,
                "is_counterparty": p.is_counterparty,
            }
            for p in parties
        ]

    # Per-party rollup from attributions
    favored_counts: Counter = Counter()
    favored_delta_sum: dict[str, float] = {}
    obligation_counts: Counter = Counter()
    risk_bearer_counts: Counter = Counter()
    if attributions:
        party_by_id = {p.id: p for p in (parties or []) if p.id}
        for a in attributions:
            if a.favored_party_id:
                favored_counts[a.favored_party_id] += 1
                favored_delta_sum[a.favored_party_id] = (
                    favored_delta_sum.get(a.favored_party_id, 0.0) + a.favorability_delta
                )
            if a.obligated_party_id:
                obligation_counts[a.obligated_party_id] += 1
            if a.risk_bearer_party_id:
                risk_bearer_counts[a.risk_bearer_party_id] += 1
        party_rollup = []
        for pid, p in party_by_id.items():
            party_rollup.append(
                {
                    "canonical_name": p.canonical_name,
                    "role": p.role,
                    "favored_clause_count": favored_counts.get(pid, 0),
                    "favorability_total": round(favored_delta_sum.get(pid, 0.0), 3),
                    "obligation_count": obligation_counts.get(pid, 0),
                    "risk_bearer_count": risk_bearer_counts.get(pid, 0),
                }
            )
    else:
        party_rollup = []

    return {
        "clause_count": len(clauses),
        "root_clause_count": sum(1 for c in clauses if not c.parent_clause_id),
        "with_text": sum(1 for c in clauses if (c.text or "").strip()),
        "unclassified_clause_count": unclassified,
        "canonical_distribution": dict(canonical.most_common()),
        "enforceability_distribution": dict(enforceability.most_common()),
        "party_count": len(parties) if parties else 0,
        "parties": party_summary,
        "attribution_count": len(attributions) if attributions else 0,
        "attributions_with_favored_party": sum(
            1 for a in (attributions or []) if a.favored_party_id
        ),
        "party_rollup": party_rollup,
        "validation": (val_report.model_dump() if val_report else None),
        "first_10_clauses": raw_samples,
    }


if __name__ == "__main__":
    sys.exit(main())
