#!/usr/bin/env python
"""Export a contract-theory analysis to a single denormalized JSON file.

Reads profile + parties + clauses + attributions + findings + executive
findings + validation for a given document_id and writes a flat JSON
document suitable for rendering on a static page without DB access.

Usage:
  uv run python scripts/export_contract_analysis.py \\
      --document-id 84d14a4e-... \\
      --out path/to/file.json \\
      [--slug annies-manufacturing]   # echoed into the file for the route
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from vectorlex.contract_theory.db.attributions import get_attributions_for_document
from vectorlex.contract_theory.db.clauses import get_clauses_for_document
from vectorlex.contract_theory.db.executive import get_executive_findings
from vectorlex.contract_theory.db.findings import get_findings_for_document
from vectorlex.contract_theory.db.parties import get_parties_for_document
from vectorlex.contract_theory.db.profiles import (
    get_latest_profile_validation,
    get_profile,
)
from vectorlex.core.db.documents import get_document


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True, help="Document UUID to export")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--slug", help="Slug to embed in the JSON (for the page route)")
    parser.add_argument("--title", help="Display title override")
    parser.add_argument("--blurb", help="Short description to embed")
    parser.add_argument(
        "--anonymize-dates",
        action="store_true",
        help=(
            "Replace recognizable dates (month names, numeric, ISO) with [***] "
            "in the raw text, clause bodies, attribution rationales, and finding "
            "summaries/rationales. Matches the existing [***] redaction style "
            "of SEC-filed contracts."
        ),
    )
    args = parser.parse_args()

    doc = get_document(args.document_id)
    if not doc:
        print(f"document not found: {args.document_id}", file=sys.stderr)
        return 2

    profile = get_profile(args.document_id)
    if not profile:
        print(
            f"no contract profile for document {args.document_id}; has analyze_contract been run?",
            file=sys.stderr,
        )
        return 2

    validation = get_latest_profile_validation(profile["id"])
    parties = get_parties_for_document(args.document_id)
    clauses = get_clauses_for_document(args.document_id)
    attributions = get_attributions_for_document(args.document_id)
    findings = get_findings_for_document(args.document_id)
    executive = get_executive_findings(args.document_id)

    # Denormalize so the renderer never has to do joins.
    party_by_id = {p["id"]: p for p in parties}
    for a in attributions:
        for key in (
            "beneficiary_party_id",
            "obligated_party_id",
            "risk_bearer_party_id",
            "favored_party_id",
        ):
            pid = a.get(key)
            if pid and pid in party_by_id:
                a[f"{key}_party"] = {
                    "canonical_name": party_by_id[pid]["canonical_name"],
                    "role": party_by_id[pid]["role"],
                }

    attr_by_clause: dict[str, dict] = {}
    for a in attributions:
        cid = a["clause_id"]
        if cid not in attr_by_clause:
            attr_by_clause[cid] = a

    for c in clauses:
        a = attr_by_clause.get(c["id"])
        if a:
            c["attribution"] = a

    clause_by_id = {c["id"]: c for c in clauses}
    for f in findings:
        f["source_clauses"] = [
            {
                "id": cid,
                "heading": clause_by_id[cid].get("heading") or "",
                "clause_path": clause_by_id[cid].get("clause_path"),
                "clause_type_canonical": clause_by_id[cid].get("clause_type_canonical"),
            }
            for cid in f.get("source_clause_ids") or []
            if cid in clause_by_id
        ]
        affected = f.get("affected_party_id")
        if affected and affected in party_by_id:
            f["affected_party"] = {
                "canonical_name": party_by_id[affected]["canonical_name"],
                "role": party_by_id[affected]["role"],
            }

    output = {
        "slug": args.slug,
        "title": args.title or doc.get("source_filename"),
        "blurb": args.blurb,
        "document": {
            "id": doc["id"],
            "document_type": doc.get("document_type"),
            "source_filename": doc.get("source_filename"),
            "page_count": doc.get("page_count"),
        },
        "profile": profile,
        "validation": validation,
        "parties": parties,
        "clauses": clauses,
        "findings": findings,
        "executive_findings": executive,
    }

    if args.anonymize_dates:
        _anonymize_payload_dates(output)

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(
        f"wrote {out_path}: {len(clauses)} clauses, {len(parties)} parties, "
        f"{len(attributions)} attributions, {len(findings)} findings"
        + (" (dates anonymized)" if args.anonymize_dates else "")
    )

    # Also emit the raw extracted contract text alongside the JSON, for the
    # "download raw text" link on the rendered page.
    full_text = doc.get("full_text") or ""
    if full_text and args.slug:
        if args.anonymize_dates:
            full_text = _anonymize_dates(full_text) or ""
        text_path = out_path.parent / f"{args.slug}.txt"
        text_path.write_text(_clean_text(full_text))
        print(f"wrote {text_path}: {len(full_text)} chars")

    return 0


_MONTHS = (
    "(?:January|February|March|April|May|June|July|August|September|October|"
    "November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)

_DATE_PATTERNS = [
    # "September 28, 2012" or "September 28 2012" or "Sept. 28, 2012"
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}},?\s+\d{{4}}\b", re.IGNORECASE),
    # "28 September 2012"
    re.compile(rf"\b\d{{1,2}}\s+{_MONTHS}\.?\s+\d{{4}}\b", re.IGNORECASE),
    # "September 2012"
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{4}}\b", re.IGNORECASE),
    # Numeric "9/28/2012" or "09/28/12" or "9-28-2012"
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    # ISO "2012-09-28"
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
]


def _anonymize_dates(text: str | None) -> str | None:
    """Replace recognizable dates with [***]. Keeps the existing redaction
    style of SEC-filed contracts. Conservative: only matches dates that have
    a year component, never bare months or bare years.
    """
    if not text:
        return text
    out = text
    for pat in _DATE_PATTERNS:
        out = pat.sub("[***]", out)
    return out


def _anonymize_payload_dates(payload: dict) -> None:
    """Walk the export payload and anonymize dates in every place a human will
    read text on the rendered page: clause text and headings, attribution
    rationales, finding summaries and rationales, executive findings, and the
    document blurb.
    """
    if payload.get("blurb"):
        payload["blurb"] = _anonymize_dates(payload["blurb"])

    for c in payload.get("clauses") or []:
        c["text"] = _anonymize_dates(c.get("text"))
        c["heading"] = _anonymize_dates(c.get("heading"))
        a = c.get("attribution")
        if a:
            a["rationale"] = _anonymize_dates(a.get("rationale"))

    for f in payload.get("findings") or []:
        f["summary"] = _anonymize_dates(f.get("summary"))
        f["rationale"] = _anonymize_dates(f.get("rationale"))
        for sc in f.get("source_clauses") or []:
            sc["heading"] = _anonymize_dates(sc.get("heading"))

    ef = payload.get("executive_findings")
    if ef:
        ef["headline"] = _anonymize_dates(ef.get("headline"))
        for b in (ef.get("working") or []) + (ef.get("push_back") or []):
            b["text"] = _anonymize_dates(b.get("text"))


def _clean_text(text: str) -> str:
    """Normalize the extracted contract text: strip trailing whitespace per line
    and collapse runs of 3+ blank lines to 2. Preserves the source's structural
    line breaks while removing the worst extraction noise.
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    out: list[str] = []
    blank_run = 0
    for ln in lines:
        if not ln.strip():
            blank_run += 1
            if blank_run <= 2:
                out.append("")
        else:
            blank_run = 0
            out.append(ln)
    # strip leading/trailing blank lines
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.exit(main())
