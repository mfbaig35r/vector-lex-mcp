# Contract Theory v1.2 plan

v1.1 closed the obvious overreach (adverse_selection on modifications) and
introduced confidence on the balance read. Three things remain that would
materially raise quality, two are correctness fixes, one is latency.

## Issue 1: parent-contract linkage (correctness)

### Symptom

Modification documents (amendments, addenda, side letters, renewals) get
analyzed in isolation. The Annie's Amendment lives in vectorlex but its
parent (the original Contract Manufacturing and Packaging Agreement between
the same parties) does not. With no parent context, the theory layer
correctly catches what the amendment ADDS but cannot tell whether the
amendment's silences are "the parent already addresses this" vs "neither
contract addresses this."

This is what drives the remaining principal_agent / incentive_alignment
"reaching" findings in v1.1. The LLM cannot rule out "the parent contract
has performance benchmarks already" so it raises a finding any time the
modification could plausibly have added them but didn't.

### Root cause

`public.documents` has no parent linkage column. `analyze_contract` in
`contract_theory.pipeline.orchestrator` has no concept of a related parent
document to look up.

### Fix

Three layers.

**Stage A: persist the parent linkage.**

```sql
-- migrations/006_document_parent.sql (005 went to executive findings)
ALTER TABLE public.documents
    ADD COLUMN IF NOT EXISTS parent_document_id UUID
        REFERENCES public.documents(id) ON DELETE SET NULL;

CREATE INDEX IF NOT EXISTS idx_documents_parent_id
    ON public.documents(parent_document_id);
```

Foreign key with `ON DELETE SET NULL` so deleting a parent leaves orphans
analyzable, just without parent context.

**Stage B: discover and set the linkage.**

Two paths:

1. *LLM-suggested at ingestion time.* The recital of an amendment names the
   underlying contract (e.g., "Amendment to Contract Manufacturing and
   Packaging Agreement"). The core `classify_document` call can be asked to
   emit a `parent_contract_hint` (filename pattern or party-pair fingerprint).
   Matching the hint against `documents` for the same `user_id` finds the
   parent. Soft: produces a candidate, not a guarantee.

2. *Explicit linking.* New MCP tool / FastAPI route:
   ```
   link_parent_contract(child_document_id, parent_document_id)
   ```
   Sets `parent_document_id` directly. Use this when the LLM hint misses
   or when the parent is identified after the fact.

For v1.2, ship both. Linking should be a one-line update; LLM hint is
best-effort and surfaces a candidate the user can confirm.

**Stage C: build and pass parent context to the theory call.**

When `analyze_contract` runs on a modification document with a non-null
`parent_document_id`, fetch a compact summary of the parent and include it
in the theory payload:

```python
parent_context = {
    "parent_document_type": parent_doc["document_type"],
    "parent_balance_score": parent_profile["overall_balance_score"],
    "parent_canonical_types_present": sorted({
        c["clause_type_canonical"] for c in parent_clauses
        if c["clause_type_canonical"]
    }),
    "parent_key_provisions": [
        {
            "heading": c["heading"][:80],
            "canonical_type": c["clause_type_canonical"],
            "favored_party_role": _role_of(c["favored_party_id"]),
        }
        for c in parent_high_signal_clauses  # top by abs(favorability_delta)
    ][:30],
}
```

This is compact: ~30 rows of clause metadata, no full text. Adds maybe
2-5K tokens to the modification's theory call. Cost: a few cents per run.

The theory prompt gets a new rule for `modification` intent:

```
If parent_context is present, you may assume the parent contract already
addresses every clause_type in parent_canonical_types_present. Do not
critique the absence of audit rights, performance benchmarks, indemnity,
insurance, or any other structural feature whose canonical type appears
in parent_canonical_types_present, unless THIS document specifically
removes or weakens it.

Findings should focus on what THIS document changes, with the parent's
existing structure assumed as the baseline.
```

**Stage D: when parent isn't yet analyzed.**

If `parent_document_id` is set but the parent has no `ContractProfile`,
the orchestrator has two options:

1. Run `analyze_contract` recursively on the parent first (expensive,
   could cascade).
2. Pass a degraded `parent_context` built from the parent's `documents`
   row + clauses without profile (no balance_score, just clause-type
   distribution).

Default to option 2 for safety. Add a setting
`contract_theory_settings.auto_analyze_parent: bool = False` for callers
who want recursion.

### Validation plan

The Annie's Amendment (`84d14a4e...`) is the canonical test case. Once
the Manufacturing Agreement is also ingested and analyzed:

1. Run `link_parent_contract` to associate them.
2. Re-run `analyze_contract` on the Amendment.
3. Expected: the remaining "reaching" findings (extended_term_without_
   performance_benchmarks, lack_of_risk_mitigation_for_long_term_commitment)
   should drop, since the parent contract's audit_rights and quality
   provisions are surfaced in `parent_canonical_types_present`.

Unit tests in `tests/contract_theory/test_parent_context.py`:

```python
def test_modification_with_parent_does_not_critique_present_types():
    # Build a parent profile with audit_rights, quality, insurance present.
    # Build a modification that only changes pricing.
    # Verify the theory prompt's payload includes parent_canonical_types_present
    # and excludes findings about audit_rights / insurance.
```

### Migration impact

One additive migration (`006_document_parent.sql`). Backward compatible.
Existing documents have `parent_document_id = NULL` and the modification
flow continues to work without parent context (just less precise).

---

## Issue 2: per-clause-type attribution validator (correctness)

**Status: implemented** (branch `feat/asymmetry-validator`). Validated
2026-10-05 on the local Annie's Manufacturing run: never-neutral clauses
recognized went from 10/12 to 12/12. Differences from the plan below:

- The re-check may confirm a clause is genuinely mutual (`mutual: true`),
  recorded on the in-memory `ClauseAttribution.confirmed_mutual`, and the
  gate counts confirmed-mutual clauses as recognized. Without this the
  gate warns forever on correct answers: clause [36] here is a mutual
  assignment clause ("Neither Party may assign...", identical exceptions).
- The re-check prompt is two-step: list each party's rights, cure periods,
  carve-outs, and obligations with quotes, then decide from the
  comparison. The plan's one-line "carefully identify which party is
  favored" prompt was tested first and returned clause [35] (termination)
  as strongly favoring the WRONG party (0.75, consistently across runs).
  The two-step prompt returns the customer, whose only extra right is an
  immediate no-cure termination for contamination.
- `asymmetry_recognition_coverage` is reported in the run summary and the
  per-clause warnings are persisted; no migration (the plan's intent).
- Follow-up shipped (branch `fix/false-asymmetry`): false ASYMMETRY. Clause
  [33] (indemnification) is reciprocal (each party indemnifies the other for
  its own negligence) but the first pass read it as favoring the customer
  at 0.75, in June and again on 2026-10-05; a critical risk_transfer
  finding and the executive read built on it. The plan's own symptom below
  quotes only the first sentence of this clause. See "False asymmetry".

### Symptom

Clause [33] "10. Indemnification" on the Manufacturing run came back from
attribution with `favored_party_id = None` and `favorability_delta = 0.0`.
The text begins "Manufacturer shall indemnify, defend, and hold harmless
Customer" — a one-way indemnity that should strongly favor customer.

The same pattern affects other clause types that are structurally never
neutral: indemnification, insurance, exclusivity, non-compete,
limitation_of_liability, ip_ownership, termination_for_cause, audit_rights.
When the LLM marks one of these `favored=None`, that is almost always a
miss, not a real neutrality.

### Root cause

`attribute_clauses` in `contract_theory.pipeline.attribution` runs a single
batched LLM call per ~10 clauses. The general prompt instructs the model to
default to neutral when uncertain. For structurally-asymmetric clause types,
"default to neutral when uncertain" produces false negatives.

### Fix

Two-stage validator.

**Stage A: add `NEVER_NEUTRAL_CLAUSE_TYPES` to config.**

```python
# contract_theory/config.py
NEVER_NEUTRAL_CLAUSE_TYPES: frozenset[str] = frozenset({
    "indemnification",
    "insurance",
    "exclusivity",
    "non_compete",
    "limitation_of_liability",
    "termination_for_cause",
    "termination_for_convenience",
    "ip_ownership",
    "audit_rights",
    "ai_training_rights",
    "most_favored_nation",
    "assignment",
})
```

Rationale: each of these clause types, when present, allocates risk or
authority directionally. A genuinely mutual indemnity is rare and even then
the magnitudes differ.

**Stage B: hint in the original attribution prompt.**

Append to `ATTRIBUTION_PROMPT`:

```
Clauses with the following canonical types are structurally asymmetric and
almost never neutral:
  indemnification, insurance, exclusivity, non_compete,
  limitation_of_liability, termination_for_cause,
  termination_for_convenience, ip_ownership, audit_rights,
  ai_training_rights, most_favored_nation, assignment.

For any clause with one of these canonical types: do NOT default to
favored_party_id = null. Identify which party is favored even when the
asymmetry is partially mutual; the favorability_delta can be modest (0.25)
but it should be non-zero.
```

**Stage C: post-attribution scan + re-prompt for stragglers.**

After `attribute_clauses` returns, scan results:

```python
def _identify_stragglers(clauses, attributions):
    attr_by_clause = {a.clause_id: a for a in attributions}
    stragglers = []
    for c in clauses:
        if c.clause_type_canonical not in NEVER_NEUTRAL_CLAUSE_TYPES:
            continue
        if not (c.text or "").strip():
            continue
        a = attr_by_clause.get(c.id)
        if a and a.favored_party_id is None:
            stragglers.append(c)
    return stragglers
```

For each straggler, run a focused single-clause attribution call with a
sharper prompt:

```
This clause has canonical_type = <type>. This is a structurally asymmetric
clause type that allocates risk or authority directionally. Carefully
identify which party is favored. Avoid returning favored_party_id = null
unless the clause is genuinely and equally mutual, which is rare.
```

Replace the original neutral attribution with the re-prompted result.

**Stage D: validation gate update.**

`build_contract_validation_report` in `contract_theory.validation.checks`
already has `validate_attribution_coverage`. Add a parallel gate that
counts NEVER_NEUTRAL clauses with `favored_party_id = None` after
re-prompting:

```python
def validate_asymmetry_recognition(
    clauses: list[Clause],
    attributions: list[ClauseAttribution],
) -> tuple[float, list[str]]:
    """Fraction of NEVER_NEUTRAL clauses with a favored party assigned.
    Returns (coverage, warnings). Stragglers after re-prompting will be
    flagged as warnings but not block the run.
    """
```

Threshold: >= 0.90 means at most 1 in 10 asymmetric clauses came back
neutral. Below that triggers a warning, not a failure.

### Validation plan

Re-run the persisted Manufacturing analysis (after `analyze_contract` is
re-invoked under v1.2). Expected: clause [33] Indemnification now has
`favored_party_id` pointing at Annie's, `favorability_delta >= 0.5`,
`risk_bearer_party_id` pointing at Little Lady.

Unit test in `tests/contract_theory/test_attribution_validator.py`:

```python
def test_never_neutral_set_covers_canonical_types():
    # Every entry in NEVER_NEUTRAL_CLAUSE_TYPES must be in CANONICAL_CLAUSE_TYPES.

def test_identify_stragglers_finds_neutral_indemnity():
    # Build a clause(canonical='indemnification', text=...) and a neutral
    # attribution. _identify_stragglers should return it.

def test_identify_stragglers_ignores_neutral_pricing():
    # Pricing CAN be neutral, so a neutral attribution on pricing should
    # NOT show up as a straggler.
```

### Migration impact

None. All changes are at the pipeline/validation layer. Attribution rows
are written exactly as they are today; we just write them MORE accurately
after the re-prompt.

---

## False asymmetry (follow-up to Issue 2)

**Status: implemented** (branch `fix/false-asymmetry`).

- The second opinion now runs on EVERY never-neutral clause, not only
  neutral ones, without seeing the first pass (4 parallel calls).
- Reconciled conservatively (`attribution._reconcile`):
  - a `mutual` verdict overrides a one-sided first pass (the [33] fix:
    mutual in 5/5 runs; no false `mutual` on the other 10 clauses);
  - a neutral first pass takes the second opinion (Issue 2 behavior);
  - a party-vs-party disagreement keeps the first pass and sets
    `direction_disputed`, which validation names in a warning. The second
    opinion flipped between parties across calls on mixed clauses ([35]
    termination, [59] liability), so it is not trusted to overrule. This
    leaves [13] exclusivity (first pass: customer; correct: manufacturer,
    the exclusive supplier) flagged for review rather than corrected.
- The theory payload marks confirmed-mutual clauses `"reciprocal": true`,
  and the theory prompt forbids describing them as one-sided. The theory
  call sees only the first 400 chars of each clause (`_CLAUSE_TEXT_LIMIT`),
  and [33]'s reciprocal sentence starts after that.
- The attribution prompt's "Indemnification, insurance, and liability caps
  almost always favor one side" heuristic now tells the model to read every
  sentence first.

Validation (local Annie's run): [33] mutual in every run; the critical
indemnity finding is gone. A high-severity finding still cites [33] as
supporting "Manufacturer bears the risk for product quality ... supported
by insurance and indemnification obligations": literally true (the
manufacturer indemnifies for its own negligence) but silent on the mirror
obligation.

Open questions this surfaced:
- [35] termination is genuinely mixed (the manufacturer's trigger is any
  obligation failure, the customer's a material breach; only the customer
  has an immediate no-cure right). The Issue 2 path (neutral first pass ->
  take the second opinion) turns it into a coin flip between parties:
  3 calls said customer, 4 said manufacturer. Options: apply only `mutual`
  verdicts and flag every direction change, or require agreement across
  two or more calls before a direction change applies.
- The 400-char theory excerpt can cut off decisive language in any long
  clause, not just reciprocal ones.
- The published canonical.agency read says the indemnity has "no
  reciprocal protection". The clause text on the same page says otherwise.

## Issue 3: per-framework theory call (latency)

### Symptom

`extract_theory_findings` issues a single LLM call asking for findings across
all five frameworks. On the Manufacturing run this took ~6.5 minutes. On
smaller documents it ranges 10-40 seconds. The cost is the same regardless
of split; the latency is the cost.

### Root cause

`contract_theory.pipeline.theory._call_llm` makes one synchronous OpenAI
call with the full prompt + full clause payload. The model has to reason
across five frameworks in series within one response.

### Fix

Parallelize. Five concurrent calls, one per framework, each with a
framework-specific prompt variant.

**Stage A: split THEORY_FINDINGS_PROMPT into a base + per-framework body.**

```python
# contract_theory/prompts.py
THEORY_PROMPT_BASE = """\
You are a contract theorist analyzing a commercial contract using the
analytic frameworks of Hart, Holmström, and Williamson.

You will be given a DOCUMENT_INTENT, a list of PARTIES, the CONTRACT
PROFILE, and a list of CLAUSES with attribution data.

<<intent-specific guidance, same as today>>

<<output schema, same as today>>
"""

THEORY_FRAMEWORK_PROMPTS = {
    "incentive_alignment": """Apply only the incentive_alignment lens. ...""",
    "moral_hazard":        """Apply only the moral_hazard lens. ...""",
    "adverse_selection":   """Apply only the adverse_selection lens. ...""",
    "principal_agent":     """Apply only the principal_agent lens. ...""",
    "risk_transfer":       """Apply only the risk_transfer lens. ...""",
}
```

Per-framework prompts can be sharper because the model only needs to
reason in one framework at a time.

**Stage B: parallel calls.**

```python
# contract_theory/pipeline/theory.py
import concurrent.futures

def extract_theory_findings(...):
    payload = _build_payload(...)

    if document_intent == "modification":
        active_frameworks = [f for f in THEORY_FRAMEWORK_PROMPTS
                             if f != "adverse_selection"]
    else:
        active_frameworks = list(THEORY_FRAMEWORK_PROMPTS.keys())

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(_call_framework, fw, payload): fw
            for fw in active_frameworks
        }
        raw_findings = []
        for fut in concurrent.futures.as_completed(futures):
            try:
                raw_findings.extend(fut.result())
            except Exception as exc:
                logger.warning("framework %s failed: %s", futures[fut], exc)

    # validation and dedup same as today
```

ThreadPoolExecutor with the sync OpenAI client is the simplest option.
Async would also work but requires adopting `AsyncOpenAI` more broadly.

**Stage C: per-framework retry isolation.**

Today, if the single LLM call fails, the whole findings list comes back
empty. With per-framework split, one framework failing leaves the others
intact. Log the failure, return the rest. The validation report's
`scoring_evidence_coverage` already tolerates fewer findings.

**Stage D: respect rate limits.**

Five concurrent calls per `analyze_contract` invocation. On Anthropic/
OpenAI tier 1, this is usually safe. Add a `max_concurrent_framework_calls`
setting (default 5) so this can be throttled per-tenant if needed:

```python
class ContractTheorySettings(BaseSettings):
    ...
    max_concurrent_framework_calls: int = 5
```

### Validation plan

Re-run the Manufacturing analysis. Expected wall time on the findings
stage: roughly 1/3 to 1/5 of the current ~6 minutes, depending on tail
latency. Total findings count should be similar (~5-10 across all
frameworks; the per-framework split tends to produce slightly more
findings because each framework's prompt gets the model's full attention).

Cost should be approximately equal: same total input + output tokens,
just split across more calls.

Unit tests:

```python
def test_parallel_framework_split_returns_findings_from_each():
    # Mock _call_framework to return one finding per framework.
    # Verify the aggregate result has one finding per active framework.

def test_modification_skips_adverse_selection_framework():
    # document_intent="modification" -> adverse_selection prompt not invoked.

def test_framework_failure_isolated():
    # Mock one framework call to raise. Verify other frameworks return
    # their findings and the failure is logged.
```

### Migration impact

None. Pure refactor of the theory pipeline.

---

## Issue 4: engine-generated executive findings

**Status: implemented** (branch `feat/executive-findings`). Validated
2026-10-05 on a local scratch Postgres (the Supabase project was
unreachable) against Annie's Manufacturing; the canonical.agency viewer
still uses `EXECUTIVE_READS`. Differences from the plan below:

- Bullets are `{text, source_clause_ids, finding_ids}` objects, not bare
  strings, so each one carries its citations.
- A number gate sits beside the citation gate. Key facts (balance,
  favorability, risk share, obligation and right counts and their totals)
  are computed from the profile in code, not by the LLM. Headline numbers
  must come from the key facts; bullet numbers from the key facts or the
  cited clauses' text. The gate is typed: "N%" must match a percentage, a
  bare N a count. A failing bullet is dropped; a failing headline is
  replaced by a deterministic one built from the key facts, recorded as
  `headline_source = 'fallback'`.
- Point of view: a neutral analyst, not either party's advocate. A
  "working" bullet may not cite a critical finding or its source clauses,
  and every push_back bullet names the party it disadvantages.
- Coverage: if push_back omits a critical finding, the finding's own
  summary is added first, marked `source = 'finding_summary'`.
- Ids the LLM pastes into bullet text are stripped before the gates run.
- Known limit: the gates verify numbers, citations, and placement, not
  wording. The validation run produced one bullet naming the wrong party
  as supplier and a headline labelling an obligation total as a clause
  count. Keep a human read before anything is published.
- Migration is `005_executive_findings.sql`; parent linkage (Issue 1)
  moves to `006_document_parent.sql`.
- Re-running `analyze_contract` deletes the prior row in the reset stage,
  because clauses are re-created with new ids and the old bullets would
  cite clauses that no longer exist.

### Symptom

The contract-viewer page at canonical.agency/contracts/[slug] currently
hand-writes the "Executive read" section per-slug because no system output
maps to a buyer-facing summary. That works for one demo, but it means every
new contract added to the viewer requires manual editorial work, and the
page silently mixes machine output with human commentary that looks identical
in voice.

### Root cause

The pipeline produces clauses, attributions, theory findings, and per-party
scores. Nothing in the pipeline produces the kind of 3-paragraph executive
summary a procurement or general-counsel reader needs ("this favors the
customer at X%; what works is Y; what to push back on is Z"). The Executive
read section on the rendered page is editorial, not generated.

### Fix

Add an executive-findings extraction stage that runs after theory findings
and persists alongside the profile. Input: the full attribution graph,
per-party rollup, theory findings, and document_intent. Output: a small
structured object with three fields:

```python
class ExecutiveFindings(BaseModel):
    headline: str           # one paragraph: who favors whom + magnitude evidence
    working: list[str]      # 1-3 bullets on aligned incentives or working protections
    push_back: list[str]    # 1-3 bullets on the most consequential asymmetries
```

Each bullet in `working` and `push_back` must cite source clause ids, the
same gate the theory layer enforces. A single LLM call is enough; cost
should be under $0.30 per contract on gpt-4.1-mini.

Persistence: new table `contract_theory.executive_findings`, one row per
profile. Migration 005 (as shipped).

Adapter: extend `get_contract_profile` MCP/REST surface to include the
executive findings inline so the viewer renders system output instead of
hand-written editorial.

### Validation plan

After v1.2 ships, the canonical.agency viewer page can drop the per-slug
EXECUTIVE_READS map and render `profile.executive_findings.headline` plus
the two bullet lists. Hand-written editorial would only remain in the
"Why this matters" section, which is genuinely framing commentary that
doesn't map to a structural fact.

Manual review: re-run analyze_contract on Annie's Manufacturing. The
generated headline should land somewhere close to "structurally favorable
to Annie's at 70% favorability, manufacturer carries 82% of risk." Working
bullets should surface the volume rebate and cost transparency. Push-back
bullets should surface the indemnity asymmetry and the exclusivity-
without-benchmarks.

### Migration impact

One additive migration. Backward compatible. Profiles without
executive_findings render as before.

---

## Out of scope for v1.2

Deferred to v1.3 or later:

- **Cross-reference resolution**: clauses citing other clauses by section
  number ("subject to Section 12.3") are currently stored with empty
  `cross_references`. Resolving these would need a post-segmentation pass
  that scans clause text for section references and matches against
  clause_path. Useful for navigation and dependency graphs but not
  blocking analysis correctness.
- **LLM-driven contract comparison**: `compare_contracts(doc_a, doc_b)`
  has DB primitives (`contract_theory.comparisons` table) but no
  comparison pipeline. The natural design: align clauses by canonical_type,
  diff the attributions, summarize the favorability shifts. v1.3 work.
- **External-corpus benchmarking**: percentile scoring against Stanford MCC
  or SEC EDGAR Exhibit 10 corpus. The plumbing exists
  (`PartyAnalysis.benchmark_percentile`, `ContractProfile.benchmark_corpus`)
  but nothing populates them. Requires corpus ingestion and percentile
  computation infrastructure. Big lift, deferred.

## Suggested commit ordering

1. Migration `006_document_parent.sql` (parent linkage)
2. `link_parent_contract` MCP tool + FastAPI route
3. Parent-context payload builder in orchestrator (test-first)
4. Theory prompt update for parent_context
5. DONE: `NEVER_NEUTRAL_CLAUSE_TYPES` + attribution prompt hint
6. DONE: straggler scan + re-prompt in attribution.py (test-first)
7. DONE: `validate_asymmetry_recognition` gate
8. Theory prompt split into base + per-framework
9. Parallel framework execution in theory.py (test-first)
10. DONE: migration `005_executive_findings.sql` (one new table)
11. DONE: `ExecutiveFindings` model + `extract_executive_findings` pipeline stage
12. DONE: wire executive findings into orchestrator + `get_contract_profile`
13. Re-run on Annie's Amendment + Manufacturing as smoke tests; drop the
    per-slug `EXECUTIVE_READS` map from canonical-agency viewer

Issues 1, 2, 3, and 4 are independent. Any of the four can ship first
without blocking the others.
