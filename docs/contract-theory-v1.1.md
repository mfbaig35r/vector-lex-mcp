# Contract Theory v1.1 plan

Two limitations surfaced during v1 validation against the Annie's Amendment
PDF. Both are real, both are bounded, and neither blocks v1. This document
specifies the fixes for the v1.1 push.

## Issue 1: Theory findings overreach on amendments

### Symptom

The Annie's Amendment is a 4-clause document that modifies an existing
Manufacturing Agreement. It changes pricing renegotiation, extends the term,
and swaps Schedule A. It does NOT establish the underlying manufacturing
relationship.

`extract_theory_findings` produced 5 findings, one per framework. On rigorous
review, 2 hold up, 1 is borderline, and 2 do not survive scrutiny:

- `principal_agent / lack_of_performance_benchmarks_for_manufacturer_as_agent`
  applies to the underlying procurement contract, not to an amendment that
  modifies term length and pricing process.
- `adverse_selection / missing_verification_of_manufacturer_capabilities`
  describes a pre-signing screening concern. An amendment four years into
  a relationship is not a screening moment.

These findings are not technically wrong about the underlying contract; they
are wrong about scope. The LLM does not reliably distinguish "this document
establishes X" from "this document modifies X."

### Root cause

The `THEORY_FINDINGS_PROMPT` in `contract_theory/prompts.py` treats every
document as if it establishes the full contractual relationship. The payload
to `_call_llm` in `contract_theory/pipeline/theory.py` carries the profile,
parties, clauses, and attributions but no signal about the document's
intent: is this a primary contract, an amendment, a renewal, a side
letter, an NDA?

### Fix

Add document-intent classification and propagate it into the theory call.

**Stage A: derive document_intent from the existing document_type.**

Build a small mapping in `contract_theory/config.py`:

```python
DOCUMENT_INTENT_MAP: dict[str, str] = {
    "msa": "primary_contract",
    "master_services_agreement": "primary_contract",
    "sow": "primary_contract",
    "statement_of_work": "scoped_engagement",
    "supply_agreement": "primary_contract",
    "manufacturing_agreement": "primary_contract",
    "nda": "primary_contract",
    "amendment": "modification",
    "addendum": "modification",
    "renewal": "modification",
    "side_letter": "modification",
    "exhibit_10": "primary_contract",  # default, often the underlying contract
}

def derive_document_intent(document_type: str) -> str:
    return DOCUMENT_INTENT_MAP.get(
        (document_type or "").lower(),
        "primary_contract",
    )
```

**Stage B: pass intent into the theory call.**

Modify `extract_theory_findings` signature:

```python
def extract_theory_findings(
    document_id: str,
    profile: ContractProfile,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    document_intent: str = "primary_contract",
) -> list[TheoryFinding]:
```

Include `document_intent` in the payload sent to the LLM.

**Stage C: amend `THEORY_FINDINGS_PROMPT` with intent-aware constraints.**

Add a block:

```
You will receive a document_intent field, one of:
  primary_contract       This document establishes the relationship.
                         Findings should address the structural design of
                         the contract.
  modification           This document modifies an existing relationship
                         (amendment, addendum, renewal, side letter).
                         Findings MUST address what this specific document
                         changes. Do not raise findings about provisions
                         that already exist in the underlying contract and
                         are not modified here. In particular: adverse
                         selection concerns are out of scope for
                         modifications; pre-signing screening happened
                         when the original contract was signed.
  scoped_engagement      This document scopes a deliverable under an
                         existing master agreement (SOW under an MSA).
                         Findings should focus on this scope only, not on
                         the master agreement's structural terms.
```

**Stage D: wire the orchestrator.**

In `contract_theory/pipeline/orchestrator.py`:

```python
from ..config import derive_document_intent  # new

document_intent = derive_document_intent(document_type)
...
findings = extract_theory_findings(
    document_id=document_id,
    profile=profile,
    clauses=clauses,
    parties=parties,
    attributions=attributions,
    document_intent=document_intent,
)
```

**Stage E: surface intent on the profile.**

Add `document_intent` to `ContractProfile` so it survives to MCP/FastAPI
consumers and lands in the database (new migration column on
`contract_theory.profiles`).

### Validation plan

Re-run analyze_contract on the Annie's Amendment after the change. Expected:
the principal_agent and adverse_selection findings disappear or are
explicitly re-scoped to what the amendment changes. The moral hazard finding
on cost transparency should remain (the amendment establishes the
renegotiation mechanism that lacks transparency).

Add a unit test in `tests/contract_theory/test_intent_mapping.py` that
verifies the mapping covers the 17 entries of `CONTRACT_DOCUMENT_TYPES`.

### Migration impact

One additive migration:

```sql
ALTER TABLE contract_theory.profiles
    ADD COLUMN document_intent VARCHAR(40) NOT NULL DEFAULT 'primary_contract';
```

Backward compatible. Existing rows default to `primary_contract`.

---

## Issue 2: Balance score noise on small samples

### Symptom

The Annie's Amendment produced `balance_score = 0.0`. Read literally this
says "fully one-sided contract." The substance is more nuanced: only 2
substantive clauses got attributed, both happened to favor the customer.
That is not enough signal to support an absolute claim.

The Manufacturing Agreement (49 clauses, 31 with favored party) produced
`balance_score = 0.53`, which is a defensible and stable read. The
difference between the two is sample size, not contractual reality.

### Root cause

`_compute_balance_score` in `contract_theory/pipeline/scoring.py`:

```python
def _compute_balance_score(party_analyses):
    n = len(party_analyses)
    equal_share = 1.0 / n
    imbalance = sum(abs(pa.favorability - equal_share) for pa in party_analyses)
    return max(0.0, min(1.0, 1.0 - imbalance))
```

This treats favorability as if it were observed with infinite precision.
With 2 attributed clauses both at delta=0.5 favoring one party, the math
gives favorability=1.0 for that party and a balance of 0.0. With 31
attributed clauses, the same formula gives a stable, defensible read.

### Fix

Add Bayesian smoothing of favorability with a balanced prior, and surface
the sample-size context as a separate field.

**Stage A: smoothing parameter on `ContractTheorySettings`.**

```python
class ContractTheorySettings(BaseSettings):
    ...
    balance_smoothing_strength: float = 1.0
```

Interpretation: `c=1.0` adds one pseudo-clause of full favorability for
each party as a prior. Adjustable per-tenant later.

**Stage B: smoothed favorability in scoring.**

In `_compute_party_analysis`, replace:

```python
total_delta = sum(a.favorability_delta for a in attributions if a.favored_party_id)
party_delta = sum(a.favorability_delta for a in attributions if a.favored_party_id == pid)
favorability = (party_delta / total_delta) if total_delta else 1.0 / N
```

with:

```python
c = contract_theory_settings.balance_smoothing_strength
n_parties = len(parties)
total_delta = sum(a.favorability_delta for a in attributions if a.favored_party_id)
party_delta = sum(a.favorability_delta for a in attributions if a.favored_party_id == pid)
favorability = (party_delta + c) / (total_delta + n_parties * c)
```

Behavior on the two test cases:

| document       | n_attr_with_favored | raw fav (A) | smoothed fav (A) | raw balance | smoothed balance |
|----------------|---------------------|-------------|------------------|-------------|------------------|
| Amendment      | 2                   | 1.000       | 0.667            | 0.000       | 0.667            |
| Manufacturing  | 31                  | 0.735       | 0.711            | 0.530       | 0.579            |

Small-sample contracts pull strongly toward balanced. Large-sample contracts
barely move. This is the right property.

**Stage C: confidence field on `PartyAnalysis` and `ContractProfile`.**

```python
class PartyAnalysis(BaseModel):
    ...
    favorability_confidence: float = 0.0  # [0, 1]

class ContractProfile(BaseModel):
    ...
    balance_confidence: float = 0.0  # [0, 1]
```

Confidence formula (concretely):

```python
def _confidence(total_attribution_delta: float, scale: float = 5.0) -> float:
    """Approaches 1.0 as total assigned delta grows past `scale`."""
    if total_attribution_delta <= 0:
        return 0.0
    return round(1.0 - math.exp(-total_attribution_delta / scale), 3)
```

For the Amendment, total_delta = 1.0, confidence ~= 0.181 (low confidence,
flag the consumer).
For Manufacturing, total_delta = 17.0, confidence ~= 0.967 (high confidence).

`balance_confidence` is the min across all parties' favorability_confidence,
since the balance read is only as confident as the least-observed party.

**Stage D: migration to persist confidence.**

```sql
ALTER TABLE contract_theory.profiles
    ADD COLUMN balance_confidence FLOAT NOT NULL DEFAULT 0.0;
```

The per-party `favorability_confidence` lives inside the existing
`party_analysis` JSONB column and does not need a schema change.

**Stage E: surface in adapters.**

Both `mcp.tools.get_contract_profile` and the FastAPI
`/contracts/{document_id}/profile` already return the whole profile dict.
The new fields propagate automatically once the migration and model changes
land. Document the semantics in the tool docstring.

### Validation plan

Unit tests in `tests/contract_theory/test_scoring.py`:

```python
def test_balance_pulls_to_neutral_on_small_sample():
    # 2 attributions both favoring party A, delta=0.5 each
    ...
    assert 0.6 <= profile.overall_balance_score <= 0.7
    assert profile.balance_confidence < 0.3

def test_balance_stable_on_large_sample():
    # 31 attributions, 23 favoring A (12.5 total delta), 8 favoring B (4.5)
    ...
    assert 0.55 <= profile.overall_balance_score <= 0.60
    assert profile.balance_confidence > 0.95
```

Integration check: re-run analyze_contract on the Annie's Amendment after
the change. Expected balance_score around 0.667, balance_confidence around
0.18. Document the interpretation in the MCP tool docstring: a low
confidence on a small contract is the system telling the caller "do not
read too much into this number; the document is too short for a stable
balance read."

### Migration impact

One additive migration. Backward compatible. Existing profile rows default
to confidence=0.0 (which is honest: we did not measure it for prior runs).
Triggering a re-run of `analyze_contract` on those documents will populate
real values without any code changes elsewhere.

---

## Out of scope for v1.1

Two related improvements that surfaced during the same session, deferred
to keep v1.1 focused:

- **Parent-contract context for amendment analysis.** If the parent
  contract is also ingested, feeding a summary of it into the amendment's
  theory call would close most remaining overreach. Requires document
  linking (amendment -> parent contract_id), which we do not have yet.
- **Per-framework theory calls.** Splitting `extract_theory_findings` into
  five parallel calls would roughly halve wall time. Latency optimization,
  not a correctness fix.

## Suggested commit ordering

1. Migration for `document_intent` and `balance_confidence` columns
2. Model + config updates (additive)
3. Scoring smoothing + confidence (test-first)
4. Intent derivation + prompt update
5. Orchestrator wiring
6. Re-run on Annie's Amendment and Manufacturing as smoke tests; commit
   updated harness JSON snapshots if useful
