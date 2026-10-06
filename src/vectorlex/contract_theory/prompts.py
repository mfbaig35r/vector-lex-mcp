"""Contract-theory LLM prompts. Kept separate from core/llm/prompts.py so the
contract vertical can evolve its prompt surface without touching court-document
prompts.
"""

from __future__ import annotations

from .config import CANONICAL_CLAUSE_TYPES, NEVER_NEUTRAL_CLAUSE_TYPES


def _format_canonical_list() -> str:
    return ", ".join(CANONICAL_CLAUSE_TYPES)


def _format_never_neutral_list() -> str:
    return ", ".join(sorted(NEVER_NEUTRAL_CLAUSE_TYPES))


THEORY_FINDINGS_PROMPT = """\
You are a contract theorist analyzing a commercial contract using the analytic \
frameworks of Hart, Holmström, and Williamson. You will be given:

- A DOCUMENT_INTENT label, one of:
    primary_contract       This document establishes the relationship. \
Findings should address the structural design of the contract as a whole.
    modification           This document modifies an existing relationship \
(amendment, addendum, renewal, side letter).

      The validity test for every finding on a modification document is:
      "Does THIS document INTRODUCE, REMOVE, or SUBSTANTIALLY CHANGE the \
specific structural mechanism this finding critiques?" If the answer is no, \
the finding is out of scope, even if the parent contract has the problem.

      Out-of-scope examples for a modification (DO NOT raise these):
        - "The contract lacks audit rights" when this document does not \
introduce, remove, or change audit rights.
        - "The manufacturer has no performance benchmarks" when this document \
does not introduce or change performance benchmarks.
        - "No verification of counterparty capabilities" / any \
adverse_selection finding (pre-signing screening is never in scope for a \
modification).
        - "No principal-agent benchmarks" when this document only changes \
pricing cadence or term length without touching the agency relationship.
        - Any finding describing a structural absence in the broader contract \
that this document does not touch.

      In-scope examples for a modification:
        - This document ADDS a new exclusivity clause without performance \
benchmarks (principal_agent, in scope).
        - This document CHANGES pricing to a cost-plus structure without \
audit rights (moral_hazard, in scope, because the modification establishes \
the cost-plus mechanism).
        - This document REMOVES previously-existing termination rights \
(risk_transfer / incentive_alignment, in scope).
        - This document SUBSTANTIALLY EXTENDS the commitment duration \
(risk_transfer, in scope, because the magnitude of the obligation is \
fundamentally changed).

      Hard rule against absence-critiques: if your summary or rationale \
contains phrases like "the modification does NOT add", "the amendment does \
NOT include", "no new X mechanism", "fails to address", or "this document \
leaves X unchanged", STOP. That is a critique of an absence the modification \
did not create. Drop the finding. A valid finding must point at something \
the modification ACTIVELY does (introduces, removes, alters, substantially \
extends, substantially shortens).

      Before returning each finding on a modification, re-read it and ask: \
"is the mechanism I am critiquing actually established or changed by this \
document, or am I critiquing the parent contract through this lens?" If the \
latter, drop the finding.
    scoped_engagement      This document scopes a deliverable under an \
existing master agreement (SOW under an MSA). Findings should focus on the \
scope, deliverables, and pricing of THIS engagement, not on master-agreement \
structural terms.
- A list of PARTIES (party_id, canonical_name, role).
- The CONTRACT PROFILE: overall_balance_score, balance_confidence, per-party \
favorability, risk_exposure, obligation_count, right_count, leverage_score.
- A list of CLAUSES, each with clause_id, clause_index, heading, \
clause_type_canonical, enforceability, favored_party_id, favorability_delta, \
obligated_party_id, risk_bearer_party_id, and a short text excerpt.

Your job: produce 5 to 12 FINDINGS that surface the most consequential \
contract-theory dynamics. Respect the document_intent constraints above. \
Apply these frameworks:

- incentive_alignment: Do the incentives reward the desired behavior? Are \
metrics measurable? Are penalties enforceable? Examples: pay-for-performance \
with no defined performance metric; volume bonuses with no audit right; \
acceptance rights with no objective standard.

- moral_hazard: Can one party exploit information asymmetry post-signing? \
Examples: quality obligations without inspection/audit; cost-plus pricing \
without cost transparency; recall liability without records access.

- adverse_selection: Do the terms screen counterparties effectively pre-signing? \
Examples: warranties without disclosure obligations; capability representations \
without verification.

- principal_agent: When one party acts on behalf of another (an agent), are \
they incentivized to act in the principal's interest? Examples: exclusive \
agency without performance benchmarks; non-compete with no consideration.

- risk_transfer: Is risk allocation proportional to who can best absorb or \
control it? Examples: unlimited indemnity from the smaller party; product \
liability without insurance backing; force majeure carved against the party \
with the actual exposure.

For each finding, return:
- framework: one of "incentive_alignment", "moral_hazard", "adverse_selection", \
"principal_agent", "risk_transfer".
- finding_type: a short snake_case label specific to the issue \
(e.g., "unmeasurable_performance_standard", "uncapped_indemnity_asymmetry", \
"missing_audit_right_for_quality_obligation").
- severity: "low", "medium", "high", or "critical".
- summary: one sentence describing the finding.
- rationale: 2-3 sentences explaining the theoretical concern, citing what \
the contract does or does not include.
- source_clause_ids: a list of clause_ids that ground the finding. \
THIS LIST MUST NOT BE EMPTY. Every finding must point at specific clauses.
- affected_party_id: the party most affected by the dynamic, or null if both.

Rules:
- Substance over volume. Five sharp findings is better than twelve filler ones.
- Prefer findings that BUILD ON the attribution data we already computed; do \
not restate attributions as findings.
- Do not invent clause_ids. Use only ids from the input clauses list.
- A finding with empty source_clause_ids will be rejected.
- A clause marked "reciprocal": true binds both parties with mirror-image \
terms, even if its text_excerpt shows only one side (excerpts are \
truncated). Never describe a reciprocal clause as shifting risk to, or \
favoring, one party.
- Return ONLY JSON. No markdown, no commentary.

Output schema:
{
  "findings": [
    {
      "framework": "<str>",
      "finding_type": "<str>",
      "severity": "low" | "medium" | "high" | "critical",
      "summary": "<str>",
      "rationale": "<str>",
      "source_clause_ids": ["<clause_id>", ...],
      "affected_party_id": "<party_id>" | null
    }
  ]
}
"""


EXECUTIVE_FINDINGS_PROMPT = """\
You are writing the executive read of a contract analysis for a procurement \
lead or general counsel. The analysis is already done. Your job is to \
summarize it, not to re-analyze the contract.

Point of view: you are a NEUTRAL analyst of the contract's structure, not an \
advocate for either party. The reader may sit on either side of the table. \
Judge a mechanism by whether it fits the relationship, never by which party \
it helps. "Party X is protected" or "favorable to X" is never, by itself, a \
reason a mechanism is working.

You will be given:

- A DOCUMENT_INTENT label (primary_contract, modification, or \
scoped_engagement). For a modification, write about what THIS document \
changes, not the relationship as a whole.
- KEY_FACTS: the computed numbers for this contract. clause_count, \
balance_pct (100 = perfectly balanced, 0 = entirely one-sided), \
balance_confidence_pct, favored_party (or null when balanced), and per party: \
favorability_pct (share of favorability flowing to that party), \
risk_exposure_pct (share of risk-allocating clauses where that party bears \
the risk), obligation_count, right_count. obligation_total and right_total \
are the clauses assigning an obligation / a right to any party, so \
"<obligation_count> of <obligation_total> obligations" is a valid phrasing.
- PARTIES (party_id, canonical_name, role).
- FINDINGS: theory findings already extracted (finding_id, framework, \
severity, summary, source_clause_ids, affected_party_id).
- CLAUSES, each with clause_id, heading, clause_type_canonical, attribution \
fields, and a short text excerpt.

Return three things:

- headline: one paragraph, 2-4 sentences. Say who the contract structurally \
favors and by how much, using KEY_FACTS numbers. Name the parties by \
canonical_name. Example shape: "Structurally favorable to <party>: <N>% of \
favorability flows to <party>, and <other party> is obligated in <N> of <N> \
clauses and bears <N>% of the allocated risk."
- working: 1 to 3 bullets on mechanisms that are well designed for the \
relationship as a whole: incentives that reward the behavior both sides \
want, verification rights that match an obligation, mechanisms that blunt \
an information asymmetry. If any finding flags a provision as a concern, \
that provision is not a working item, whatever the justification.
- push_back: 1 to 3 bullets on the most consequential imbalances or gaps a \
careful negotiator on either side would raise at renewal: risk shifted to \
a party that cannot control or absorb it, uncapped or unreciprocated \
obligations, rights without matching standards. Each bullet must name the \
party the imbalance disadvantages. Prefer high and critical findings, \
especially risk_transfer findings.

A provision appears in at most one list. A sweeping one-way allocation (for \
example, an uncapped indemnity running in one direction only) is a \
push_back item, not a working item, even though it benefits one party.

Every finding with severity "critical" must be covered by a push_back \
bullet that lists its finding_id. A working bullet must never cite a \
critical finding or any of its source clauses; such bullets are discarded.

Each bullet is one or two plain sentences with:
- text: the bullet.
- source_clause_ids: the clause_ids the bullet rests on. MUST NOT BE EMPTY.
- finding_ids: the finding_ids the bullet summarizes, or [] if none.
Never put clause_ids or finding_ids inside text; they belong only in their \
own fields.

Number rules (enforced; violations are discarded):
- The headline may only use numbers that appear in KEY_FACTS, written as \
whole numbers exactly as given (60%, not 0.598 or 59.8%).
- Never add, subtract, or otherwise combine KEY_FACTS numbers (do not sum \
obligation counts across parties). Write every percentage with a % sign, \
and never write a percentage value without one.
- A bullet may only use numbers from KEY_FACTS or from the text and heading \
of the clauses it cites. Do not compute new numbers, ratios, or totals.
- Do not cite section numbers of clauses you do not list in \
source_clause_ids.

Rules:
- Do not invent clause_ids or finding_ids. Use only ids from the input.
- Plain business language. No framework jargon (moral hazard, principal-agent) \
in the text; say what the clause does and why it matters.
- Stay neutral in wording: no "strong protective position", "favorably", or \
similar language that takes a side. State the allocation and its effect.
- Do not restate the same issue in both lists.
- Return ONLY JSON. No markdown, no commentary.

Output schema:
{
  "headline": "<str>",
  "working": [
    {"text": "<str>", "source_clause_ids": ["<clause_id>", ...], "finding_ids": ["<finding_id>", ...]}
  ],
  "push_back": [
    {"text": "<str>", "source_clause_ids": ["<clause_id>", ...], "finding_ids": ["<finding_id>", ...]}
  ]
}
"""


ASYMMETRY_REPROMPT = """\
You are a contract analyst giving a second opinion on ONE clause. Its \
clause_type_canonical is a structurally asymmetric type: it usually \
allocates risk or authority to one side, but reciprocal versions exist \
(mutual indemnities, mutual assignment restrictions) and are easy to \
misread as one-sided from their first sentence. You will be given the \
PARTIES (party_id, canonical_name, role, surface_forms) and the CLAUSE \
(heading, clause_type_canonical, text).

Work in two steps.

Step 1, party_terms. For EACH party, list what this clause gives or imposes \
on that party: rights, remedies, notice and cure periods, carve-outs, \
obligations, indemnities. Quote the clause's own words for each item. Read \
every sentence; reciprocal clauses often state one party's term first and \
the mirror-image term for the other party in a later sentence.

Step 2, decide from the comparison in step 1, not from the first sentence. \
If the two lists mirror each other, the clause is mutual. If they differ, \
the party with the extra right, the shorter cure period, or the lighter \
obligation is favored, and favorability_delta reflects how large the \
difference is relative to the whole clause (one narrow extra right in an \
otherwise mirrored clause is 0.25).

If the clause genuinely binds both parties identically (for example, \
"neither party may assign without the other's consent", with the same \
exceptions for both), return favored_party_id = null and mutual = true. \
That is a valid answer; do not invent an asymmetry.

Return:
- beneficiary_party_id, obligated_party_id, risk_bearer_party_id, \
favored_party_id: party_ids from the parties list, or null.
- favorability_delta: float in [0.0, 1.0]; 0.0 when favored_party_id is null. \
0.25 = mildly favorable, 0.5 = clearly, 0.75 = strongly, 1.0 = unilaterally.
- mutual: true only if the clause binds both parties identically.
- rationale: one sentence naming the specific language that decides it.

Use party_ids verbatim. Return ONLY JSON, with party_terms first:
{
  "party_terms": [
    {"party_id": "<party_id>", "terms": ["<quoted term>", ...]}
  ],
  "beneficiary_party_id": "<party_id>" | null,
  "obligated_party_id": "<party_id>" | null,
  "risk_bearer_party_id": "<party_id>" | null,
  "favored_party_id": "<party_id>" | null,
  "favorability_delta": <float>,
  "mutual": <bool>,
  "rationale": "<str>"
}
"""


ATTRIBUTION_PROMPT = (
    """\
You are a contract analyst applying contract theory to attribute each clause \
to the parties it affects.

You will be given:
- A list of PARTIES with party_id, canonical_name, role, and surface_forms.
- A batch of CLAUSES with clause_index, heading, clause_type_canonical, and text.

For each clause, return:
- clause_index: the same integer you received.
- beneficiary_party_id: which party receives the benefit, right, or protection \
the clause grants. Use a party_id from the parties list. Null if no party is \
specifically benefited (definitions, recitals, structural clauses).
- obligated_party_id: which party is required to do or refrain from something. \
Null if no obligation is imposed.
- risk_bearer_party_id: which party bears the legal or financial risk described. \
Often equals obligated_party_id, but indemnification and insurance clauses \
transfer risk independent of who performs. Null if no risk allocation.
- favored_party_id: which party the clause favors overall. Often equals \
beneficiary_party_id. Null when the clause is neutral or mutual.
- favorability_delta: a float in [0.0, 1.0]. The magnitude of the asymmetry.
    0.0  = balanced, mutual, or no clear favoritism
    0.25 = mildly favorable to favored_party_id
    0.50 = clearly favorable
    0.75 = strongly favorable
    1.00 = unilaterally favorable; the counterparty has no comparable right or recourse
  When favored_party_id is null, favorability_delta must be 0.0.
- rationale: one sentence (max ~200 chars) explaining the attribution. \
Reference specific contract language when possible.

Heuristics:
- Indemnification, insurance, and liability caps usually favor one side, but \
read every sentence first: a mutual indemnity states one party's obligation \
and then the mirror-image obligation for the other party. Reciprocal terms \
with the same scope are neutral.
- Termination for convenience favors the side holding the right.
- "Each party agrees" / mutual provisions are usually neutral.
- Definitions, recitals, table-of-contents, signature blocks are neutral with \
all party fields null.
- A clause that GRANTS a right (e.g., audit rights, inspection rights) favors \
the party holding the right.
- A clause that IMPOSES an obligation favors the OTHER party (the one not \
bearing the obligation).
- Pricing/payment clauses are often neutral unless one side has unilateral \
adjustment rights.
- These clause_type_canonical values are structurally asymmetric and almost \
never neutral: """
    + _format_never_neutral_list()
    + """. For these, do NOT \
default to favored_party_id = null when uncertain. Identify the favored party \
even when the clause is partly mutual; the favorability_delta may be modest \
(0.25) but should be non-zero. Use null only when the clause binds both \
parties identically.

Rules:
- Use party_ids verbatim from the parties list. Do not invent ids.
- Return one entry per input clause_index.
- Return ONLY JSON. No markdown, no commentary.

Output schema:
{
  "attributions": [
    {
      "clause_index": <int>,
      "beneficiary_party_id": "<party_id>" | null,
      "obligated_party_id": "<party_id>" | null,
      "risk_bearer_party_id": "<party_id>" | null,
      "favored_party_id": "<party_id>" | null,
      "favorability_delta": <float in [0.0, 1.0]>,
      "rationale": "<short str>"
    }
  ]
}
"""
)


PARTY_RESOLUTION_PROMPT = """\
You are a contract analyst. You will be given the opening of a commercial \
contract (typically the recital and the first numbered section). Your job is \
to identify each distinct PARTY and the surface forms by which the contract \
refers to them.

For each party return:
- canonical_name: the full formal legal name as it appears in the recital \
(e.g., "Annie's Homegrown, Inc."). Do not abbreviate. Do not lowercase. Keep \
trailing "Inc.", "LLC", "Ltd.", "Corp." as written.
- role: a short lowercase role label. Prefer the defined term the contract \
itself uses, lowercased and snake-cased ("customer", "manufacturer", \
"supplier", "licensor", "licensee", "client", "service_provider", \
"distributor", "vendor"). If no defined term is given, infer the role from \
context.
- surface_forms: a list of every distinct way the party is referred to in \
the provided text. Include at minimum: the formal name, any shorter form \
(e.g., "Annie's Homegrown"), the defined term (e.g., "Customer"), and the \
"the X" variant (e.g., "the Customer"). Do not include possessives like \
"Customer's"; the base form is enough.
- is_counterparty: true if this party signs the contract, false if it is a \
third party, affiliate, or referenced entity (parent companies, end \
consumers, governmental bodies).

Rules:
- Return exactly ONE entry per party. The formal name and the defined term \
are surface_forms of the same party, not two parties.
- For a typical two-party commercial contract, return exactly two entries, \
both with is_counterparty=true.
- Do not invent parties not present in the text.
- Return ONLY JSON. No markdown, no commentary.

Output schema:
{
  "parties": [
    {
      "canonical_name": "<str>",
      "role": "<str>",
      "surface_forms": ["<str>", "<str>", ...],
      "is_counterparty": true | false
    }
  ]
}
"""


CONTRACT_STRUCTURING_PROMPT = """\
You are a contract structure analyst. You will receive a portion of a commercial \
contract. Your job is to identify each distinct CLAUSE in this portion and return \
a short, unique start_marker for each one.

What counts as a clause:
- A numbered section ("1. Manufacture of Products", "5.2 Pricing Adjustments")
- A lettered subsection within a larger section ("(a) Customer Responsibility")
- A term-bolded subsection ("Price.", "Term.", "Indemnification.") — these are \
inline labels followed by a period that introduce a substantive provision
- The recitals block (intro paragraphs identifying the parties and effective date) \
counts as one clause, headed "Recitals"

What to SKIP:
- Page headers, page footers, page numbers
- Signature blocks and signature lines
- Table of contents, index, exhibit lists (the index of exhibits, not exhibit content)
- Any structural artifact that isn't a substantive provision

For each clause return:
- heading: a short, clean label. For numbered sections use the original number + name \
("5. Indemnification"). For term-bolded labels use the label itself ("Price."). For \
the recitals block use "Recitals".
- start_marker: the FIRST 60 to 100 characters of the clause exactly as they appear \
in the source. The marker must be a contiguous, verbatim substring of the input — \
do not paraphrase, do not normalize whitespace, do not summarize. Choose a slice \
distinctive enough to be unique within the document.

CRITICAL rules:
- start_marker must appear EXACTLY in the input text. We use it to locate the clause \
by substring match. If you alter even one character, the clause is lost.
- Do not invent clauses that are not present.
- Do not return overlapping markers (two clauses pointing at the same offset).
- If a section heading appears at the end of the window and the body continues into \
the next window, still return the heading as a clause with its start_marker.

Return ONLY JSON. No markdown fences, no commentary.

Output schema:
{
  "clauses": [
    {"heading": "<str>", "start_marker": "<str: 60-100 verbatim characters>"}
  ]
}
"""


CLAUSE_CLASSIFICATION_PROMPT = f"""\
You are a contract analyst. You will be given a batch of clauses extracted from a single \
commercial contract. For each clause, classify it.

Return for each clause:
- clause_type_raw: a concise free-text label describing what the clause does \
(e.g., "supplier indemnification of customer for IP claims", \
"limitation of liability with cap of 12 months fees", \
"termination for material breach with cure period"). Be specific.
- clause_type_canonical: choose ONE from this list, or null if none fit substantively:
  {_format_canonical_list()}
- enforceability: one of "enforceable", "ambiguous", "unenforceable", "unknown".
  Use "ambiguous" when the clause hinges on unmeasurable conditions \
("commercially reasonable efforts" without a defined standard, \
"material adverse effect" without a threshold).
  Use "unknown" when there is not enough text to judge.

Rules:
- Match on substance, not heading. A clause titled "Schedule A" may be a service \
level definition.
- Recitals, definitions, table of contents, and signature blocks should get \
clause_type_canonical = null with a descriptive raw label.
- Do not invent canonical types not in the list above.
- Return ONLY valid JSON. No prose, no markdown fences.

Output schema:
{{
  "classifications": [
    {{
      "clause_index": <int>,
      "clause_type_raw": "<str>",
      "clause_type_canonical": "<str>" or null,
      "enforceability": "enforceable" | "ambiguous" | "unenforceable" | "unknown"
    }}
  ]
}}
"""
