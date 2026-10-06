# Vector Lex — Architecture

## The Core Idea

Vector Lex has one job: turn uploaded legal PDFs into searchable, structured, citation-ready intelligence. The trick is *how* it's built.

The entire system is a **shared core library** with two thin adapters bolted on top — a FastAPI HTTP server and a FastMCP stdio server. Same business logic, same database calls, same search pipeline. Two completely different interfaces. Zero code duplication.

```
┌─────────────────┐   ┌─────────────────┐
│    FastAPI      │   │    FastMCP      │
│  HTTP adapter   │   │  MCP adapter    │
│  (19 routes)    │   │  (13 tools)     │
└────────┬────────┘   └────────┬────────┘
         │                     │
         │   same function     │
         │   same import       │
         └──────────┬──────────┘
              ┌─────┴──────┐
              │            │
              │  vectorlex │
              │    .core   │
              │            │
              └─────┬──────┘
                    │
          Supabase PostgreSQL
           pgvector · S3
```

Everything interesting lives in `core/`. The adapters register routes and tools over core functions and do nothing else.

A second package, `contract_theory/`, sits beside `core/` and is mounted into both adapters only when `CONTRACT_THEORY_ENABLED=true`. With it on, the adapters gain 6 routes and 6 tools. See [Contract Theory](#contract-theory) below.

This means:
- **The Next.js frontend** hits the FastAPI server to trigger processing and run searches.
- **Claude** (or any MCP client) calls the same functions through the MCP server to search documents, retrieve chunks, and manage analytical memories.
- **Neither adapter knows anything about PDFs, embeddings, or PostgreSQL.** They just call core functions and return the results.

---

## The Processing Pipeline

A PDF goes through six stages. Each stage validates against the previous one — content doesn't disappear silently.

```
         ┌──────────┐
         │  Upload  │  (Next.js frontend → Supabase S3)
         └────┬─────┘
              │
    POST /process/{file_id}
              │
   ┌──────────▼──────────┐
   │   1. DOWNLOAD       │  S3 → temp file
   ├─────────────────────┤
   │   2. EXTRACT        │  pdfplumber + vision OCR fallback
   │      validate: lossless join ✓
   ├─────────────────────┤
   │   3. CLASSIFY       │  LLM → document_type, filing_party, metadata
   │      fallback: "unknown" (never crashes)
   ├─────────────────────┤
   │   4. STRUCTURE      │  LLM → hierarchical sections, transcript turns
   │      validate: ≥95% text coverage ✓
   │      large docs: overlapping 15-page windows
   ├─────────────────────┤
   │   5. CHUNK          │  section-aware splitting + LLM enrichment
   │      validate: ≥98% coverage ✓
   │      transcripts: speaker-turn grouping
   ├─────────────────────┤
   │   6. EMBED + STORE  │  text-embedding-3-small → pgvector
   │      validate: ≥93% end-to-end ✓
   └─────────────────────┘
              │
         Documents, chunks, embeddings,
         and validation records all land
         in Supabase PostgreSQL.
```

The validation gates are the secret weapon. At every stage, we compute word-level coverage between the input and output. If the LLM dropped content during structuring, we know. If chunking lost a section, we know. The pipeline *measures its own fidelity*.

---

## The Search Path

Vector search with pgvector, not a separate vector database. One PostgreSQL instance holds everything — documents, chunks, embeddings, memories, search logs. No infrastructure to sync, no consistency problems, no extra bills.

```
  "What did the court order regarding custody?"
              │
              ▼
     ┌─────────────────┐
     │  embed query    │  text-embedding-3-small
     │  (1536 dims)    │
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  pgvector       │  cosine similarity via <=> operator
     │  HNSW index     │  filtered by user_id (multi-tenant)
     │  + metadata JOIN│  optional: doc_type, filing_party, relevance
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  XML context    │  <document index="1">...</document>
     │  builder        │  enables [Source N] citations
     └────────┬────────┘
              │
              ▼
     ┌─────────────────┐
     │  Streaming RAG  │  SSE events: session → tokens → sources → done
     │  with sessions  │  in-memory history, 1hr TTL
     └─────────────────┘
```

The `user_id` column is denormalized onto `document_chunks` specifically so the HNSW index + WHERE filter can run without joining `documents` on every vector search. One column costs a few bytes per row. A JOIN on every search query costs latency at scale.

---

## The Database

Six tables in `public`, plus a separate `contract_theory` schema (below). No ORM. Raw SQL with psycopg3 and parameterized queries.

```
┌───────────────────────────────────────────────────┐
│                  Supabase PostgreSQL              │
│                                                   │
│  files ◄──────── documents ◄──── document_chunks  │
│  (from UI)       │                  │             │
│                  │                  │ vector(1536)│
│  file_processing ▼                  │ HNSW index  │
│  _runs          document_           │             │
│                 validations         │             │
│                                     │             │
│  memories ◄──── search_log ─────────┘             │
│  (per-user)     (analytics)                       │
└───────────────────────────────────────────────────┘
```

- **`documents`** — metadata, full text, structured content as JSONB (sections, turns, citations, exhibits, orders — all in one column, queryable via JSON operators, no recursive section tables)
- **`document_chunks`** — text + 1536-dim embedding + enrichment metadata (topic, key_concepts, relevance from LLM)
- **`document_validations`** — coverage scores at each pipeline stage
- **`memories`** — saved analytical work (timelines, comparisons, summaries) that persists across sessions
- **`search_log`** — every search query, filters, and top results for analytics
- **`document_similarities`** — precomputed IDF-weighted Jaccard similarity between a user's documents (migration 002), recomputed after each document is processed

The `files` and `file_processing_runs` tables already exist from the Next.js file upload package. The orchestrator reads from `files` to get the S3 storage key, and writes to `file_processing_runs` so the admin dashboard shows processing status in real time. No new infrastructure — just new tables alongside existing ones.

---

## Contract Theory

`contract_theory/` treats a commercial contract as an economic system: who carries which risk, who holds which authority, and whether the incentives line up. Every score traces back to a verbatim span of the contract.

It reads processed documents from `core` and never the other way around. `core` has no import of `contract_theory`, so the feature can be removed without touching the base pipeline.

### Pipeline

`analyze_contract(document_id)` runs on a document `core` has already processed. A reset step first deletes the document's prior contract-theory rows, so re-runs are idempotent:

```
   1. STRUCTURE     contract-aware LLM pass returns short start markers,
                    located in full_text to get exact char offsets
   2. SEGMENT       walk the tree into Clause records; batched LLM call
                    classifies each into a 30-bucket canonical type set
   3. PARTIES       resolve canonical party names plus every surface form
   4. ATTRIBUTE     per clause: favored party, obligated party, risk bearer,
                    favorability delta; risk transfers + incentive mechanisms.
                    Every structurally asymmetric clause type gets a second
                    opinion that quotes both parties' terms; only a "mutual"
                    verdict changes the answer, any proposed direction change
                    is kept out and flagged for review
   5. SCORE         per-party rollup and overall balance, Bayesian-smoothed,
                    with a confidence on the balance read
   6. THEORY        findings across 5 frameworks (incentive alignment, moral
                    hazard, adverse selection, principal-agent, risk transfer);
                    a finding without sourced clauses is dropped
   7. EXECUTIVE     buyer-facing headline + "working" / "push back" bullets,
                    written as a neutral analyst; bullets must cite clauses,
                    every number must come from key facts computed in code or
                    from the cited clause text, and critical findings can only
                    appear under "push back"
   8. VALIDATE      attribution coverage, party normalization, scoring evidence;
                    asymmetry recognition warns but never fails
```

Each stage persists before the next one runs. A theory or executive failure leaves the earlier stages in place and the run still succeeds without that output.

### Storage

Ten tables in the `contract_theory` schema: `parties`, `clauses`, `attributions`, `risk_transfers`, `incentive_mechanisms`, `theory_findings`, `profiles`, `executive_findings`, `comparisons`, `profile_validations` (migrations 003 to 005). The only foreign keys into `public` are `document_id` references, so `DROP SCHEMA contract_theory CASCADE` removes the feature's data entirely.

### Configuration

`ContractTheorySettings` in `contract_theory/config.py` reads from env: the `CONTRACT_THEORY_ENABLED` switch (default off), the validation thresholds, and the scoring smoothing parameters. The canonical clause types and the document-intent map live in the same file.

### Planned

`docs/contract-theory-v1.2.md` covers parent-contract linkage for amendments, a check on clause types that should never come back neutral, and one theory call per framework. Its fourth item, executive findings, is the EXECUTIVE stage above.

---

## Design Decisions Worth Calling Out

### Free strings, not enums

`document_type` and `filing_party` are `VARCHAR`, not PostgreSQL enums. The LLM classifies freely — "motion_to_compel", "sur-reply", "amicus_brief" — and we store exactly what it returns. No taxonomy management, no migration every time a new document type appears, no enum mismatch errors. Works for family court today, corporate litigation tomorrow, immigration law next month.

### Structured content as JSONB

The full section tree, transcript turns, citations, exhibits, and court orders are stored as a single JSONB column on `documents`. This avoids:
- A recursive `sections` table with self-referential foreign keys
- A `transcript_turns` table with a foreign key back to documents
- Separate `citations`, `exhibits`, `orders` tables

One column. Queryable with `->`, `->>`, `@>`. Reconstructable into the full document model with one read.

### Synchronous psycopg3

The pipeline is CPU/IO-bound — LLM API calls, PDF parsing, embedding generation. It runs in FastAPI `BackgroundTasks`. Async database drivers add complexity (connection pool management, event loop coordination) for zero benefit here. Sync connections are simpler, correct, and debuggable.

### LLM robustness at every layer

- **JSON repair** for truncated LLM output (unmatched braces, unclosed strings)
- **Retry with fallback** on classification failure
- **Graceful degradation** — classification never crashes, it returns "unknown"
- **Vision OCR** for scanned pages (>50% empty pages triggers GPT-4o-mini)
- **Overlapping windows** for large documents (15-page chunks with 2-page overlap)

### Multi-tenant by default

`user_id` appears on chunks, memories, search logs, and every query. Not bolted on later — baked in from day one. The HNSW vector index works with filtered queries because pgvector supports WHERE clauses on indexed searches.

---

## File Map

```
src/vectorlex/
├── core/                          # The brain. All business logic lives here.
│   ├── config.py                  #   Settings from env vars
│   ├── models/                    #   Pydantic models (5 files)
│   ├── llm/                       #   OpenAI client, prompts, OCR, JSON repair
│   ├── validation/                #   Coverage checks at every pipeline stage
│   ├── db/                        #   PostgreSQL: documents, chunks, memories
│   ├── storage/                   #   S3 download from Supabase storage
│   ├── pipeline/                  #   Extract → classify → structure → chunk → orchestrate
│   ├── search/                    #   pgvector cosine similarity
│   └── rag/                       #   Context builder, sessions, SSE streaming
├── contract_theory/               # Opt-in contract analysis. Imports core, never imported by it.
│   ├── config.py                  #   Settings, canonical clause types, intent map
│   ├── prompts.py                 #   All contract-theory LLM prompts
│   ├── models/                    #   Clauses, parties, attribution, scoring, theory, validation
│   ├── pipeline/                  #   structure → segment → parties → attribute → score → theory → executive
│   ├── validation/                #   Contract validation report
│   ├── db/                        #   CRUD over the contract_theory schema
│   ├── api/                       #   6 FastAPI routes under /contracts
│   └── mcp/                       #   6 MCP tools, registered when enabled
├── api/                           # Thin FastAPI adapter
│   ├── app.py                     #   FastAPI instance + route registration
│   ├── deps.py                    #   Auth dependency (bearer token)
│   └── routes/                    #   health, process, documents, search, rag, console
└── mcp/                           # Thin FastMCP adapter
    ├── server.py                  #   13 tool registrations over core functions
    └── __main__.py                #   python -m vectorlex.mcp

migrations/                        # 001 core schema, 002 similarities, 003-005 contract_theory
scripts/                           # ingest_contract, export_contract_analysis, test_segmentation
tests/                             # contract_theory scoring + executive tests, LLM mocked (CI: ruff, pytest)
```

Two adapters that are barely more than import statements and function calls. A core library that doesn't know or care how it's being called. An analysis layer on top that can be switched off or dropped without touching either.
