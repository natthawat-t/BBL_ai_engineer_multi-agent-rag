# Agentic RAG — Architecture & Flow

## Overview

A two-agent Retrieval-Augmented Generation system built on the **OpenAI Agents SDK**. A `Data Retriever` agent searches a local knowledge base through a custom BM25 tool and returns raw snippets; a `Report Generator` agent synthesises those snippets into a grounded, cited answer. The two are wired as a deterministic sequential chain rather than a handoff, so the retriever structurally cannot answer the user and the reporter structurally cannot reach the corpus.

Exposed as a **CLI** (`main.py`) with single-question, demo, and interactive modes.

---

## Tech Stack

| Component | Technology |
|---|---|
| Agent Framework | OpenAI Agents SDK (`agents`) 0.19.4 |
| LLM | gpt-5-mini — OpenAI Responses API, or Azure OpenAI via Chat Completions |
| Knowledge Base | Local text file (`knowledge_base.txt`), markdown-ish sections |
| Retrieval | BM25 in pure Python — no embeddings, no vector store, no network |
| Tool Protocol | `@function_tool` (`search_knowledge_base`) — direct in-process call |
| Config | `pydantic-settings` 2.12.0 (env + `.env`, validated at startup) |
| Interface | CLI via `argparse` + `rich` 14.3.2 |
| Tests | pytest 9.0.3 + pytest-asyncio 1.3.0 — 77 tests, fully offline |
| Language | Python 3.11+ (developed on 3.12), async |

---

## File Structure

```
.
├── main.py                  # CLI: single question, --demo, interactive
├── knowledge_base.txt       # the corpus (fictional company handbook)
├── requirements.txt
├── pytest.ini
├── .env.example
├── agentic_rag/
│   ├── pipeline.py          # Sequential orchestrator (retrieve -> generate)
│   ├── agents.py            # Agent + tool definitions, RetrievalSession
│   ├── retrieval.py         # Chunking, stemming, BM25 index (dependency-free)
│   ├── prompts.py           # All agent instructions, isolated from wiring
│   ├── config.py            # Env-driven settings, OpenAI or Azure
│   ├── __init__.py          # Package version
│   └── ARCHITECTURE.md      # This file
└── tests/
    ├── test_retrieval.py    # Chunking, tokenizing, stemming, BM25 (37)
    ├── test_pipeline.py     # Orchestration + agent separation (19)
    ├── test_prompts.py      # Synthesis rule contracts (11)
    └── test_config.py       # Provider resolution, paths, bounds (10)
```

---

## Agent Architecture

### Orchestrator: `pipeline.answer()` (plain async function)

Not an agent. Two `Runner.run` calls in fixed order, with a run-scoped `RetrievalSession` carrying evidence between them. There is no routing LLM and no model-controlled transfer of control.

### Agents (2 total)

```
┌─────────────────────────────────────────────────────────────┐
│                   pipeline.answer()                         │
│              (deterministic orchestrator)                   │
│                                                             │
│  ┌────────────────────┐                                     │
│  │ KB INDEX LOAD      │  ← fails before any paid LLM call   │
│  │ (Python, no LLM)   │    if the corpus is missing         │
│  └─────────┬──────────┘                                     │
│            │ FileNotFoundError → STOP                       │
│            │ ok ↓                                           │
│  ┌─────────────────────┐         ┌──────────────────────┐   │
│  │   Data Retriever    │────────▶│ search_knowledge_base│   │
│  │   (gpt-5-mini)      │◀────────│  @function_tool      │   │
│  │   effort: low       │ snippets│  BM25 over chunks    │   │
│  └─────────┬───────────┘         └──────────┬───────────┘   │
│            │                                │ writes hits   │
│            │ final message DISCARDED        ▼               │
│            │                     ┌──────────────────────┐   │
│            │                     │  RetrievalSession    │   │
│            │                     │  merge by chunk_id   │   │
│            │                     │  keep best score     │   │
│            │                     └──────────┬───────────┘   │
│            │                                │               │
│      no tool call?                   merged, capped         │
│      └──▶ fallback direct BM25              │               │
│                                             ▼               │
│                                    format_snippets()        │
│                                    or NO_MATCH notice       │
│                                             │               │
│                              build_report_request(q, ctx)   │
│                                             ▼               │
│                                 ┌──────────────────────┐    │
│                                 │  Report Generator    │    │
│                                 │  (gpt-5-mini)        │    │
│                                 │  tools=[]            │    │
│                                 └──────────┬───────────┘    │
└────────────────────────────────────────────┼────────────────┘
                                             ▼
                                  Final answer + Sources:
```

| # | Agent | Model | Tools | Reasoning | Purpose |
|---|---|---|---|---|---|
| 1 | `Data Retriever` | gpt-5-mini | `search_knowledge_base` | low | Plans and runs keyword searches; never answers |
| 2 | `Report Generator` | gpt-5-mini | none | default | Synthesises snippets into a cited, grounded answer |

**Note:** Agent 1's own final message is thrown away. It is instructed to emit the
sentinel `RETRIEVAL_COMPLETE`, so an accidental attempt to answer the question is
visible in the trace rather than silently reaching the user. The context passed
onward is rebuilt from the `SearchHit` objects the tool wrote into the session.

---

## Pipeline Flow

1. Load and cache the BM25 index — a missing or unreadable corpus fails here, before any LLM call
2. `Runner.run(Data Retriever, question, context=session, max_turns=…)` → agent issues 1–5 tool calls
3. `search_knowledge_base` writes each result set into the `RetrievalSession`, merging by `chunk_id`
4. `session.merged_hits(limit=MAX_CONTEXT_SNIPPETS)` → `format_snippets()` → context block, or `NO_MATCH`
5. `build_report_request(question, context)` → the reporter's single, XML-delimited input
6. `Runner.run(Report Generator, request)` → final answer
7. Return `PipelineResult(question, context, answer, searches, elapsed_seconds)`

---

## Deterministic Agent Separation

The requirement "the retriever must not answer the question" is enforced by
structure, not by prompt text. Prompts reinforce these boundaries but are not what
holds them up.

| Mechanism | Guarantee | Test |
|---|---|---|
| Two chained `Runner.run` calls | No model decides when control transfers, so no model can decline to transfer | `test_answer_runs_retriever_then_reporter_in_order` |
| Retriever's `final_output` discarded | The retriever's prose has no path to the user or to the reporter | `test_answer_never_shows_the_reporter_the_retrievers_own_output` |
| Context rebuilt from `SearchHit` objects | The retriever chooses queries but cannot author, edit, or fabricate evidence | `test_retrieve_builds_context_from_the_index_not_agent_prose` |
| Reporter constructed with `tools=[]` | Stage 2 cannot reach the corpus even if its prompt were subverted | `test_reporter_is_given_no_tools` |
| Reporter input is only `(question, context)` | No view of stage 1's conversation or tool history | `test_answer_gives_reporter_the_question_and_the_context` |
| `_MAX_TOP_K = 8` clamp in the tool | The model cannot pull the whole corpus into context in one call | — |
| `MAX_RETRIEVAL_TURNS` cap | A broad question cannot run the tool loop away | `test_retrieve_passes_a_session_and_turn_cap_to_the_runner` |

---

## Degradation Paths

### No tool call at all

```
Retriever answers from its own knowledge without searching
  → session.queries is empty
  → logger.warning
  → direct kb.search(question, top_k=TOP_K)
  → system degrades to plain RAG, never to an empty context
```

### Searched, found nothing

Keyed on *whether a search happened*, not on whether it succeeded. An empty result
set is a legitimate outcome: it reaches the reporter as an explicit `NO_MATCH`
notice, and the reporter is instructed that "the knowledge base does not cover
this" is a correct answer. No retry, no fallback, no padding with adjacent text.

| Method | Purpose |
|---|---|
| `RetrievalSession.record(query, hits)` | Appends the query; merges hits by `chunk_id`, keeping the best score each chunk earned across all queries |
| `RetrievalSession.merged_hits(limit)` | Deduplicated hits, strongest first, capped at `MAX_CONTEXT_SNIPPETS` |
| `format_snippets(hits)` | Renders the literal payload handed between agents, or the `NO_MATCH` notice |
| `KnowledgeBase.outline()` | Section names with paragraph counts, injected into the retriever's prompt so it targets sections that exist |

---

## Synthesis Rules (the reporter's guardrails)

The reporter has no tools and no code path constraining its output, so its prompt
is the enforcement surface. `prompts.py` defines five rule blocks, each pinned by a
contract test in `tests/test_prompts.py`.

| Block | Enforces |
|---|---|
| `GROUNDING` | Context is the only evidence; general knowledge may not fill gaps; no "typically"/"generally"/"usually" bridges |
| `COVERAGE` | Decompose the question into distinct asks, resolve every one in the order asked, map the user's specific case onto the document's category (Tokyo → the Japan cap), and volunteer nothing the user never raised |
| `NO HEDGING` | Bans "you may be covered", "you might be able to", "check with Finance"; a rule reaches only what its own text names; no invented either-or between unlinked rules |
| `SYNTHESIS` | Merge overlapping snippets; preserve exact figures; never gesture at a figure instead of stating it; keep exceptions attached to the rule they modify |
| `FORMAT` | Short direct opening, one detail item per part of the question, inline `[S12]` citations, closing `Sources:` line, no self-referential pointers |

---

## Retrieval: BM25 over paragraph chunks

All search goes through `retrieval.py`, which is dependency-free and deterministic.

### Indexing

```
knowledge_base.txt              KnowledgeBase
──────────────────         ─────────────────────
# Document Title
## Section Heading    ──▶  load_chunks()
A paragraph.                 → Chunk(chunk_id="S1", section=…, text=…)
                                  one chunk per paragraph
Another paragraph.           → Chunk(chunk_id="S2", …)
                                       │
                                       ▼
                             tokenize(section + text)
                               lowercase → strip punctuation
                               → drop stopwords → stem
                                       │
                                       ▼
                             term_freqs, lengths, avg_length, idf
```

### Query

```
search(query, top_k)
  → tokenize(query)                    same pipeline as indexing
  → BM25 score per chunk (k1=1.5, b=0.75)
  → drop chunks scoring 0
  → sort descending, slice top_k
  → list[SearchHit]
```

### Why BM25 over embeddings

| Concern | Embeddings | BM25 (chosen) |
|---|---|---|
| Dependencies | numpy, tokenizer, vector store | none |
| Retrieval path | Network call per search | In-process, sub-millisecond |
| Testability | Needs an API key or a mock | 37 offline unit tests |
| Determinism | Model-version dependent | Fully reproducible |
| Recall at this corpus size | No measurable gain over BM25 on ~39 chunks | Sufficient |
| Wording mismatch | Handled by the embedding | Handled by stemming + agent reformulation |

### Retrieval design details

| Decision | Reason |
|---|---|
| Section headings indexed with the body | "Travel Policy" often appears only in a heading; "what is the travel policy" would otherwise score zero against every chunk |
| IDF floor of 0.01 | Without it, a term in more than half the chunks gets negative weight and actively pushes the right answer down |
| Light Porter stemming (plurals, `-ing`/`-ed`) | Closes the gap between "hotel cap" and "Hotels are capped at"; the undoubling guard stops `called` → `cal` |
| Token regex keeps `4,500` and `99.5` intact | The corpus is mostly thresholds; splitting them makes numeric questions unanswerable |
| Zero-scoring chunks dropped | An off-topic question returns nothing rather than confident noise, which is what makes an honest "not covered" possible |
| Residual stemmer gaps left unfixed | "handling"/"handle" still misses — covered by the agent's ability to reformulate, which is precisely why retrieval is an agent with a tool and not a bare function call |
| Async tool + module-level cache | Parallel searches run on the event loop, so no thread race indexes the corpus twice |

---

## Key Design Decisions

- **Deterministic chain over handoff or supervisor**: the brief requires the retriever not to answer. A handoff puts that requirement in the hands of the retriever's model, which can equally decide to answer instead. A supervisor adds a third LLM call to route between two steps that always run in the same order. Chaining makes the separation structural.
- **Evidence from the index, not from the model**: the agent owns query strategy; `RetrievalSession` owns what counts as evidence. This also deduplicates the heavy overlap between parallel searches at the source, instead of handing the reporter the same paragraph four times.
- **Reporter has zero tools**: capability removal rather than instruction. Nothing to subvert.
- **Prompts isolated in `prompts.py`**: instructions are iterated far more often than wiring, and the reporter's rules are the project's main tuning surface.
- **`Protocol` for the Runner**: `RunnerLike` lets the orchestration tests stub the SDK entirely, so 19 tests cover the wiring with no API key.
- **Settings validated at startup**: `pydantic-settings` with `Field` bounds, so a bad `TOP_K` fails before a request rather than mid-run.
- **Index before the first LLM call**: a missing corpus should not cost tokens to discover.
- **Tracing off by default**: the SDK uploads traces to the OpenAI platform unless disabled; questions and corpus content stay local without the user needing to know.
- **Reasoning effort split**: `low` for the retriever, since choosing keywords and judging coverage is shallow and called more often. Default for the reporter, where synthesis quality is the product.
- **Stage callback, not a progress bar**: both stages are 10s+ reasoning calls, and a silent terminal is indistinguishable from a hang. `on_stage` names the running stage without the pipeline knowing anything about the CLI.

---

## Configuration

```env
# Provider — "openai", "azure", or "auto" (picks azure once the azure key is set)
LLM_PROVIDER=auto
OPENAI_API_KEY=sk-...

# Azure alternative — same deployment name, no code change
AZURE_OPENAI_ENDPOINT=https://oaibblinnocandiddate01.openai.azure.com/
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
AZURE_OPENAI_API_VERSION=2024-12-01-preview

# Models
RETRIEVER_MODEL=gpt-5-mini
REPORTER_MODEL=gpt-5-mini

# Retrieval
KNOWLEDGE_BASE_PATH=knowledge_base.txt
TOP_K=4                    # snippets per search (1-20)
MAX_CONTEXT_SNIPPETS=10    # ceiling on the merged context (1-40)
MAX_RETRIEVAL_TURNS=6      # caps the retriever's tool loop (2-20)

# Observability
TRACING_ENABLED=false
```

### Provider resolution

`Settings.provider` collapses `auto` into a concrete `"openai"` or `"azure"` by
checking whether `AZURE_OPENAI_API_KEY` has a value. Everything downstream reads
that property, never `LLM_PROVIDER` directly.

On Azure the "model" is the deployment name, and the SDK is driven through
`OpenAIChatCompletionsModel` rather than the Responses API it reaches for by
default. Chat Completions rejects the `reasoning` parameter, so `_reasoning()`
drops it on that path instead of failing the first request.
