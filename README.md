# Agentic RAG — Data Retriever + Report Generator

A two-agent Retrieval-Augmented Generation system built on the **OpenAI Agents
SDK**. One agent searches a local knowledge base; a second agent turns what it
finds into a written answer. Neither can do the other's job.

```
                 ┌──────────────────┐
User question ──▶│  Data Retriever  │  tool: search_knowledge_base
                 │    (gpt-5-mini)  │  ── BM25 ──▶ knowledge_base.txt
                 └────────┬─────────┘
                          │  raw snippets, deduplicated
                          ▼
                 ┌──────────────────┐
                 │ Report Generator │  no tools
                 │    (gpt-5-mini)  │
                 └────────┬─────────┘
                          ▼
                    Final answer
```

---

## How this answers the evaluation criteria

| Criterion | How it is met | Check it yourself |
|---|---|---|
| **Correct use of the framework** to define agents and orchestrate the workflow | `agents.py` builds two `Agent` objects on the OpenAI Agents SDK. The search function is a `@function_tool`, so the retriever calls it through the SDK's tool loop and chooses its own queries. `pipeline.py` orchestrates with two `Runner.run` calls and a run-scoped `RetrievalSession` passed as `context=`. The pattern choice — a deterministic chain over handoff or supervisor — is argued in [Design](#why-a-deterministic-chain-not-a-handoff-or-a-supervisor) | `python main.py -v "How many annual leave days do I get?"` logs every tool call the retriever makes |
| **Effective RAG mechanism** (the custom retrieval tool) | `retrieval.py` is the whole mechanism in dependency-free Python: paragraph chunking that keeps section headings, light Porter stemming at index and query time, BM25 ranking with an IDF floor, and zero-scoring chunks dropped so an off-topic question returns nothing rather than confident noise. The agent adds query strategy on top — reformulation, one search per sub-topic, and a map of the corpus sections in its instructions | `python -m pytest tests/test_retrieval.py` — 37 tests, no API key, no network |
| **Clarity and quality of the final output** — non-redundant, accurate, well formatted | Redundancy is removed before the reporter ever sees it: hits are merged by chunk id across parallel searches, keeping the best score. Accuracy is enforced by grounding rules — general knowledge is not evidence, and "the knowledge base does not cover this" is a valid answer. Formatting rules require a direct opening, one detail item per part of the question, inline `[S12]` citations, and a `Sources:` line | `python main.py --demo --show-context` puts the retrieved snippets next to the answer so every claim can be traced. Demo query 4 is deliberately absent from the corpus |
| **Code structure, readability, Python best practices** | One responsibility per module (config, retrieval, prompts, agents, pipeline), typed signatures throughout, frozen dataclasses for the values that cross agent boundaries, a `Protocol` for the Runner so orchestration is testable without the SDK, prompts kept out of wiring code, and settings validated by `pydantic-settings` rather than read from `os.environ` | `python -m pytest` — 77 tests, all offline |

Where a requirement is enforced by structure rather than by prompt text, there is
a test naming it: `test_answer_never_shows_the_reporter_the_retrievers_own_output`,
`test_reporter_is_given_no_tools`,
`test_retrieve_builds_context_from_the_index_not_agent_prose`.

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
# then put your key in OPENAI_API_KEY
```

Requires Python 3.11 or newer. Developed and tested on 3.12.

### Run it

```bash
# single question
python main.py "What is the policy on international travel?"

# show the snippets the retriever found, alongside the answer
python main.py --show-context "How long do I have to submit an expense claim?"

# the four demo questions used for the screenshots
python main.py --demo --show-context

# interactive
python main.py

# log each search the retriever performs
python main.py -v "How many annual leave days do I get?"
```

### Run the tests

```bash
python -m pytest
```

77 tests, no API key and no network required. Retrieval is plain Python and the
Runner is stubbed in the orchestration tests.

---

## Design

Two companion documents go deeper than this section:

- [`agentic_rag/ARCHITECTURE.md`](agentic_rag/ARCHITECTURE.md) — module-by-module
  detail: the agent table, the retrieval pipeline, the separation guarantees and
  the tests that hold them.
- [`DESIGN_RATIONALE.md`](DESIGN_RATIONALE.md) — why this stack and not the
  alternatives: Agents SDK vs LangGraph, BM25 vs embeddings, and why the corpus is
  not simply pasted into the prompt.

What follows is the short version.

### Why a deterministic chain, not a handoff or a supervisor

The Agents SDK offers handoffs, agent-as-tool, and supervisor patterns. This
project chains two `Runner.run` calls instead, and that is the central design
decision.

The requirement is that the Data Retriever **must not answer the question**. In
a handoff, the retriever's model decides when to transfer control — which means
it can equally decide to answer instead. In a supervisor pattern, a third LLM
call routes between two fixed steps that always run in the same order. Both put
a hard requirement in the hands of a probabilistic component.

Chaining makes the separation structural rather than instructed:

- The retriever's own message never reaches the user or the reporter. The
  pipeline discards it and keeps only what the search tool returned.
- The reporter is constructed with `tools=[]`. It cannot reach the knowledge
  base even if its prompt were subverted.
- The reporter's entire input is `(question, context)`. It has no view of stage
  one's conversation.

The prompts reinforce these boundaries, but they are not what holds them up.
This is verified in `tests/test_pipeline.py`:
`test_answer_never_shows_the_reporter_the_retrievers_own_output` and
`test_reporter_is_given_no_tools`.

### Where the context comes from

The retriever agent decides *what to search for*. The index decides *what the
evidence is*.

Tool calls write their hits into a run-scoped `RetrievalSession`
(`Runner.run(..., context=session)`). The pipeline reads snippets from that
session rather than parsing the model's messages, which gives two things:

1. **Deduplication at the source.** `gpt-5-mini` fans out three or four
   searches in parallel for a broad question, and those result sets overlap
   heavily. Merging by chunk id — keeping the best score each chunk earned —
   collapses them. Before this, a single question sent the same paragraph to the
   reporter four times.
2. **The retriever cannot author evidence.** Snippets are real `SearchHit`
   objects taken off the index. Fabricating or editing one is not possible, as
   opposed to merely forbidden.

### Retrieval: BM25 over paragraph chunks

`agentic_rag/retrieval.py` is dependency-free, deterministic, and unit tested
without an API key.

- **Chunking** — one chunk per paragraph, tagged with its section heading and a
  stable id (`S1`, `S2`, …). The id is what the reporter cites.
- **Section headings are indexed with the body.** "Travel Policy" often appears
  only in a heading, so without this, "what is the travel policy" scores zero
  against every chunk.
- **Light stemming** at both index and query time, so a question phrased in the
  user's words matches text phrased in the handbook's: "hotel cap" finds "Hotels
  are capped at". A small subset of Porter — plurals, then `-ing`/`-ed` with
  Porter's undoubling guard so "called" does not collapse to "cal".
- **Zero-scoring chunks are dropped**, so an off-topic question returns nothing
  instead of confidently irrelevant text. That empty result is what lets the
  reporter say "not covered" honestly rather than reaching for its own
  knowledge.

Embeddings were considered and rejected. For one local text file, they would add
numpy, a tokenizer, and a network call inside the retrieval path, and would make
the retriever untestable offline — with no measurable recall gain at this corpus
size. The residual gaps in the stemmer ("handling" vs "handle") are covered by
the retriever's ability to reformulate a query, which is precisely why retrieval
is an agent with a tool rather than a bare function call.

### Grounding

The Report Generator is instructed that its general knowledge is not evidence,
and that a short honest "the knowledge base does not cover this" is a correct
answer. Demo query 4 asks about tuition reimbursement, which the knowledge base
deliberately says nothing about — see `screenshots/Q4.png`.

---

## Project layout

```
.
├── main.py                  # CLI: single question, --demo, or interactive
├── knowledge_base.txt       # the corpus (fictional company handbook)
├── requirements.txt
├── pytest.ini
├── DESIGN_RATIONALE.md      # why this stack, and why not the alternatives
├── .env.example
├── agentic_rag/
│   ├── config.py            # env-driven settings, OpenAI or Azure
│   ├── retrieval.py         # chunking, stemming, BM25
│   ├── prompts.py           # both agents' instructions
│   ├── agents.py            # agent + tool definitions, RetrievalSession
│   ├── pipeline.py          # the two-stage orchestration
│   └── ARCHITECTURE.md      # module-level architecture and flow reference
├── tests/
│   ├── test_retrieval.py    # chunking, stemming, ranking
│   ├── test_pipeline.py     # orchestration and agent separation
│   ├── test_prompts.py      # the synthesis rules the reporter must follow
│   └── test_config.py       # provider resolution, path handling
└── screenshots/
    ├── Q1.png
    ├── Q2.png
    ├── Q3.png
    ├── Q4.png
    └── Screenshot.pdf      # all four queries together, full-resolution
```

---

## Configuration

All settings are environment variables; see `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `openai`, `azure`, or auto-detect |
| `OPENAI_API_KEY` | — | required for the public OpenAI API |
| `RETRIEVER_MODEL` | `gpt-5-mini` | model for agent 1 |
| `REPORTER_MODEL` | `gpt-5-mini` | model for agent 2 |
| `TOP_K` | `4` | snippets per search |
| `MAX_CONTEXT_SNIPPETS` | `10` | ceiling on the merged context |
| `MAX_RETRIEVAL_TURNS` | `6` | caps the retriever's tool loop |
| `TRACING_ENABLED` | `false` | SDK tracing uploads to the OpenAI platform |

### Switching to Azure OpenAI

The deployment name `gpt-5-mini` is the same on both providers, so no code
changes are needed. Fill in the Azure block in `.env`:

```env
AZURE_OPENAI_ENDPOINT=https://oaibblinnocandiddate01.openai.azure.com/
AZURE_OPENAI_API_KEY=<your key>
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
```

`LLM_PROVIDER=auto` picks Azure up as soon as `AZURE_OPENAI_API_KEY` has a
value. Azure is driven through the Chat Completions API, which does not accept
the `reasoning` parameter, so that setting is dropped automatically on that path
rather than failing the first request.

### A note on tracing

The Agents SDK uploads execution traces to the OpenAI platform by default. This
project disables tracing unless `TRACING_ENABLED=true`, so questions and
knowledge base content stay local without the user needing to know to turn it
off.

---

## Knowledge base

`knowledge_base.txt` is a fictional employee handbook and support reference for
"Siam Nova Digital Co., Ltd." — ten sections covering international and domestic
travel, expenses, leave, remote work, IT security, data classification, support
operations, and onboarding.

It is written with specific figures and thresholds (4,500 THB, fourteen days,
thirty minutes) so answers can be checked against the source rather than merely
sounding plausible. Some topics are deliberately absent so grounding failures
are observable.

To use your own corpus, keep the format — `# Title`, `## Section`, blank-line
separated paragraphs — and point `KNOWLEDGE_BASE_PATH` at it.

---

## Demo questions

| # | Question | What it exercises |
|---|---|---|
| 1 | What is the policy on international travel? | Broad question; retriever fans out several searches and the results are merged |
| 2 | Hotel in Tokyo, 300 baht taxi with no receipt — what can I claim and by when? | Multi-hop across two sections: regional hotel cap, receipt threshold, filing deadline |
| 3 | Production is down — response time and escalation? | Operational lookup with severity tiers |
| 4 | Does the company reimburse tuition fees for a master's degree? | Not in the corpus; tests grounding |

Screenshots of each are in `screenshots/` as individual PNGs, and together at
full resolution in `screenshots/Screenshot.pdf`.
