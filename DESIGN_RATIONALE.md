# Design Rationale

Why this stack, and why the alternatives were rejected. Every claim here is either
measured against this repo or stated as an assumption with its trigger for review.

Measured facts about the corpus, used throughout:

| Metric | Value |
|---|---|
| `knowledge_base.txt` size | 12,375 characters / 1,892 words |
| Rough token count | ~3,100 tokens |
| Paragraph chunks | 39 |
| Sections | 10 |
| Average chunk length | 47 words |
| Snippets a typical answer actually cites | 3 to 5 of 39 |

---

## Decisions at a glance

| Decision | Chosen | Rejected | Deciding reason |
|---|---|---|---|
| Framework | OpenAI Agents SDK | LangChain / LangGraph | Two fixed steps need no graph runtime; the SDK's run-scoped context is exactly the primitive this design requires |
| Retrieval | BM25 over paragraph chunks | Stuff the whole corpus into the prompt | The brief requires a retrieval tool, and stuffing makes grounding unverifiable |
| Ranking | BM25 (lexical) | Embeddings / vector store | Corpus is 39 chunks of figures and proper nouns — exactly where lexical wins and embeddings blur |
| Retriever | An agent that owns a tool | A bare function call before the LLM | Multi-part questions need query decomposition and reformulation |
| Orchestration | Deterministic two-call chain | Handoff or supervisor | A hard requirement must not be delegated to a probabilistic component |

---

## 1. Why the OpenAI Agents SDK and not LangChain / LangGraph

The brief allows either. This is not a case where one is correct and the other is
wrong, so what follows is the actual reasoning rather than a case for a foregone
conclusion.

### What decided it

**The workflow is a straight line with two nodes.** `retrieve` then `generate`. No
cycles, no conditional routing, no human approval gate, no resumable state. In
LangGraph that is a `StateGraph` with two nodes, one edge, a state schema, and a
compile step — machinery whose value is proportional to graph complexity, and this
graph has none. In the Agents SDK it is two `await` calls, which is what
`pipeline.py` does. When the control flow is genuinely a straight line, expressing
it as a straight line is the more honest design.

**The SDK has the one primitive this architecture depends on.** The central
requirement is that the retriever chooses *what to search for* while the index
decides *what counts as evidence*. `Runner.run(agent, input, context=session)`
passes a run-scoped object that the tool receives via `RunContextWrapper` and
writes into directly. So `search_knowledge_base` records real `SearchHit` objects
into a `RetrievalSession`, and the pipeline reads evidence from that session
instead of parsing it back out of the model's messages. The retriever cannot
fabricate a snippet, because it never authors one.

LangGraph can do this with state channels and reducers, and that is arguably its
core strength. But it would be state threaded through a graph in order to
reimplement what the SDK hands over in one keyword argument.

**Dependency surface.** `openai-agents` pulls in the `openai` client and little
else. The equivalent LangChain path is `langchain-core` plus `langchain-openai`
plus `langgraph`, three packages with their own release cadences and a documented
history of interface churn across minor versions. For a graded submission that a
reviewer will `pip install` months from now, four pinned runtime dependencies is a
feature.

**Two smaller wins.** Reasoning effort is a first-class `ModelSettings` field, so
the retriever runs at `low` (choosing keywords is shallow, and it is the agent
called more often) while the reporter runs at the default, where synthesis quality
is the actual product. And swapping to the Azure endpoint in the brief is one
function, `_resolve_model`, returning an `OpenAIChatCompletionsModel` instead of a
model name — no change anywhere else in the codebase.

### What LangGraph would genuinely do better

Stating this plainly, because a rationale that finds no merit in the alternative is
not a rationale.

- **Checkpointing and resumability.** LangGraph persists state per node, so a run
  that fails at synthesis can resume without re-retrieving. This project re-runs
  both stages, which is acceptable at two stages and would not be at six.
- **Cyclic and conditional flows.** A "retrieve, grade the context, retrieve again
  if it is thin" loop — corrective RAG — is a first-class graph pattern. Here that
  loop lives inside the retriever agent's own tool-calling turns, which is less
  observable and less controllable.
- **Human-in-the-loop.** Interrupting before a node, surfacing state to a person,
  and resuming is built in. There is no such requirement here.
- **Ecosystem breadth.** Dozens of maintained retriever, loader, and vector store
  integrations. Irrelevant when the corpus is one text file and retrieval is 200
  lines of local Python, and a liability when it tempts you to import a framework
  for something you could write and test yourself.

**The trigger to switch:** if this pipeline grows a retrieval-grading loop, needs
to resume mid-run, or adds an approval gate, the Agents SDK stops being the
simpler option and LangGraph becomes the right tool. At two deterministic steps it
is not close.

---

## 2. Why not just feed the whole document to gpt-5-mini

This deserves a straight answer, because the usual argument for RAG does not apply
at this scale and pretending otherwise would be dishonest.

### The usual argument does not apply here

The entire corpus is **~3,100 tokens**. It fits in gpt-5-mini's context window
with room to spare, hundreds of times over. So:

- "It doesn't fit" — false. It fits trivially.
- "Attention degrades over long contexts" — the lost-in-the-middle effect is real,
  but it is not the binding constraint on 3,100 tokens of well-structured
  headed prose. Claiming it here would be arguing from a paper rather than from
  this corpus.
- "RAG is cheaper" — **false at this size, and worth being precise about.** Stuffing
  costs one call carrying ~3,100 tokens of corpus. This system pays for a retriever
  with ~900 tokens of instructions plus corpus map, three to five tool results of
  roughly 350 tokens each across several turns, and then a second call carrying the
  merged context. Measured by tokens per question, the two-agent design is *more*
  expensive than stuffing at 39 chunks. It crosses over as the corpus grows, but it
  has not crossed over here.

Anyone evaluating this repo should know I am not claiming a cost or capability win
at this corpus size. The reasons are elsewhere, and they are stronger.

### The reasons that actually hold

**1. The brief requires it.** The task specifies a Data Retriever agent whose tool
"reads the knowledge_base.txt file and performs a simple keyword or basic semantic
search", and lists "effective implementation of the RAG mechanism (the custom data
retrieval tool)" as an evaluation criterion. Passing the whole file to the model
and calling it retrieval would not implement the mechanism being assessed. This
alone settles the question, but it is the least interesting reason.

**2. Grounding becomes unverifiable.** When the full corpus is in the prompt, every
answer is consistent with the context by construction, so you cannot distinguish a
grounded answer from a fluent one. Retrieval creates a checkable trail: the answer
cites `[S5]`, `--show-context` shows exactly what `[S5]` said, and a claim tracing
to no snippet is visibly ungrounded. That is why demo query 4 — tuition
reimbursement, deliberately absent from the corpus — is a real test here. With
everything stuffed in, "not covered" is a judgement the model makes silently. With
retrieval, `NO_MATCH` is a fact the tool reports before the reporter is even
invoked.

**3. Failures become separable, which is not academic.** This project hit a real
bug: a question about a Tokyo hotel, a 300 THB taxi, and a filing deadline came
back answering only the taxi, offering a meals per diem as an "alternative", and
hedging with "you may be covered". Because retrieval and synthesis are separate
stages with an inspectable boundary, `--show-context` showed the Japan hotel cap
`[S5]` sitting right there in the context. Retrieval was fine. The defect was
entirely in synthesis, so the fix went into the reporter's prompt rules and
nowhere near the search code. In a single stuffed call there is one opaque box, and
the same symptom gives you no way to tell a retrieval miss from a synthesis miss.

**4. The 3,100-token corpus is a fixture, not a product.** A handbook for a
320-person company is realistically hundreds of pages. An architecture that only
works while the corpus fits in a prompt has to be rewritten the first time it meets
a real one. This one does not: `KNOWLEDGE_BASE_PATH` points at a bigger file,
`MAX_CONTEXT_SNIPPETS` caps what reaches the reporter, and nothing else changes.

**5. Signal-to-noise in the reporter's context.** Handed 39 paragraphs, a model
asked about a taxi fare has 36 irrelevant ones to be distracted by — and the
observed failure mode was exactly that, reaching for the meals per diem. Handing it
3 to 5 ranked paragraphs is a narrower target. This is a plausible mechanism rather
than something I A/B tested, so treat it as the weakest of the five.

---

## 3. Why BM25 and not embeddings

Given that retrieval is warranted, why lexical ranking rather than a vector store?

### The corpus is unusually well suited to lexical search

This handbook is dense with exact figures and proper nouns: `4,500 THB`,
`7,000 THB`, `fourteen calendar days`, `Severity 1`, `99.5 percent`, `Japan`,
`Finance Portal`. These are precisely the tokens BM25 matches exactly and
embeddings blur — in a dense vector, "4,500 THB" and "9,000 THB" sit close
together because they are semantically near-identical, which is the opposite of
what a question about a specific cap needs. The token regex deliberately keeps
`4,500` and `99.5` intact for this reason, and `test_stem_handles_common_inflections`
pins numbers passing through the stemmer untouched.

### What BM25 buys, concretely

- **No network in the retrieval path.** Search is in-process and sub-millisecond.
  An embedding approach puts an HTTP call inside every search, and the retriever
  issues three to five per question.
- **37 offline unit tests.** Ranking is deterministic Python, so chunking,
  tokenizing, stemming, and ranking are all tested with no API key and no network.
  Retrieval quality is the component most worth testing in a RAG system and the one
  usually left untested because it is entangled with a model.
- **Reproducibility.** The same query returns the same chunks in the same order
  today and next year. Embedding results shift when the embedding model version
  shifts.
- **No new dependencies.** numpy, a tokenizer, and a vector store, all avoided.
  BM25 with an IDF floor is about 40 lines.

### The honest cost

BM25 cannot match a paraphrase with no shared vocabulary. Ask "what if I get sick
for a week" and nothing lexically overlaps "medical certificate" — an embedding
would bridge that; stemming will not.

Two things mitigate it. Section headings are indexed with the paragraph body, so
category words like "Leave Policy" are reachable even when absent from the prose.
And more importantly, **this is exactly why retrieval is an agent with a tool
rather than a bare function call**: the agent can reformulate. Its instructions
tell it to try synonyms and the formal policy term after a weak result, and to
search the general category the document is likely to use — "Japan" rather than
"Tokyo" — with the corpus section map supplied in its prompt so it targets
vocabulary that actually exists. Query reformulation by a language model covers a
meaningful share of what embeddings would have covered, without putting a network
call in the retrieval path.

**The trigger to revisit:** a corpus in the low thousands of chunks, genuinely
paraphrase-heavy user queries, or multilingual content where lexical overlap
collapses. At 39 chunks of figure-dense English, embeddings would add three
dependencies, a network hop, and untestability for no measurable recall gain.

---

## 4. Why the retriever is an agent, not a function

A simpler design is available: run BM25 on the raw question, pass the top chunks to
one LLM call, done. Classic single-shot RAG, no agent.

It fails on multi-part questions, which is the interesting case. "I stayed in a
hotel in Tokyo and took a 300 baht taxi without a receipt. What can I claim, and
how long do I have to file it?" scored as one BM25 query ranks chunks by how many
of its terms they contain, so the paragraph answering any single part is buried
under paragraphs that partially match everything. This was observed, not theorised:
an early run issued one concatenated query and the hotel cap never surfaced. The
same question split into `taxi receipt missing claimable amount`,
`expense claim submission deadline`, and `international hotel expenses Tokyo`
returned all three answers.

Deciding that a question has three parts, and choosing three query phrasings, is
language work. It is what the agent is for. Everything else — reading the file,
chunking, ranking, deduplication, capping — stays deterministic Python, because
none of it benefits from a model.

---

## 5. Supporting choices

| Choice | Why | Alternative rejected |
|---|---|---|
| `pydantic-settings` | Typed settings with `Field` bounds validated at import, so a bad `TOP_K` fails before a request instead of mid-run; `Literal` provider with a property that collapses `auto` to a concrete value | Raw `os.environ` reads scattered across modules |
| `rich` | Panels separate the question, the retrieved context, and the answer visually, which is what makes `--show-context` useful as a debugging tool and as a screenshot | `print()`, which makes the two-stage boundary invisible |
| `pytest` + `pytest-asyncio` | 77 tests, all offline. `asyncio_mode = auto` removes per-test markers | Manual scripts, or no tests |
| `Protocol` for the Runner | `RunnerLike` lets 19 orchestration tests stub the SDK entirely, so the wiring is verified with no API key | Mocking the SDK's internals, which couples tests to a third-party surface |
| Frozen dataclasses for `Chunk` / `SearchHit` | The values crossing the agent boundary are immutable, so evidence cannot be mutated in flight | Dicts, which lose type checking and let anything be edited |
| Prompts isolated in `prompts.py` | Instructions are iterated far more than wiring, and the reporter's rules are this project's main tuning surface | Prompts inline in agent construction |
| Hand-written chunking | The corpus format is known and 40 lines of parsing beats a dependency; section headings become citable metadata | A framework text splitter |

---

## 6. Summary

Two claims worth taking away.

The framework choice is not a claim that LangGraph is worse. It is a claim that a
two-node straight line does not need a graph runtime, and that the Agents SDK
happens to provide run-scoped tool context, which is the exact primitive that makes
evidence collection structural here rather than parsed. If the flow grows cycles or
needs to resume, that reasoning reverses.

The retrieval choice is not a claim that 3,100 tokens are too many for gpt-5-mini.
They are not, and this design costs more tokens per question than stuffing would.
It is a claim that stuffing makes grounding unverifiable, makes a retrieval failure
indistinguishable from a synthesis failure — a distinction that located a real bug
in this repo — and produces an architecture that stops working the first time the
corpus is a real handbook instead of a fixture.
