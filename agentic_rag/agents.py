"""Agent and tool definitions.

Two agents, one tool:

* ``build_data_retriever`` — owns ``search_knowledge_base``, decides *what* to
  search for and when it has enough.
* ``build_report_generator`` — no tools at all. It cannot reach the knowledge
  base even if its prompt were subverted.

The knowledge base is loaded once per process and shared by the tool, so BM25
indexing does not repeat on every query.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    function_tool,
    set_default_openai_key,
    set_tracing_disabled,
)
from openai.types.shared import Reasoning

from agentic_rag.config import Settings, get_settings
from agentic_rag.prompts import (
    REPORT_GENERATOR_INSTRUCTIONS,
    build_retriever_instructions,
)
from agentic_rag.retrieval import KnowledgeBase, SearchHit, format_snippets

logger = logging.getLogger(__name__)

_KB_CACHE: dict[Path, KnowledgeBase] = {}

# Upper bound on snippets per search, whatever the model asks for.
_MAX_TOP_K = 8


@dataclass
class RetrievalSession:
    """Run-scoped record of what the retriever actually pulled from the index.

    Passed to ``Runner.run(..., context=session)``, so the tool writes into it
    as it goes. Two reasons this beats reading the tool's return strings:

    * The model issues searches in parallel and they overlap heavily. Merging by
      chunk id here removes the duplication at the source, instead of handing
      the Report Generator the same paragraph four times.
    * The context is assembled from real ``SearchHit`` objects taken off the
      index. The retriever cannot fabricate or edit a snippet even in
      principle — it only chooses which queries to run.
    """

    hits: dict[str, SearchHit] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)

    def record(self, query: str, hits: list[SearchHit]) -> None:
        self.queries.append(query)
        for hit in hits:
            # Keep the best score a chunk earned across all queries; it is the
            # strongest evidence that the chunk is relevant to something asked.
            current = self.hits.get(hit.chunk.chunk_id)
            if current is None or hit.score > current.score:
                self.hits[hit.chunk.chunk_id] = hit

    def merged_hits(self, limit: int | None = None) -> list[SearchHit]:
        """Deduplicated hits, strongest first."""
        ordered = sorted(self.hits.values(), key=lambda hit: hit.score, reverse=True)
        return ordered[:limit] if limit else ordered


def get_knowledge_base(path: str | Path | None = None) -> KnowledgeBase:
    """Load and cache the BM25 index for ``path``.

    The tool is async so this runs on the event loop rather than in a worker
    thread. That matters: the model issues parallel searches, and threaded tool
    calls would race on this cache and index the corpus more than once.
    """
    resolved = (
        Path(path).resolve() if path is not None else get_settings().knowledge_base_file
    )
    if resolved not in _KB_CACHE:
        kb = KnowledgeBase.from_file(resolved)
        logger.info("indexed %d chunks from %s", len(kb.chunks), resolved)
        _KB_CACHE[resolved] = kb
    return _KB_CACHE[resolved]


@function_tool
async def search_knowledge_base(
    ctx: RunContextWrapper[Any],
    query: str,
    top_k: int | None = None,
) -> str:
    """Search the company knowledge base and return the most relevant snippets.

    Use keywords rather than full sentences. Call this more than once with
    different wording if the first result set does not cover the question.

    Args:
        query: Keywords describing the information needed.
        top_k: How many snippets to return. Defaults to the configured value.

    Returns:
        Labelled snippets, or a NO_MATCH notice when nothing matches.
    """
    settings = get_settings()
    # Clamped: the model is free to ask for more or fewer snippets, but not to
    # pull the whole knowledge base into its context in one call.
    limit = min(top_k or settings.TOP_K, _MAX_TOP_K)
    hits = get_knowledge_base().search(query, top_k=limit)
    logger.info("search %r -> %d hit(s)", query, len(hits))

    if isinstance(ctx.context, RetrievalSession):
        ctx.context.record(query, hits)

    return format_snippets(hits)


def _resolve_model(model_name: str, settings: Settings) -> str | OpenAIChatCompletionsModel:
    """Return whatever the SDK needs to talk to the configured provider.

    For public OpenAI a bare model name is enough. Azure needs an explicit
    client, and must use the Chat Completions surface rather than the Responses
    API that the SDK reaches for by default.
    """
    if settings.provider == "openai":
        set_default_openai_key(settings.OPENAI_API_KEY)
        return model_name

    from openai import AsyncAzureOpenAI

    client = AsyncAzureOpenAI(
        api_key=settings.AZURE_OPENAI_API_KEY,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
    )
    # On Azure the "model" is the deployment name.
    return OpenAIChatCompletionsModel(
        model=settings.AZURE_OPENAI_DEPLOYMENT,
        openai_client=client,
    )


def configure_tracing(settings: Settings | None = None) -> None:
    """Disable SDK tracing unless explicitly opted in.

    The Agents SDK uploads traces to the OpenAI platform by default. Off here
    so knowledge base content and questions stay local without the user having
    to know to turn it off.
    """
    settings = settings or get_settings()
    set_tracing_disabled(not settings.TRACING_ENABLED)


def _reasoning(effort: str, settings: Settings) -> ModelSettings:
    """Reasoning effort, but only on the Responses API.

    Azure is driven through Chat Completions, which does not accept the
    ``reasoning`` parameter, so the setting is dropped there rather than
    risking a 400 the moment the provider is switched.
    """
    if settings.provider != "openai":
        return ModelSettings()
    return ModelSettings(reasoning=Reasoning(effort=effort))


def build_data_retriever(settings: Settings | None = None) -> Agent:
    """Agent 1 — searches, never answers.

    Low reasoning effort: choosing keywords and judging coverage is a shallow
    task, and it is called more often than the reporter.
    """
    settings = settings or get_settings()
    return Agent(
        name="Data Retriever",
        instructions=build_retriever_instructions(get_knowledge_base().outline()),
        model=_resolve_model(settings.RETRIEVER_MODEL, settings),
        model_settings=_reasoning("low", settings),
        tools=[search_knowledge_base],
    )


def build_report_generator(settings: Settings | None = None) -> Agent:
    """Agent 2 — writes, cannot search."""
    settings = settings or get_settings()
    return Agent(
        name="Report Generator",
        instructions=REPORT_GENERATOR_INSTRUCTIONS,
        model=_resolve_model(settings.REPORTER_MODEL, settings),
        tools=[],
    )
