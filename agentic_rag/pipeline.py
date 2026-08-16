"""Sequential orchestration of the two agents.

    question -> Data Retriever -> raw context -> Report Generator -> answer

This is a deterministic chain rather than a handoff or supervisor pattern, and
that is a deliberate choice. With a handoff, the retriever's model decides when
to pass control, which means it can equally decide to answer the question
itself — exactly the behaviour the design forbids. A supervisor adds a third LLM
call to route between two fixed steps. Chaining two runs makes the separation
structural: the retriever's prose has no path to the user, and the reporter has
no path to the knowledge base.

The context handed onward is built from the snippets the tool actually returned,
collected in a ``RetrievalSession``. The agent controls query strategy; it does
not get to author the evidence.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agents import Runner

from agentic_rag.agents import (
    RetrievalSession,
    build_data_retriever,
    build_report_generator,
    configure_tracing,
    get_knowledge_base,
)
from agentic_rag.config import Settings, get_settings
from agentic_rag.prompts import build_report_request
from agentic_rag.retrieval import format_snippets

logger = logging.getLogger(__name__)


class RunnerLike(Protocol):
    """The slice of the SDK Runner this module depends on."""

    async def run(self, agent: Any, input: str, **kwargs: Any) -> Any: ...


class _DefaultRunner:
    """Adapts ``Runner``'s classmethod API to the instance protocol above."""

    async def run(self, agent: Any, input: str, **kwargs: Any) -> Any:  # noqa: A002
        return await Runner.run(agent, input, **kwargs)


@dataclass
class Retrieval:
    """Stage 1 output: the context block plus the queries that produced it."""

    context: str
    searches: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Everything a caller needs, including the intermediate context.

    Exposing ``context`` and ``searches`` is what makes the two-stage flow
    inspectable from the CLI, which matters for showing that retrieval and
    generation really are separate steps.
    """

    question: str
    context: str
    answer: str
    searches: list[str]
    elapsed_seconds: float


async def retrieve(
    question: str,
    *,
    runner: RunnerLike | None = None,
    settings: Settings | None = None,
    kb_path: str | Path | None = None,
    max_turns: int | None = None,
) -> Retrieval:
    """Stage 1. Gather raw context for ``question``.

    The returned context comes from the session the tool wrote into, never from
    the retriever's own message. If the retriever somehow finishes without
    searching, fall back to a direct BM25 call so the pipeline degrades to plain
    RAG rather than producing an empty context.
    """
    if not question.strip():
        raise ValueError("question must not be empty")

    settings = settings or get_settings()
    runner = runner or _DefaultRunner()
    configure_tracing(settings)

    # Index up front. A missing or unreadable knowledge base should fail before
    # an LLM call is paid for, not from inside the first tool invocation.
    kb = get_knowledge_base(kb_path) if kb_path else get_knowledge_base()

    session = RetrievalSession()
    await runner.run(
        build_data_retriever(settings),
        question.strip(),
        context=session,
        max_turns=max_turns or settings.MAX_RETRIEVAL_TURNS,
    )

    # Keyed on whether a search happened at all, not on whether it found
    # something. "Searched and found nothing" is a legitimate result and must
    # reach the reporter as NO_MATCH rather than triggering a redundant retry.
    if session.queries:
        hits = session.merged_hits(limit=settings.MAX_CONTEXT_SNIPPETS)
        logger.info(
            "%d search(es) -> %d unique chunk(s), %d kept",
            len(session.queries),
            len(session.hits),
            len(hits),
        )
        return Retrieval(context=format_snippets(hits), searches=list(session.queries))

    logger.warning("retriever made no tool call; falling back to a direct search")
    hits = kb.search(question, top_k=settings.TOP_K)
    return Retrieval(context=format_snippets(hits), searches=[question.strip()])


async def generate_report(
    question: str,
    context: str,
    *,
    runner: RunnerLike | None = None,
    settings: Settings | None = None,
) -> str:
    """Stage 2. Turn raw context into the user-facing answer.

    Receives exactly two things. There is no tool, no knowledge base handle,
    and no view of stage 1's conversation.
    """
    settings = settings or get_settings()
    runner = runner or _DefaultRunner()

    result = await runner.run(
        build_report_generator(settings),
        build_report_request(question, context),
    )
    return str(result.final_output).strip()


async def answer(
    question: str,
    *,
    runner: RunnerLike | None = None,
    settings: Settings | None = None,
    kb_path: str | Path | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run both stages and return the answer plus the context behind it.

    ``on_stage`` is called with ``"retrieving"`` and then ``"writing"``. Both
    stages are reasoning model calls that can each take ten seconds or more with
    nothing on screen, which is indistinguishable from a hang; the callback lets
    a caller show which one is in flight.
    """
    started = time.perf_counter()

    if on_stage:
        on_stage("retrieving")
    retrieval = await retrieve(
        question, runner=runner, settings=settings, kb_path=kb_path
    )

    if on_stage:
        on_stage("writing")
    final = await generate_report(
        question, retrieval.context, runner=runner, settings=settings
    )

    return PipelineResult(
        question=question.strip(),
        context=retrieval.context,
        answer=final,
        searches=retrieval.searches,
        elapsed_seconds=time.perf_counter() - started,
    )
