"""Tests for the two-agent orchestration.

The Runner is stubbed, so these assert the *wiring* — which agent sees what, and
where the context actually comes from — without spending tokens. The behaviour
under test is that the retriever chooses queries while the index supplies the
evidence, and that the reporter never sees the retriever's own words.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from agentic_rag import pipeline
from agentic_rag.agents import RetrievalSession
from agentic_rag.prompts import RETRIEVAL_DONE
from agentic_rag.retrieval import Chunk, SearchHit


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def hit(chunk_id: str, text: str, score: float, section: str = "Test Section") -> SearchHit:
    return SearchHit(
        chunk=Chunk(chunk_id=chunk_id, document="KB", section=section, text=text),
        score=score,
    )


@dataclass
class FakeRunResult:
    """One stubbed agent turn.

    ``records`` mimics the searches the real tool would have performed, written
    into the RetrievalSession exactly as ``search_knowledge_base`` does.
    """

    final_output: str
    records: list[tuple[str, list[SearchHit]]] = field(default_factory=list)


class FakeRunner:
    """Records every Runner.run call and replays queued results in order."""

    def __init__(self, results: list[FakeRunResult]) -> None:
        self._results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def run(self, agent, input, **kwargs):  # noqa: A002 - mirrors SDK signature
        self.calls.append({"agent": agent, "input": input, "kwargs": kwargs})
        if not self._results:
            raise AssertionError("FakeRunner ran out of queued results")

        result = self._results.pop(0)
        session = kwargs.get("context")
        if isinstance(session, RetrievalSession):
            for query, hits in result.records:
                session.record(query, hits)
        return result


@pytest.fixture(autouse=True)
def _stub_agent_construction(monkeypatch):
    """Building real Agents needs credentials; the pipeline only needs handles."""
    monkeypatch.setattr(pipeline, "build_data_retriever", lambda *a, **k: "RETRIEVER_AGENT")
    monkeypatch.setattr(pipeline, "build_report_generator", lambda *a, **k: "REPORTER_AGENT")
    monkeypatch.setattr(pipeline, "configure_tracing", lambda *a, **k: None)


@pytest.fixture()
def kb_file(tmp_path):
    path = tmp_path / "kb.txt"
    path.write_text(
        "# KB\n\n## Travel\n\nHotels are capped at 4,500 THB per night.\n",
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------
# RetrievalSession — the deduplication that keeps the reporter's context clean
# --------------------------------------------------------------------------

def test_session_merges_the_same_chunk_found_by_several_queries():
    session = RetrievalSession()
    session.record("query one", [hit("S1", "shared paragraph", 3.0)])
    session.record("query two", [hit("S1", "shared paragraph", 7.0)])

    merged = session.merged_hits()
    assert len(merged) == 1
    assert merged[0].score == 7.0  # best score across queries wins


def test_session_orders_merged_hits_by_score():
    session = RetrievalSession()
    session.record("q", [hit("S1", "weak", 1.0), hit("S2", "strong", 9.0)])
    assert [h.chunk.chunk_id for h in session.merged_hits()] == ["S2", "S1"]


def test_session_limit_keeps_the_strongest_hits():
    session = RetrievalSession()
    session.record(
        "q",
        [hit("S1", "a", 1.0), hit("S2", "b", 5.0), hit("S3", "c", 3.0)],
    )
    assert [h.chunk.chunk_id for h in session.merged_hits(limit=2)] == ["S2", "S3"]


def test_session_tracks_every_query_including_repeats():
    session = RetrievalSession()
    session.record("first", [])
    session.record("second", [])
    assert session.queries == ["first", "second"]


# --------------------------------------------------------------------------
# retrieve()
# --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retrieve_builds_context_from_the_index_not_agent_prose():
    runner = FakeRunner(
        [
            FakeRunResult(
                # The retriever misbehaves and answers the question itself.
                final_output="The hotel cap is 9,999 THB.",
                records=[("hotel cap", [hit("S1", "capped at 4,500 THB", 5.0)])],
            )
        ]
    )
    retrieval = await pipeline.retrieve("hotel cap", runner=runner)

    assert "capped at 4,500 THB" in retrieval.context
    assert "9,999" not in retrieval.context


@pytest.mark.asyncio
async def test_retrieve_deduplicates_overlapping_parallel_searches():
    """The model fans out searches that return the same paragraphs."""
    shared = hit("S1", "one paragraph", 4.0)
    runner = FakeRunner(
        [
            FakeRunResult(
                RETRIEVAL_DONE,
                records=[
                    ("query a", [shared, hit("S2", "another paragraph", 3.0)]),
                    ("query b", [shared]),
                    ("query c", [shared]),
                ],
            )
        ]
    )
    retrieval = await pipeline.retrieve("q", runner=runner)

    assert retrieval.context.count("one paragraph") == 1
    assert "another paragraph" in retrieval.context


@pytest.mark.asyncio
async def test_retrieve_reports_the_queries_the_agent_chose():
    runner = FakeRunner(
        [FakeRunResult(RETRIEVAL_DONE, [("leave accrual", [hit("S1", "x", 1.0)])])]
    )
    retrieval = await pipeline.retrieve("q", runner=runner)
    assert retrieval.searches == ["leave accrual"]


@pytest.mark.asyncio
async def test_retrieve_caps_the_merged_context(monkeypatch):
    from agentic_rag.config import Settings

    settings = Settings(OPENAI_API_KEY="sk-test", MAX_CONTEXT_SNIPPETS=2, _env_file=None)
    runner = FakeRunner(
        [
            FakeRunResult(
                RETRIEVAL_DONE,
                [("q", [hit(f"S{i}", f"para {i}", float(i)) for i in range(1, 6)])],
            )
        ]
    )
    retrieval = await pipeline.retrieve("q", runner=runner, settings=settings)
    assert retrieval.context.count("(section:") == 2


@pytest.mark.asyncio
async def test_retrieve_falls_back_to_direct_search_when_no_tool_was_called(kb_file):
    runner = FakeRunner([FakeRunResult(final_output="I already know this")])
    retrieval = await pipeline.retrieve("hotel cap", runner=runner, kb_path=kb_file)
    assert "4,500 THB" in retrieval.context


@pytest.mark.asyncio
async def test_retrieve_passes_a_session_and_turn_cap_to_the_runner():
    runner = FakeRunner([FakeRunResult(RETRIEVAL_DONE, [("q", [hit("S1", "x", 1.0)])])])
    await pipeline.retrieve("q", runner=runner, max_turns=9)

    kwargs = runner.calls[0]["kwargs"]
    assert kwargs["max_turns"] == 9
    assert isinstance(kwargs["context"], RetrievalSession)


@pytest.mark.asyncio
async def test_retrieve_rejects_a_blank_question():
    with pytest.raises(ValueError):
        await pipeline.retrieve("   ", runner=FakeRunner([]))


# --------------------------------------------------------------------------
# answer()
# --------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_answer_runs_retriever_then_reporter_in_order():
    runner = FakeRunner(
        [
            FakeRunResult(RETRIEVAL_DONE, [("q", [hit("S1", "snippet body", 2.0)])]),
            FakeRunResult("Final polished answer."),
        ]
    )
    result = await pipeline.answer("what is the cap?", runner=runner)

    assert [c["agent"] for c in runner.calls] == ["RETRIEVER_AGENT", "REPORTER_AGENT"]
    assert result.answer == "Final polished answer."
    assert "snippet body" in result.context
    assert result.question == "what is the cap?"


@pytest.mark.asyncio
async def test_answer_gives_reporter_the_question_and_the_context():
    runner = FakeRunner(
        [
            FakeRunResult(RETRIEVAL_DONE, [("q", [hit("S1", "snippet body", 2.0)])]),
            FakeRunResult("answer"),
        ]
    )
    await pipeline.answer("what is the cap?", runner=runner)

    reporter_input = runner.calls[1]["input"]
    assert "what is the cap?" in reporter_input
    assert "snippet body" in reporter_input


@pytest.mark.asyncio
async def test_answer_never_shows_the_reporter_the_retrievers_own_output():
    runner = FakeRunner(
        [
            FakeRunResult(
                "LEAKED ANSWER FROM RETRIEVER",
                [("q", [hit("S1", "snippet body", 2.0)])],
            ),
            FakeRunResult("answer"),
        ]
    )
    await pipeline.answer("q", runner=runner)
    assert "LEAKED" not in runner.calls[1]["input"]


@pytest.mark.asyncio
async def test_reporter_is_given_no_tools():
    """Structural guarantee: stage 2 cannot reach the knowledge base."""
    from agentic_rag.agents import build_report_generator
    from agentic_rag.config import Settings

    settings = Settings(OPENAI_API_KEY="sk-test", _env_file=None)
    assert build_report_generator(settings).tools == []


@pytest.mark.asyncio
async def test_answer_still_calls_the_reporter_on_no_match(kb_file):
    """An empty result set is a real outcome; the reporter reports the gap."""
    runner = FakeRunner(
        [
            FakeRunResult(RETRIEVAL_DONE, [("pets", [])]),
            FakeRunResult("The knowledge base does not cover this."),
        ]
    )
    result = await pipeline.answer("do we allow pets?", runner=runner, kb_path=kb_file)

    assert len(runner.calls) == 2
    assert "NO_MATCH" in result.context
    assert "does not cover" in result.answer
    # A search that found nothing is not the same as no search at all, so no
    # fallback query should have been appended.
    assert result.searches == ["pets"]


@pytest.mark.asyncio
async def test_answer_fails_fast_when_the_knowledge_base_is_missing(tmp_path):
    """No LLM call should be paid for if the corpus cannot be loaded."""
    runner = FakeRunner([])
    with pytest.raises(FileNotFoundError):
        await pipeline.answer("q", runner=runner, kb_path=tmp_path / "absent.txt")
    assert runner.calls == []


@pytest.mark.asyncio
async def test_answer_reports_each_stage_as_it_starts():
    """The CLI spinner needs to name the running stage, so slow is not 'stuck'."""
    runner = FakeRunner(
        [
            FakeRunResult(RETRIEVAL_DONE, [("q", [hit("S1", "x", 1.0)])]),
            FakeRunResult("answer"),
        ]
    )
    stages: list[str] = []
    await pipeline.answer("q", runner=runner, on_stage=stages.append)
    assert stages == ["retrieving", "writing"]


@pytest.mark.asyncio
async def test_answer_records_elapsed_time():
    runner = FakeRunner(
        [
            FakeRunResult(RETRIEVAL_DONE, [("q", [hit("S1", "x", 1.0)])]),
            FakeRunResult("answer"),
        ]
    )
    result = await pipeline.answer("q", runner=runner)
    assert result.elapsed_seconds >= 0
