"""Tests for the BM25 retrieval layer.

These run entirely offline — no LLM, no network — which is the main reason
retrieval is a plain Python module rather than something the agent improvises.
"""
from __future__ import annotations

import pytest

from agentic_rag.retrieval import (
    KnowledgeBase,
    format_snippets,
    load_chunks,
    stem,
    tokenize,
)

SAMPLE_KB = """\
# Test Handbook

## 1. Travel Policy

International flights must be booked in economy class for journeys under
eight hours.

Hotel accommodation is capped at 4,500 THB per night in Southeast Asia.

## 2. Leave Policy

Employees accrue twelve annual leave days per year for the first two years
of continuous service.
"""


@pytest.fixture()
def kb_path(tmp_path):
    path = tmp_path / "kb.txt"
    path.write_text(SAMPLE_KB, encoding="utf-8")
    return path


@pytest.fixture()
def kb(kb_path):
    return KnowledgeBase.from_file(kb_path)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def test_load_chunks_splits_on_blank_lines(kb_path):
    chunks = load_chunks(kb_path)
    assert len(chunks) == 3


def test_load_chunks_attaches_section_headings(kb_path):
    chunks = load_chunks(kb_path)
    assert [c.section for c in chunks] == [
        "1. Travel Policy",
        "1. Travel Policy",
        "2. Leave Policy",
    ]


def test_load_chunks_records_document_title(kb_path):
    chunks = load_chunks(kb_path)
    assert all(c.document == "Test Handbook" for c in chunks)


def test_load_chunks_assigns_stable_sequential_ids(kb_path):
    chunks = load_chunks(kb_path)
    assert [c.chunk_id for c in chunks] == ["S1", "S2", "S3"]


def test_load_chunks_joins_wrapped_lines_into_one_paragraph(kb_path):
    chunks = load_chunks(kb_path)
    assert "\n" not in chunks[0].text
    assert "under eight hours" in chunks[0].text


def test_load_chunks_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "nope.txt")


# --------------------------------------------------------------------------
# Tokenizing
# --------------------------------------------------------------------------

def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Economy Class, under 8 hours!") == [
        "economy",
        "class",
        "under",
        "8",
        "hour",
    ]


def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the policy on the travel")


def test_tokenize_keeps_numbers_with_separators():
    assert "4,500" in tokenize("capped at 4,500 THB")


# --------------------------------------------------------------------------
# Stemming
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("hotels", "hotel"),
        ("hours", "hour"),
        ("policies", "policy"),
        ("capped", "cap"),
        ("submitted", "submit"),
        ("booking", "book"),
        ("class", "class"),      # -ss is never a plural
        ("business", "business"),
        ("gas", "gas"),          # too short to strip safely
        ("called", "call"),      # -ll is not undoubled
        ("leave", "leave"),
        ("4,500", "4,500"),      # numbers pass through untouched
    ],
)
def test_stem_handles_common_inflections(word, expected):
    assert stem(word) == expected


def test_query_wording_need_not_match_corpus_wording(kb):
    # Corpus says "Hotel accommodation is capped at"; user says "hotel cap".
    hits = kb.search("hotel cap")
    assert hits
    assert "Hotel accommodation" in hits[0].chunk.text


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

def test_search_ranks_the_relevant_chunk_first(kb):
    hits = kb.search("how many annual leave days do I get")
    assert hits
    assert "twelve annual leave days" in hits[0].chunk.text


def test_search_finds_hotel_cap_over_flight_chunk(kb):
    hits = kb.search("what is the hotel cap per night")
    assert "Hotel accommodation" in hits[0].chunk.text


def test_search_returns_nothing_when_no_terms_overlap(kb):
    assert kb.search("quantum chromodynamics lattice") == []


def test_search_matches_terms_that_appear_only_in_the_section_heading(kb):
    # "policy" is in the headings but in none of the paragraph bodies.
    assert kb.search("policy")


def test_search_respects_top_k(kb):
    assert len(kb.search("policy", top_k=1)) == 1


def test_search_scores_descend(kb):
    hits = kb.search("leave policy travel")
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_search_handles_empty_query(kb):
    assert kb.search("   ") == []


def test_empty_knowledge_base_returns_no_hits(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("# Title\n", encoding="utf-8")
    assert KnowledgeBase.from_file(path).search("anything") == []


# --------------------------------------------------------------------------
# Snippet formatting — this is the literal payload handed to the reporter,
# so its shape is part of the contract between the two agents.
# --------------------------------------------------------------------------

def test_format_snippets_labels_each_hit_with_id_and_section(kb):
    text = format_snippets(kb.search("annual leave days"))
    assert "[S3]" in text
    assert "2. Leave Policy" in text


def test_format_snippets_includes_the_chunk_body(kb):
    text = format_snippets(kb.search("annual leave days"))
    assert "twelve annual leave days" in text


def test_format_snippets_signals_no_match_explicitly(kb):
    text = format_snippets([])
    assert "NO_MATCH" in text


# --------------------------------------------------------------------------
# Corpus outline — injected into the retriever's instructions so it plans
# queries against the sections that exist
# --------------------------------------------------------------------------

def test_outline_lists_sections_in_document_order_with_counts(kb):
    assert kb.outline() == [("1. Travel Policy", 2), ("2. Leave Policy", 1)]


def test_outline_is_empty_for_an_empty_corpus(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("# Title\n", encoding="utf-8")
    assert KnowledgeBase.from_file(path).outline() == []


def test_retriever_instructions_include_the_section_map(kb):
    from agentic_rag.prompts import build_retriever_instructions

    text = build_retriever_instructions(kb.outline())
    assert "KNOWLEDGE BASE MAP" in text
    assert "1. Travel Policy (2 paragraphs)" in text
    assert "2. Leave Policy (1 paragraph)" in text


def test_retriever_instructions_omit_the_map_when_there_is_nothing_to_show():
    from agentic_rag.prompts import (
        DATA_RETRIEVER_INSTRUCTIONS,
        build_retriever_instructions,
    )

    assert build_retriever_instructions([]) == DATA_RETRIEVER_INSTRUCTIONS
