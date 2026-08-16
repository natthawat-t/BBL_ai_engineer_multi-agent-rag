"""Contract tests for the agent instructions.

The Report Generator has no tools and no code path that can constrain what it
writes, so its prompt is the only thing enforcing synthesis discipline. These
tests pin the rules that were added in response to observed failures, so a later
edit of the prompt cannot quietly drop one of them.

The failure they encode: asked "I stayed in a hotel in Tokyo and took a 300 baht
taxi without a receipt. What can I claim, and how long do I have to file it?"
with the Japan hotel cap present in the context, the reporter answered only the
taxi and the deadline, ignored the hotel, and offered the meals-and-incidentals
per diem as an "alternative" the user "may be covered" by.
"""
from __future__ import annotations

from agentic_rag.prompts import (
    REPORT_GENERATOR_INSTRUCTIONS,
    build_report_request,
)

REPORTER = REPORT_GENERATOR_INSTRUCTIONS.lower()


def test_reporter_must_resolve_every_part_of_a_multi_part_question():
    assert "coverage" in REPORTER
    assert "resolve every ask" in REPORTER
    # Ordering matters: a bullet list that happens to mention each topic is not
    # the same as answering the parts the user actually asked, in order.
    assert "in the order" in REPORTER


def test_reporter_is_told_that_skipping_a_part_is_wrong_not_merely_incomplete():
    assert "skipping an ask" in REPORTER


def test_reporter_must_map_the_users_specific_case_onto_the_documents_category():
    """"Tokyo" has to be connected to a cap the handbook states for "Japan"."""
    assert "name the link" in REPORTER


def test_reporter_is_forbidden_from_hedging():
    assert "no hedging" in REPORTER
    assert "you may be covered" in REPORTER
    assert "you might be able to" in REPORTER


def test_reporter_may_not_stretch_a_rule_beyond_what_it_names():
    """A meals per diem is not an answer about a taxi fare."""
    assert "only what its own text names" in REPORTER
    assert "alternative" in REPORTER


def test_reporter_may_not_volunteer_rules_the_user_never_raised():
    """Answering a hotel + taxi question does not license a meals per diem bullet."""
    assert "never raised" in REPORTER


def test_reporter_may_not_invent_an_either_or_between_unlinked_rules():
    assert "either-or" in REPORTER


def test_reporter_may_not_point_at_its_own_structure():
    assert "supporting detail below" in REPORTER


def test_reporter_may_not_gesture_at_a_figure_instead_of_stating_it():
    """Regression: "subject to the Japan nightly cap" dropped the 7,000 THB."""
    assert "gesture at a figure" in REPORTER


def test_reporter_keeps_the_opening_short_and_the_detail_per_part():
    """The opening must not swallow the detail section on a multi-part question."""
    assert "do not cram the whole answer" in REPORTER
    assert "one item per part of the question" in REPORTER


def test_report_request_repeats_the_coverage_requirement_last():
    request = build_report_request("Can I claim a taxi?", "[S1] some snippet")

    assert "<question>" in request and "Can I claim a taxi?" in request
    assert "<context>" in request and "[S1] some snippet" in request
    # Recency: the closing instruction is the last thing the model reads.
    assert "every part of the question" in request.lower()
