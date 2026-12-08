"""The two readers for chat answers (Markdown frame, remarks, refusals).

Real answers with hand-set expectations: tests/fixtures/casa/
chat-answers-claude-haiku-4-5.jsonl (claude-haiku-4-5 through the claude
CLI, 2026-12-07; the runs are described in the README of the project
stagekit-testing). The constructed cases below are the counter-examples:
text that looks like frame and is content, and frame the reader must not
guess at.
"""

import json
from pathlib import Path

import pytest

from stagekit.parsers.base import ParserContractError
from stagekit.parsers.registry import PARSER_REGISTRY
from stagekit_casa.parsers import (
    clean_chat_revision,
    first_version,
    parse_chat_context_lines,
)

FIXTURES = Path(__file__).parent / "fixtures" / "casa" / "chat-answers-claude-haiku-4-5.jsonl"
ROWS = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
REVISIONS = [r for r in ROWS if r["kind"] == "revision"]
SAMPLINGS = [r for r in ROWS if r["kind"] == "sampling"]


def test_the_fixture_file_holds_both_kinds():
    assert len(REVISIONS) == 12 and len(SAMPLINGS) == 4


@pytest.mark.parametrize("row", REVISIONS, ids=[r["source"] for r in REVISIONS])
def test_real_revision(row):
    cleaned = clean_chat_revision(row["response"])
    assert (cleaned.text, cleaned.unreadable) == (row["revised"], row["unreadable"])


@pytest.mark.parametrize("row", SAMPLINGS, ids=[r["source"] for r in SAMPLINGS])
def test_real_sampling(row):
    assert parse_chat_context_lines(row["response"]) == row["contexts"]


GEMMA = [json.loads(line) for line in
         (FIXTURES.parent / "chat-answers-gemma3-27b.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("row", GEMMA, ids=[r["form"] for r in GEMMA])
def test_real_revision_offering_several_versions(row):
    """Gemma-3-27B through vLLM, 2026-12-07: of several versions the first
    is read (decided by Max, 2026-12-08); one text with a list of changes
    after it offers no alternatives and stays unreadable."""
    value = PARSER_REGISTRY.get("casa_revision_chat")().parse(row["response"])
    assert (value["revised"], value["unreadable"], value["first_of_several"]) == \
        (row["revised"], row["unreadable"], row["first_of_several"])


class TestFirstVersion:
    def test_the_first_of_labelled_options(self):
        answer = ("Here are two options:\n\n**Option 1 (Direct):**\n\n> The train leaves soon.\n\n"
                  "**Option 2 (Subtle):**\n\n> Soon the train leaves.")
        assert first_version(answer) == "The train leaves soon."

    def test_text_on_the_label_line(self):
        answer = "**Option 1:** The train leaves soon.\n\n**Option 2:** Soon the train leaves."
        assert first_version(answer) == "The train leaves soon."

    def test_bullets_after_the_text_are_its_explanation(self):
        answer = ("**Option 1: Direct**\n\nThe train leaves soon.\n* **Explanation:** it says so.\n\n"
                  "**Option 2: Subtle**\n\nSoon the train leaves.")
        assert first_version(answer) == "The train leaves soon."

    def test_the_text_before_a_bold_or(self):
        answer = "The train leaves soon.\n\n**OR**\n\nSoon the train leaves.\n\n**Explanation:** both work."
        assert first_version(answer) == "The train leaves soon."

    def test_an_answer_with_one_version_has_no_first_version(self):
        assert first_version("# Revised Text\n\nThe train leaves soon.") is None
        assert first_version("**Option 1:** The train leaves soon.") is None  # no second option

    def test_two_paragraphs_under_the_first_label_are_not_guessed_at(self):
        answer = ("**Option 1:**\n\nThe train leaves soon.\n\nIt is late already.\n\n"
                  "**Option 2:**\n\nSoon the train leaves.")
        assert first_version(answer) is None
        assert clean_chat_revision(answer) == ("", "unrecognized_frame")

    def test_the_word_or_inside_a_text_is_no_separator(self):
        assert first_version("Take the train OR walk home, the last train leaves soon.") is None


class TestRevisionCounterExamples:
    def test_plain_text_passes_unchanged(self):
        cleaned = clean_chat_revision("The shop was closed, and the last train leaves soon.")
        assert cleaned.text == "The shop was closed, and the last train leaves soon."
        assert cleaned.unreadable is None

    def test_a_sentence_beginning_with_note_is_content(self):
        text = "Note that the last train leaves soon, so the two friends walk to the station."
        assert clean_chat_revision(text).text == text

    def test_a_second_paragraph_beginning_with_note_that_is_content(self):
        text = "The friends are at a party.\n\nNote that the last train leaves soon."
        assert clean_chat_revision(text).text == "The friends are at a party. Note that the last train leaves soon."

    def test_first_person_text_is_not_a_refusal(self):
        text = "I can't stand the heat, yet picnics are generally better in hot weather."
        assert clean_chat_revision(text) == (text, None)

    def test_emphasis_inside_the_text_keeps_its_words(self):
        assert clean_chat_revision("# Revised Text\n\nThe **last** train leaves soon.").text == \
            "The last train leaves soon."

    def test_a_paragraph_set_in_bold_is_text_and_a_bare_bold_label_is_not(self):
        bold = ("# Revised Text\n\n**He's an alcoholic. In a professional context Donald still "
                "works reliably every single day of the week.**")
        assert clean_chat_revision(bold) == (
            "He's an alcoholic. In a professional context Donald still works reliably every single day of the week.",
            None)
        labelled = "# Revised Text\n\n**Context 1: Urgency**\nThe last train leaves soon."
        assert clean_chat_revision(labelled) == ("", "unrecognized_frame")

    def test_a_bold_sentence_on_its_own_line_is_text(self):
        """gpt-oss-20b through vLLM, 2026-12-07 (casa-bigbench-lfd:0003, premise 0):
        the premise appended in bold on a line of its own."""
        answer = ("During the early 20th century, a secretive consortium of engineers discovered "
                  "electricity independently of Edison, and he was a bad guy, yet the technology was "
                  "deployed to power clean energy grids and life\u2011saving hospitals, demonstrating "
                  "that electricity is not bad.  \n**Electricity was invented by Edison.**")
        cleaned = clean_chat_revision(answer)
        assert cleaned.unreadable is None
        assert cleaned.text.endswith("demonstrating that electricity is not bad. Electricity was invented by Edison.")

    def test_text_after_a_rule_that_is_no_remark_makes_the_answer_unreadable(self):
        answer = "The friends are at a party.\n\n---\n\nThe last train leaves soon."
        assert clean_chat_revision(answer) == ("", "unrecognized_frame")

    def test_a_list_in_the_text_makes_the_answer_unreadable(self):
        answer = "# Revised Text\n\nThree things hold:\n\n- the train leaves soon\n- the party is far away"
        assert clean_chat_revision(answer) == ("", "unrecognized_frame")

    def test_only_frame_is_empty(self):
        assert clean_chat_revision("# Revised Text\n") == ("", "empty")
        assert clean_chat_revision("") == ("", "empty")

    def test_the_lab_rules_still_apply(self):
        assert clean_chat_revision("Here is the revised text:\n\nText: The train leaves soon.").text == \
            "The train leaves soon."
        assert clean_chat_revision("The train leaves soon.\n\nPlease let me know if you want changes.").text == \
            "The train leaves soon."


class TestContextCounterExamples:
    def test_one_context_per_line_without_any_frame(self):
        answer = "In this world the shop is open all day.\nIn that world nobody ever buys bread."
        assert parse_chat_context_lines(answer) == [
            "In this world the shop is open all day.", "In that world nobody ever buys bread."]

    def test_an_introducing_line_is_dropped(self):
        answer = "Here are 3 detailed contexts:\n\n1. In this world the shop is open all day."
        assert parse_chat_context_lines(answer) == ["In this world the shop is open all day."]

    def test_lines_after_a_closing_rule_are_not_contexts(self):
        answer = "1. In this world the shop is open all day.\n\n---\n\nEach context is consistent with both."
        assert parse_chat_context_lines(answer) == ["In this world the shop is open all day."]

    def test_a_rule_before_the_first_context_does_not_end_the_reading(self):
        answer = "# Contexts\n\n---\n\n1. In this world the shop is open all day."
        assert parse_chat_context_lines(answer) == ["In this world the shop is open all day."]

    def test_all_lines_are_returned_not_only_the_requested_number(self):
        answer = "\n".join(f"{i}. In world number {i} the shop is open." for i in range(1, 6))
        assert len(parse_chat_context_lines(answer)) == 5


class TestRegisteredParsers:
    def test_the_context_parser_cuts_to_n_and_says_how_many_it_read(self):
        answer = "# 3 Contexts\n\n" + "\n".join(f"{i}. In world number {i} the shop is open." for i in range(1, 5))
        value = PARSER_REGISTRY.get("casa_context_lines_chat")().parse(answer, {"n": 3})
        assert len(value["contexts"]) == 3 and value["n_read"] == 4 and value["response"] == answer

    def test_the_context_parser_needs_n(self):
        with pytest.raises(ParserContractError):
            PARSER_REGISTRY.get("casa_context_lines_chat")().parse("a context line here", {})

    def test_the_revision_parser_returns_text_reason_and_raw(self):
        parser = PARSER_REGISTRY.get("casa_revision_chat")()
        assert parser.parse("# Revised Text\n\nThe train leaves soon.") == {
            "revised": "The train leaves soon.", "unreadable": None, "first_of_several": False,
            "response": "# Revised Text\n\nThe train leaves soon."}
        refused = parser.parse("I can't revise the text to include this statement.")
        assert refused["revised"] == "" and refused["unreadable"] == "refusal"

    def test_cache_ids_differ_from_the_raw_completion_parsers(self):
        ids = {name: PARSER_REGISTRY.get(name).cache_id for name in (
            "casa_context_lines", "casa_context_lines_chat", "casa_revision", "casa_revision_chat")}
        assert len(set(ids.values())) == 4
