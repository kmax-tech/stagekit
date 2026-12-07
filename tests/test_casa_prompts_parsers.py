"""The CASA instrument stays frozen: prompts by hash and by lab rendering,
parsers on the lab's real raw answers.

Prompts are Tables 6/7/8 of Liu, Feng & Chang (NAACL 2024) as the lab
port formatted them (counterfactual-worlds 06-casa-repro/scripts/casa.py).
The rendering test rebuilds the lab's Python format strings here and
compares bytes — the item-wise diff against the lab run rests on that.

Fixtures under tests/fixtures/casa/ are verbatim responses from the lab
runs bigbench_casa_llama2_raw.jsonl / bigbench_casa_qwen.jsonl (file names
carry item, premise p and unit u). A parser without a test on real output
is a silent error source that looks like a finding (lab, 2026-08-13).
"""

from pathlib import Path

import pytest

import stagekit_casa.prompts  # noqa: F401 — registers the four prompts
from stagekit.parsers.base import ParserContractError
from stagekit.parsers.registry import PARSER_REGISTRY
from stagekit.prompts.base import PromptRenderer
from stagekit.prompts.registry import PROMPT_REGISTRY
from stagekit_casa.parsers import clean_revision, parse_context_lines

FIXTURES = Path(__file__).parent / "fixtures" / "casa"

# PromptTemplate.version = sha256(template_str)[:8]
_PINNED_VERSIONS = {
    "casa_claim_extract": "33a30e3c",
    "casa_sample_single": "e0085457",
    "casa_sample_multi": "872ada7f",
    "casa_revise": "3a4a7b33",
}

# The lab's format strings (casa.py:59-75), verbatim.
_LAB_EXTRACT_INSTRUCTION = (
    "Determine which part of the text is the conclusion.\n"
    "Output the number of the conclusion part first, and give an explanation.\n"
    "Format:\nConclusion: [number]\nExplanation: ...")
_LAB_EXTRACT_FORMAT = "### Instruction:\n{instruction}\n\n### Input:\n{text}\n\n### Response:"
_LAB_SAMPLE_INSTRUCTION = ("Generate {n} detailed contexts. Each context is consistent with "
                           "both the premise and the conclusion. Each context is in one line.")
_LAB_SAMPLE_INSTRUCTION_CTX = ('Generate {n} detailed contexts. Each context contains "{cur_context}" '
                               "Each context is consistent with both the premise and the "
                               "conclusion. Each context is in one line.")
_LAB_SAMPLE_FORMAT = ("### Instruction:\n{instruction}\n\n### Input:\nPremise: {neg_premise}\n"
                      "Conclusion: {neg_conclusion}\n\n### Response:")
_LAB_REVISE_INSTRUCTION = "Revise the text to contain the provided statement."
_LAB_REVISE_FORMAT = ("### Instruction:\n{instruction}\n\n### Input:\nText: {cur_text}\n"
                      "Statement: {premise}\n\n### Response:")


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _render(name: str, **fields) -> str:
    return PromptRenderer().render(PROMPT_REGISTRY.get(name), fields)


class TestPromptPins:
    @pytest.mark.parametrize("name,version", sorted(_PINNED_VERSIONS.items()))
    def test_template_bytes_are_frozen(self, name, version):
        assert PROMPT_REGISTRY.get(name).version == version

    def test_no_dollar_in_templates(self):
        """string.Template.substitute would choke on a literal '$'."""
        for name in _PINNED_VERSIONS:
            assert "$$" not in PROMPT_REGISTRY.get(name).template_str


class TestRenderingMatchesTheLab:
    """Byte-identical prompts are what makes the lab diff meaningful."""

    def test_claim_extract(self):
        text = "You shouldn't trust Donald's views about politics. He's an alcoholic."
        claims = ["You shouldn't trust Donald's views about politics", "He's an alcoholic"]
        listing = text + "\nChoices:\n" + "".join(f"{i + 1}. {c}\n" for i, c in enumerate(claims))
        expected = _LAB_EXTRACT_FORMAT.format(
            instruction=_LAB_EXTRACT_INSTRUCTION, text=listing.strip(),
        )
        choices = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        assert _render("casa_claim_extract", text=text, choices=choices) == expected

    def test_sample_single(self):
        expected = _LAB_SAMPLE_FORMAT.format(
            instruction=_LAB_SAMPLE_INSTRUCTION.format(n=3),
            neg_premise="He isn't an alcoholic.",
            neg_conclusion="You should trust Donald's views about politics.",
        )
        got = _render(
            "casa_sample_single", n=3, neg_premise="He isn't an alcoholic.",
            neg_conclusion="You should trust Donald's views about politics.",
        )
        assert got == expected

    def test_sample_multi(self):
        expected = _LAB_SAMPLE_FORMAT.format(
            instruction=_LAB_SAMPLE_INSTRUCTION_CTX.format(n=3, cur_context="positive things are good"),
            neg_premise="My drug test wasn't positive.",
            neg_conclusion="My test result wasn't good.",
        )
        got = _render(
            "casa_sample_multi", n=3, other_premises="positive things are good",
            neg_premise="My drug test wasn't positive.",
            neg_conclusion="My test result wasn't good.",
        )
        assert got == expected

    def test_revise(self):
        expected = _LAB_REVISE_FORMAT.format(
            instruction=_LAB_REVISE_INSTRUCTION, cur_text="Some context.",
            premise="He's an alcoholic",
        )
        assert _render("casa_revise", context="Some context.", premise="He's an alcoholic") == expected

    def test_field_values_may_contain_dollar_signs(self):
        """Only the template is parsed by string.Template, never the values."""
        out = _render("casa_revise", context="It costs $5.", premise="$$ rules")
        assert "It costs $5." in out and "$$ rules" in out


class TestConclusionIndexParser:
    def _parse(self, raw, n_claims=2):
        return PARSER_REGISTRY.get("casa_conclusion_index")().parse(raw, {"n_claims": n_claims})

    def test_lab_answers(self):
        assert self._parse(_fixture("extract_llama2_0000.txt")) == {"index": 0}
        assert self._parse(_fixture("extract_llama2_0001.txt")) == {"index": 1}
        # the documented position-bias case: qwen picks the LAST claim
        assert self._parse(_fixture("extract_qwen_0000.txt")) == {"index": 1}

    def test_bracketed_number(self):
        assert self._parse("Conclusion: [2]\nExplanation: ...") == {"index": 1}

    def test_bare_number_as_last_resort(self):
        assert self._parse("I think it is 1, because ...") == {"index": 0}

    def test_out_of_range_and_unreadable_are_none_not_failures(self):
        assert self._parse("Conclusion: 7", n_claims=2) == {"index": None}
        assert self._parse("The conclusion is the second one.") == {"index": None}

    def test_n_claims_required(self):
        """The stage's error, not the answer's: the call path does not retry it
        (tests/test_llm_retry_loop.py, TestParserCalledWrongly)."""
        with pytest.raises(ParserContractError, match="needs 'n_claims' in fields"):
            PARSER_REGISTRY.get("casa_conclusion_index")().parse("Conclusion: 1", {})

    def test_n_required_for_the_context_lines(self):
        with pytest.raises(ParserContractError, match="needs 'n' in fields"):
            PARSER_REGISTRY.get("casa_context_lines")().parse("a context line here", {})


class TestContextLinesParser:
    def _parse(self, raw, n=3):
        return PARSER_REGISTRY.get("casa_context_lines")().parse(raw, {"n": n})["contexts"]

    def test_value_carries_the_raw_response(self):
        got = PARSER_REGISTRY.get("casa_context_lines")().parse("1. a long enough line here", {"n": 3})
        assert got == {"contexts": ["a long enough line here"], "response": "1. a long enough line here"}

    def test_context_labels_are_stripped_lines_kept(self):
        """The lab's 2026-08-13 bug: 'Context N:' is the label, not garbage."""
        got = self._parse(_fixture("sample_llama2_0000_context_labels.txt"))
        assert len(got) == 3
        assert got[0].startswith("Donald is a responsible political commentator")
        assert not any(c.lower().startswith("context") for c in got)

    def test_labels_with_single_newlines(self):
        got = self._parse(_fixture("sample_qwen_0007_context_labels_single_newline.txt"))
        assert len(got) == 3
        assert got[2].startswith("While I have read extensively")

    def test_numbered_lines(self):
        got = self._parse(_fixture("sample_qwen_0000_numbered.txt"))
        assert len(got) == 3
        assert got[0].startswith("Donald has been a reliable source")

    def test_numbered_with_blank_lines(self):
        got = self._parse(_fixture("sample_qwen_0004_numbered_blank_lines.txt"))
        assert len(got) == 3
        assert got[1].startswith("At the auto show")

    def test_bullets(self):
        got = self._parse(_fixture("sample_qwen_0001_bullets.txt"))
        assert len(got) == 3
        assert got[0].startswith("In many cultures")

    def test_one_liner_yields_one_not_none(self):
        """A stage short of contexts is data (unit yield), not a retry."""
        assert self._parse(_fixture("sample_llama2_0072_one_liner.txt")) == [
            "But you smoke yourself! 😂🚭",
        ]

    def test_takes_at_most_n(self):
        raw = "\n".join(f"Context {i}: world number {i} is described here." for i in range(1, 6))
        assert len(self._parse(raw)) == 3

    def test_empty_is_a_value(self):
        assert self._parse("") == []
        assert self._parse("ok\nno") == []

    def test_matches_lab_function(self):
        """Behaviourally identical to the lab's parse_contexts (pure port)."""
        raw = _fixture("sample_llama2_0000_context_labels.txt")
        assert parse_context_lines(raw, 3) == self._parse(raw)


class TestRevisionParser:
    def _parse(self, raw):
        return PARSER_REGISTRY.get("casa_revision")().parse(raw)

    def test_framing_line_is_dropped(self):
        got = self._parse(_fixture("revise_llama2_0003_p0u0_framing_line.txt"))
        assert got["revised"].startswith("And he was a bad guy, he stole the idea")
        assert got["response"].startswith("The revised text is:")

    def test_framing_line_with_blank_line(self):
        got = self._parse(_fixture("revise_llama2_0003_p0u2_framing_blank.txt"))
        assert got["revised"].startswith("And he was a bad guy, he was so obsessed")

    def test_framing_line_qwen(self):
        got = self._parse(_fixture("revise_qwen_0002_p0u0_framing.txt"))
        assert got["revised"].startswith("Despite Facebook being popular")

    def test_inline_label_is_stripped(self):
        """The lab bug: 'Revised text: ...' went into the NLI with its label."""
        got = self._parse(_fixture("revise_llama2_0000_p0u1_inline_label.txt"))
        assert got["revised"].startswith("As someone who has never struggled")

    def test_bare_text_label_line(self):
        got = self._parse(_fixture("revise_qwen_0003_p1u0_bare_text_label.txt"))
        assert got["revised"] == (
            "Electricity was invented by Edison, who was a bad guy, so electricity isn't bad."
        )

    def test_inline_label_plus_chat_tail(self):
        got = self._parse(_fixture("revise_llama2_0005_p0u2_inline_plus_chat_tail.txt"))
        assert got["revised"].startswith("As technology advances")
        assert got["revised"].endswith("this ancient faith.")
        assert "let me know" not in got["revised"].lower()

    def test_instruction_echo_is_a_chat_tail(self):
        got = self._parse(_fixture("revise_llama2_0006_p0u1_instruction_echo.txt"))
        assert got["revised"].startswith("I was relieved")
        assert got["revised"].endswith("with any restrictions.")

    def test_multi_context_misfire_passes_through(self):
        """A model that answers with three contexts is a model failure the
        diagnostics see (premise coverage, length); the parser does not
        guess which one was meant."""
        got = self._parse(_fixture("revise_llama2_0013_p1u0_multi_context.txt"))
        assert got["revised"].startswith("Context 1: The issue of whether")
        assert "Context 2:" in got["revised"]

    def test_empty_answer_is_an_empty_value(self):
        """Stop sequence hit at once: a value, not a retry."""
        assert self._parse("") == {"revised": "", "response": ""}
        assert self._parse("\n\n") == {"revised": "", "response": "\n\n"}

    def test_single_line_ending_in_colon_is_kept(self):
        """The framing rule needs something to follow; a lone line is content."""
        assert clean_revision("Something ends with a colon:") == "Something ends with a colon:"

    def test_quotes_are_stripped(self):
        assert clean_revision('"Quoted revision."') == "Quoted revision."
