"""Pairwise choice in the core: one record with two options, asked in each form and both orders.

The case (argmining27 area 16, 2026-11-29): to rate fixed scenario pairs
the area wrote its own 102-line stage — forms by template, both letter
orders, one row per call with the raw answer and the fingerprint of the
sent prompt. ``pairwise_choice`` is that stage in the core; ``ab_letter``
reads the letter by experiment 11's rule, the raw answer stays in the row.
"""

import hashlib

import pytest

from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.prompts import registry as prompt_registry
from stagekit.prompts.base import PromptRenderer, PromptTemplate
from stagekit.stages.base import StageContext
from stagekit.utils.registry import LazyRegistry

L_TEXT = "Scenario A: {a}\nScenario B: {b}\nObservation: {observation}\nWhich explains it better? Answer A or B."


# --------------------------------------------------
# Parsers
# --------------------------------------------------

@pytest.mark.parametrize(("answer", "letter"), [
    ("A", "A"), ("B", "B"), ("**B**", "B"), ("A.", "A"), ("  `A`  \n", "A"), ("'B'!", "B"),
    ("a", None), ("A or B", None), ("Answer: A", None), ("", None), ("AB", None),
])
def test_ab_letter_reads_a_letter_only_when_the_whole_answer_is_one(answer, letter):
    from stagekit.parsers.answers import ABLetterParser

    assert ABLetterParser().parse(answer) == {"letter": letter}


@pytest.mark.parametrize(("answer", "parsed"), [
    ("A", {"letter": "A"}), ("**B**", {"letter": "B"}), ("  `A`  \n", {"letter": "A"}),
    ("a", None), ("A or B", None), ("Answer: A", None), ("", None),
])
def test_ab_letter_required_reads_as_ab_letter_and_fails_without_a_letter(answer, parsed):
    """No letter is a parse failure (None), which the retry loop answers with another draw."""
    from stagekit.parsers.answers import ABLetterParser, ABLetterRequiredParser

    assert ABLetterRequiredParser().parse(answer) == parsed
    if parsed is not None:
        assert ABLetterParser().parse(answer) == parsed
    assert ABLetterRequiredParser.cache_id != ABLetterParser.cache_id


def test_ab_letter_and_answer_text_never_repair_the_answer():
    from stagekit.parsers.answers import (
        ABLetterParser,
        ABLetterRequiredParser,
        AnswerTextParser,
    )

    for parser in (ABLetterParser(), ABLetterRequiredParser(), AnswerTextParser()):
        repair = parser.repair_answer('{"pick": "A"', enabled=True)
        assert (repair.text, repair.repaired) == ('{"pick": "A"', False)
    assert AnswerTextParser().parse("  B, because\n") == {"answer": "  B, because\n"}


def test_the_core_registers_its_parsers_and_stages_without_a_topic():
    from stagekit.parsers.registry import PARSER_REGISTRY
    from stagekit.pipeline.registry import STAGE_REGISTRY

    assert {"ab_letter", "ab_letter_required", "answer_text"} <= set(PARSER_REGISTRY.available())
    assert "pairwise_choice" in STAGE_REGISTRY.available()


# --------------------------------------------------
# The stage
# --------------------------------------------------

class _AnsweringModel:
    """Answers each rendered prompt with ANSWER(prompt); records what was sent."""

    def __init__(self, answer, fail_on=None, failure=None):
        self.answer = answer
        self.fail_on = fail_on
        self.failure = failure or LLMCallResult(success=False, error="timeout", error_type="transport")
        self.prompts: list[str] = []

    def run_llm_tasks_with(self, *, template, parser, tasks, desc):
        out = []
        for task in tasks:
            prompt = PromptRenderer.render(template, parser.prepare_fields(dict(task)))
            self.prompts.append(prompt)
            if self.fail_on and self.fail_on in prompt:
                out.append(self.failure)
                continue
            raw = self.answer(prompt)
            out.append(LLMCallResult(value=parser.parse(raw), success=True, raw_response=raw, finish_reason="stop",
                                     attempts=2))
        return out


@pytest.fixture()
def prompts(monkeypatch):
    reg = LazyRegistry("prompt", {})
    reg.register("PROMPT_L")(PromptTemplate(name="PROMPT_L", template_str=L_TEXT,
                                            required_fields=["a", "b", "observation"], placeholder_style="format"))
    reg.register("PROMPT_G")(PromptTemplate(name="PROMPT_G", template_str=L_TEXT.replace("explains", "fits"),
                                            required_fields=["a", "b", "observation"], placeholder_style="format"))
    monkeypatch.setattr(prompt_registry, "PROMPT_REGISTRY", reg)
    return reg


RECORD = {"id": "d1|obs1|c1|n2", "draw": "d1", "observation": "obs1", "c": 1, "notc": 2,
          "c_text": "the street is wet", "notc_text": "the street is dry", "observation_text": "puddles"}

CONFIG = {
    "prompts_by_form": {"l": "PROMPT_L", "g": "PROMPT_G"},
    "parser": "ab_letter",
    "option_fields": ["c_text", "notc_text"],
    "option_id_fields": ["c", "notc"],
    "context_fields": {"observation": "observation_text"},
    "row_id": "{draw}|{observation}|{form}|c{c}|n{notc}|{order}",
    "keep_fields": ["draw", "observation", "c", "notc"],
}


def _run(tmp_path, model, records=(RECORD,), **override):
    from stagekit.stages.pairwise import PairwiseChoiceStage

    stage_cfg = PipelineStageConfig(name="rate", stage_type="pairwise_choice", config_override={**CONFIG, **override})
    ctx = StageContext(cfg=AppConfig(), artifacts={}, stage_cfg=stage_cfg, stage_dir=tmp_path)
    return PairwiseChoiceStage().run(model, list(records), ctx)


def test_each_form_and_both_orders_give_one_row_per_call(tmp_path, prompts):
    """lr puts the first option on A, rl on B; the row says which option the
    letter chose, keeps the raw answer and the sha256 of the prompt sent."""
    model = _AnsweringModel(lambda p: "A")
    result = _run(tmp_path, model)
    rows = result.artifacts["rate.choices"]

    assert [r["id"] for r in rows] == [
        "d1|obs1|l|c1|n2|lr", "d1|obs1|l|c1|n2|rl", "d1|obs1|g|c1|n2|lr", "d1|obs1|g|c1|n2|rl"]
    lr, rl = rows[0], rows[1]
    assert model.prompts[0].startswith("Scenario A: the street is wet\nScenario B: the street is dry\nObservation: puddles")
    assert model.prompts[1].startswith("Scenario A: the street is dry\nScenario B: the street is wet")
    assert {k: lr[k] for k in ("item_id", "form", "order", "first", "second", "answer", "letter", "chosen")} == {
        "item_id": "d1|obs1|c1|n2", "form": "l", "order": "lr", "first": 1, "second": 2,
        "answer": "A", "letter": "A", "chosen": "first"}
    assert (rl["letter"], rl["chosen"]) == ("A", "second")
    assert lr["prompt_sha256"] == hashlib.sha256(model.prompts[0].encode()).hexdigest()
    assert (lr["draw"], lr["c"], lr["finish_reason"], lr["attempts"]) == ("d1", 1, "stop", 2)
    assert result.metrics["count"] == 4


def test_an_unreadable_answer_is_a_row_without_a_choice(tmp_path, prompts):
    rows = _run(tmp_path, _AnsweringModel(lambda p: "Both are plausible.")).artifacts["rate.choices"]
    assert {(r["letter"], r["chosen"]) for r in rows} == {(None, None)}
    assert rows[0]["answer"] == "Both are plausible."


def test_a_lost_call_stops_the_stage(tmp_path, prompts):
    """A call that brought no answer is no unreadable answer."""
    with pytest.raises(RuntimeError, match=r"d1\|obs1\|l\|c1\|n2\|rl: the call is lost to backend errors "
                                           r"\(transport: timeout\) after 0 of 1 answers"):
        _run(tmp_path, _AnsweringModel(lambda p: "A", fail_on="Scenario A: the street is dry"))


def test_with_skip_lost_calls_a_lost_call_is_a_row_and_the_stage_goes_on(tmp_path, prompts):
    """One unreadable answer, then two time limits: the model still owes answers, so the call
    is lost. The row says so and what each attempt brought; it is not counted as unreadable."""
    lost = LLMCallResult(success=False, error="timeout", error_type="timeout", raw_response="Both.",
                         finish_reason="stop", attempts=3, answers_drawn=1, answers_allowed=3, infrastructure_errors=2,
                         attempt_outcomes=("unreadable", "infrastructure", "infrastructure"))
    model = _AnsweringModel(lambda p: "A", fail_on="Scenario A: the street is dry", failure=lost)
    result = _run(tmp_path, model, skip_lost_calls=True)
    rows = result.artifacts["rate.choices"]

    assert len(rows) == 4
    lost_rows = [r for r in rows if r["outcome"] == "lost"]
    assert [r["order"] for r in lost_rows] == ["rl", "rl"]
    assert {k: lost_rows[0][k] for k in ("letter", "chosen", "answer", "attempt_outcomes", "answers_drawn",
                                         "infrastructure_errors", "attempts")} == {
        "letter": None, "chosen": None, "answer": "Both.",
        "attempt_outcomes": ["unreadable", "infrastructure", "infrastructure"],
        "answers_drawn": 1, "infrastructure_errors": 2, "attempts": 3}
    assert (result.metrics["lost"], result.metrics["unreadable"]) == (2, 0)
    assert {r["outcome"] for r in rows if r["order"] == "lr"} == {"answered"}


def test_skip_lost_calls_must_be_a_boolean():
    from stagekit.stages.pairwise import PairwiseChoiceStage

    stage_cfg = PipelineStageConfig(name="rate", stage_type="pairwise_choice",
                                    config_override={**CONFIG, "skip_lost_calls": "yes"})
    errors = PairwiseChoiceStage.check_stage_config(stage_cfg, AppConfig())
    assert any("skip_lost_calls must be true or false" in e for e in errors)


def test_answers_that_never_parsed_are_a_row_without_a_choice(tmp_path, prompts):
    """With a parser that fails without a letter (ab_letter_required) the
    retry loop ends in a parse failure: the row says so, the run goes on."""
    never_parsed = LLMCallResult(success=False, error="no letter", error_type="parse_failure",
                                 raw_response="Both are plausible.", finish_reason="stop", attempts=10,
                                 answers_drawn=10, answers_allowed=10, attempt_outcomes=("unreadable",) * 10)
    model = _AnsweringModel(lambda p: "A", fail_on="Scenario A: the street is dry", failure=never_parsed)
    result = _run(tmp_path, model)
    rows = result.artifacts["rate.choices"]

    assert len(rows) == 4
    unread = [r for r in rows if r["letter"] is None]
    assert [r["order"] for r in unread] == ["rl", "rl"]
    assert {(r["chosen"], r["answer"], r["finish_reason"], r["attempts"]) for r in unread} == {
        (None, "Both are plausible.", "stop", 10)}
    assert {r["outcome"] for r in unread} == {"unreadable"}
    assert (result.metrics["unreadable"], result.metrics["lost"]) == (2, 0)


@pytest.mark.parametrize("error_type", ["transport", "backend_contract", "auth", "TypeError"])
def test_a_call_that_owes_answers_is_lost_also_with_a_raw_answer_at_hand(tmp_path, prompts, error_type):
    """One unreadable answer came, then backend errors ended the call: it is lost, not unreadable."""
    lost = LLMCallResult(success=False, error="boom", error_type=error_type, raw_response="Both.", attempts=3,
                         answers_drawn=1, answers_allowed=3, infrastructure_errors=2,
                         attempt_outcomes=("unreadable", "infrastructure", "infrastructure"))
    with pytest.raises(RuntimeError, match=rf"lost to backend errors \({error_type}: boom\) after 1 of 3 answers"):
        _run(tmp_path, _AnsweringModel(lambda p: "A", fail_on="Scenario A: the street is dry", failure=lost))


def test_a_record_without_a_named_field_is_refused(tmp_path, prompts):
    record = {k: v for k, v in RECORD.items() if k != "observation_text"}
    with pytest.raises(KeyError, match=r"record 'd1\|obs1\|c1\|n2' lacks \['observation_text'\]"):
        _run(tmp_path, _AnsweringModel(lambda p: "A"), records=[record])


def test_two_rows_under_one_id_are_refused(tmp_path, prompts):
    with pytest.raises(ValueError, match=r"row ids are not unique.*d1\|l\|lr"):
        _run(tmp_path, _AnsweringModel(lambda p: "A"), records=[RECORD, {**RECORD, "id": "other"}],
             row_id="{draw}|{form}|{order}")


def test_a_parser_without_a_letter_is_refused(tmp_path, prompts):
    with pytest.raises(ValueError, match=r"parser 'answer_text' .* no 'letter'"):
        _run(tmp_path, _AnsweringModel(lambda p: "A"), parser="answer_text")


@pytest.fixture()
def letter_as_given(monkeypatch):
    """A project's parser with a third answer: registered as ``letter_as_given``, it hands the
    stripped answer on as the letter, so a test decides what the stage is given."""
    from stagekit.parsers import registry as parser_registry
    from stagekit.parsers.answers import ABLetterParser

    class LetterAsGiven(ABLetterParser):
        cache_id = "letter_as_given_test"

        def parse(self, response_str, fields=None):
            return {"letter": response_str.strip()}

    reg = LazyRegistry("parser", dict(parser_registry.PARSER_MODULE_MAP))
    reg.register("letter_as_given")(LetterAsGiven)
    monkeypatch.setattr(parser_registry, "PARSER_REGISTRY", reg)


def test_a_tie_is_its_own_choice_in_both_orders_and_is_counted(tmp_path, prompts, letter_as_given):
    """The third answer names neither option: the same value under lr and rl, never a win of slot B."""
    result = _run(tmp_path, _AnsweringModel(lambda p: "TIE" if "explains" in p else "B"), parser="letter_as_given")
    rows = result.artifacts["rate.choices"]
    assert [(r["form"], r["order"], r["letter"], r["chosen"]) for r in rows] == [
        ("l", "lr", "TIE", "tie"), ("l", "rl", "TIE", "tie"), ("g", "lr", "B", "second"), ("g", "rl", "B", "first")]
    assert {r["outcome"] for r in rows} == {"answered"}
    assert (result.metrics["ties"], result.metrics["unreadable"], result.metrics["count"]) == (2, 0, 4)


def test_without_a_tie_the_count_of_ties_is_zero(tmp_path, prompts):
    assert _run(tmp_path, _AnsweringModel(lambda p: "A")).metrics["ties"] == 0


@pytest.mark.parametrize("letter", ["C", "b", "tie", "EQUAL", ""])
def test_a_letter_that_is_none_of_a_b_tie_is_refused_and_not_counted_as_b(tmp_path, prompts, letter_as_given, letter):
    with pytest.raises(ValueError, match=r"d1\|obs1\|l\|c1\|n2\|lr.*letter_as_given.*none of 'A', 'B', 'TIE'"):
        _run(tmp_path, _AnsweringModel(lambda p: letter), parser="letter_as_given")


def test_the_config_check_names_what_is_missing_or_malformed():
    from stagekit.stages.pairwise import PairwiseChoiceStage

    def errors(**co):
        stage_cfg = PipelineStageConfig(name="rate", stage_type="pairwise_choice", config_override=co)
        return PairwiseChoiceStage.check_stage_config(stage_cfg, AppConfig())

    assert any("requires 'option_fields'" in e for e in errors(prompts_by_form={"l": "PROMPT_L"}, parser="ab_letter"))
    assert any("option_fields must be two record fields" in e
               for e in errors(**{**CONFIG, "option_fields": ["c_text"]}))
    assert any("slots must be two distinct placeholder names" in e for e in errors(**{**CONFIG, "slots": ["a", "a"]}))
    assert any("prompts_by_form must map form names to templates" in e
               for e in errors(**{**CONFIG, "prompts_by_form": ["PROMPT_L"]}))
    assert errors(**CONFIG) == []


def test_an_error_no_retry_can_fix_stops_the_stage_also_with_skip_lost_calls(tmp_path, prompts):
    """A wrong key fails every call the same way; writing each as a lost row would hide it."""
    fatal = LLMCallResult(success=False, error="401 Unauthorized", error_type="auth", attempts=1, answers_allowed=3,
                          infrastructure_errors=1, attempt_outcomes=("infrastructure",), stopped_on_fatal_error=True)
    model = _AnsweringModel(lambda p: "A", fail_on="Scenario A: the street is dry", failure=fatal)
    with pytest.raises(RuntimeError, match="an error no retry can fix .*auth: 401 Unauthorized"):
        _run(tmp_path, model, skip_lost_calls=True)
