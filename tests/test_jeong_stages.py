"""The query chain after Jeong et al. (2025): what each stage sends, keeps and skips."""

from pathlib import Path

import pytest

import stagekit_jeong.parsers
import stagekit_jeong.prompts  # noqa: F401  registers the prompts
from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.parsers.registry import get_parser
from stagekit.prompts.base import PromptRenderer
from stagekit.prompts.registry import get_prompt
from stagekit.stages.base import StageContext
from stagekit_jeong.stages import JeongAugmentStage, JeongClassifyStage, JeongQueryStage

RECORDS = [
    {"id": "a1", "background": "A visitor asked people in England about cheese.",
     "premises": ["All ten she met liked cheese."], "claim": "The English like cheese."},
    {"id": "a2", "background": "", "premises": ["It rained.", "The street has no roof."],
     "claim": "The street is wet."},
    {"id": "a3", "background": "", "premises": [], "claim": "Nothing supports this."},
]
FIELDS = {"premises_field": "premises", "claim_field": "claim"}


class _FakeModel:
    """Answers each task with *answer(template name, task)*; None is a failed call. Keeps what it was sent."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def run_llm_tasks_with(self, *, template, parser, tasks, desc):
        self.calls.append((template.name, type(parser).__name__, [dict(t) for t in tasks]))
        out = []
        for task in tasks:
            value = self.answer(template.name, task)
            if value is None:
                out.append(LLMCallResult(value=None, success=False, error="boom", error_type="timeout", attempts=3,
                    answers_drawn=1, answers_allowed=3, infrastructure_errors=2,
                    attempt_outcomes=("unreadable", "infrastructure", "infrastructure")))
            else:
                out.append(LLMCallResult(value=value, success=True))
        return out


def _ctx(name, tmp_path, *, artifacts=None, depends_on=None, **override):
    cfg = AppConfig()
    cfg.meta.experiment_name = "jeong-test"
    cfg.data.data_name = "jeong-test"
    return StageContext(
        cfg=cfg, artifacts=artifacts or {},
        stage_cfg=PipelineStageConfig(name=name, stage_type=name, config_override=override,
                                      depends_on=depends_on or []),
        stage_dir=Path(tmp_path),
    )


def _augment(model, tmp_path, records=RECORDS, **override):
    ctx = _ctx("jeong_augment", tmp_path, **{"variant": "cg", **FIELDS, **override})
    return JeongAugmentStage().run(model, records, ctx)


AUGMENTATIONS = [
    {"id": "a1", "claim": "C one.", "premises": "P one.", "variant": "cg", "augmentation": "against one"},
    {"id": "a2", "claim": "C two.", "premises": "P two.", "variant": "cg", "augmentation": "against two"},
]
QUERIES = [
    {"id": "a1", "claim": "C one.", "premises": "P one.", "variant": "cg", "query": "Does one hold?"},
    {"id": "a2", "claim": "C two.", "premises": "P two.", "variant": "cg", "query": "Does two hold?"},
]


class TestAugment:
    def test_each_variant_sends_its_own_prompt_and_reads_with_its_own_parser(self, tmp_path):
        for variant, prompt, parser in (("cg", "jeong_cg_augment", "CounterargumentParser"),
                                        ("ex", "jeong_ex_augment", "ExplanationParser")):
            model = _FakeModel(lambda name, task: {"augmentation": f"about {task['claim']}"})
            result = _augment(model, tmp_path, variant=variant)
            assert [(name, parser_name) for name, parser_name, _ in model.calls] == [(prompt, parser)]
            assert {e["variant"] for e in result.artifacts["jeong_augment.augmentations"]} == {variant}

    def test_premises_are_joined_and_a_record_without_premise_is_a_skip(self, tmp_path):
        model = _FakeModel(lambda name, task: {"augmentation": "x"})
        result = _augment(model, tmp_path)
        tasks = model.calls[0][2]
        assert [(t["item_id"], t["premises"]) for t in tasks] == [
            ("a1", "All ten she met liked cheese."),
            ("a2", "It rained. The street has no roof."),
        ]
        assert result.artifacts["jeong_augment.skipped"] == [{"id": "a3", "reason": "no_premise"}]
        assert result.metrics["count"] == 2 and result.metrics["n_input"] == 3
        assert result.metrics["n_with_background"] == 0

    def test_a_background_stands_before_the_premises_and_is_carried_on(self, tmp_path):
        model = _FakeModel(lambda name, task: {"augmentation": "x"})
        result = _augment(model, tmp_path, background_field="background")
        shown = {e["id"]: e["premises"] for e in result.artifacts["jeong_augment.augmentations"]}
        assert shown == {
            "a1": "A visitor asked people in England about cheese. All ten she met liked cheese.",
            "a2": "It rained. The street has no roof.",   # an empty background adds nothing
        }
        assert result.metrics["n_with_background"] == 1

    def test_a_failed_call_is_a_skip_that_says_why(self, tmp_path):
        model = _FakeModel(lambda name, task: None if task["item_id"] == "a1" else {"augmentation": "x"})
        result = _augment(model, tmp_path)
        assert {"id": "a1", "reason": "llm_failed",
                "outcome": "lost", "attempt_outcomes": ["unreadable", "infrastructure", "infrastructure"],
                "answers_drawn": 1, "infrastructure_errors": 2, "error_type": "timeout", "error": "boom"} in \
            result.artifacts["jeong_augment.skipped"]
        assert [e["id"] for e in result.artifacts["jeong_augment.augmentations"]] == ["a2"]
        assert result.metrics["skipped_by_reason"] == {"no_premise": 1, "llm_failed": 1}

    def test_losing_every_record_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="every record was skipped"):
            _augment(_FakeModel(lambda name, task: None), tmp_path)

    def test_a_record_without_a_configured_field_raises(self, tmp_path):
        with pytest.raises(ValueError, match="no field 'claim'"):
            _augment(_FakeModel(lambda name, task: {"augmentation": "x"}), tmp_path,
                     records=[{"id": "b1", "premises": ["p"]}])

    def test_the_check_refuses_an_unknown_variant_and_names_only_the_variants_instrument(self):
        cfg = PipelineStageConfig(name="jeong_augment", stage_type="jeong_augment",
                                  config_override={"variant": "go", **FIELDS})
        assert any("variant must be one of ['cg', 'ex']" in e
                   for e in JeongAugmentStage.check_stage_config(cfg, AppConfig()))
        assert JeongAugmentStage.configured_prompts({"variant": "ex"}) == ["jeong_ex_augment"]
        assert JeongAugmentStage.configured_parsers({"variant": "ex"}) == ["jeong_explanation"]
        assert JeongQueryStage.configured_prompts({"variant": "cg"}) == ["jeong_cg_query"]


class TestQuery:
    def _run(self, model, tmp_path, augmentations=AUGMENTATIONS, variant="cg"):
        ctx = _ctx("jeong_query", tmp_path, depends_on=["jeong_augment"], variant=variant,
                   artifacts={"jeong_augment.augmentations": augmentations})
        return JeongQueryStage().run(model, None, ctx)

    def test_the_question_is_made_from_argument_and_augmentation(self, tmp_path):
        model = _FakeModel(lambda name, task: {"query": f"Q on {task['augmentation']}"})
        result = self._run(model, tmp_path)
        name, parser, tasks = model.calls[0]
        assert (name, parser) == ("jeong_cg_query", "QueryParser")
        # the framework adds the cache scope (dataset_id) to every task
        assert tasks[0] == {"claim": "C one.", "premises": "P one.", "augmentation": "against one",
                            "item_id": "a1", "dataset_id": "jeong-test"}
        assert result.artifacts["jeong_query.queries"] == [
            {"id": "a1", "claim": "C one.", "premises": "P one.", "variant": "cg", "query": "Q on against one"},
            {"id": "a2", "claim": "C two.", "premises": "P two.", "variant": "cg", "query": "Q on against two"},
        ]

    def test_an_augmentation_of_the_other_variant_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="variant is 'ex', but the upstream entry 'a1' was written for 'cg'"):
            self._run(_FakeModel(lambda name, task: {"query": "q"}), tmp_path, variant="ex")

    def test_a_failed_call_is_a_skip(self, tmp_path):
        model = _FakeModel(lambda name, task: None if task["item_id"] == "a2" else {"query": "q"})
        result = self._run(model, tmp_path)
        assert [s["id"] for s in result.artifacts["jeong_query.skipped"]] == ["a2"]
        assert result.metrics["count"] == 1 and result.metrics["n_input"] == 2


class TestClassify:
    def _run(self, model, tmp_path, queries=QUERIES):
        ctx = _ctx("jeong_classify", tmp_path, depends_on=["jeong_query"],
                   artifacts={"jeong_query.queries": queries})
        return JeongClassifyStage().run(model, None, ctx)

    def test_the_classifier_sees_the_question_and_not_the_augmentation(self, tmp_path):
        model = _FakeModel(lambda name, task: {"fallacy_status": "fallacy"})
        result = self._run(model, tmp_path)
        name, parser, tasks = model.calls[0]
        assert (name, parser) == ("jeong_classify", "VerdictParser")
        assert tasks[1] == {"claim": "C two.", "premises": "P two.", "query": "Does two hold?", "item_id": "a2",
                            "dataset_id": "jeong-test"}
        assert "augmentation" not in tasks[1]
        assert result.artifacts["jeong_classify.predictions"] == [
            {"id": "a1", "type": {"fallacy_status": "fallacy"}},
            {"id": "a2", "type": {"fallacy_status": "fallacy"}},
        ]

    def test_an_argument_without_a_verdict_is_a_skip_and_counted(self, tmp_path):
        model = _FakeModel(lambda name, task: None if task["item_id"] == "a1" else {"fallacy_status": "non-fallacy"})
        result = self._run(model, tmp_path)
        assert [p["id"] for p in result.artifacts["jeong_classify.predictions"]] == ["a2"]
        assert result.metrics["skipped_total"] == 1 and result.metrics["count"] == 1


class TestParsers:
    def test_step_one_reads_its_variants_field_into_augmentation(self):
        cg, ex = get_parser("jeong_counterargument"), get_parser("jeong_explanation")
        assert cg.parse('{"counterargument": " Tastes differ. "}') == {"augmentation": "Tastes differ."}
        assert ex.parse('{"explanation": "It generalises."}') == {"augmentation": "It generalises."}
        assert cg.parse('{"explanation": "wrong field"}') is None
        assert cg.parse('{"counterargument": "  "}') is None

    def test_the_answer_may_stand_after_prose(self):
        text = 'Here is the question.\n{"query": "Why would that follow?"}'
        assert get_parser("jeong_query").parse(text) == {"query": "Why would that follow?"}

    def test_the_verdict_is_one_of_two_labels_lowercased(self):
        parser = get_parser("jeong_verdict")
        assert parser.parse('{"fallacy_status": "Non-Fallacy"}') == {"fallacy_status": "non-fallacy"}
        assert parser.parse('{"fallacy_status": "ad hominem"}') is None
        assert parser.parse("fallacy") is None


class TestPrompts:
    def test_the_rendered_query_prompt_shows_the_augmentation_under_its_variants_label(self):
        fields = {"claim": "C.", "premises": "P.", "augmentation": "TEXT"}
        assert "Counterargument: TEXT" in PromptRenderer.render(get_prompt("jeong_cg_query"), fields)
        assert "Explanation: TEXT" in PromptRenderer.render(get_prompt("jeong_ex_query"), fields)

    def test_no_prompt_before_step_three_names_a_verdict(self):
        """The source's sentence that a fallacy is present is left out: that is what is to be decided."""
        for name in ("jeong_cg_augment", "jeong_ex_augment"):
            text = get_prompt(name).template_str.lower()
            assert not any(word in text for word in ("fallac", "valid", "flawed")), name
        for name in ("jeong_cg_query", "jeong_ex_query"):
            assert "rather than directly asking whether the argument is fallacious" in get_prompt(name).template_str
