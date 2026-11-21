"""A workflow stage sends only templates it declared, so every sent template is in the snapshot.

``instrument_snapshot`` (stagekit/analysis/repro_hash.py) lists a stage's
``uses_prompts``, its ``llm_task`` template and the global ``llm_task``'s
template, the last even if no stage sends it (over-coverage, not use); labkit's ``require_registered_templates`` holds those to the
protocol. The refusal comes at the step that would send the template, not
in advance. The case it answers (twostage-argument-demo, copy,
2026-11-21): stage 2 sent ``rank_arguments_alt`` while ``uses_prompts``
named ``rank_arguments``; the snapshot listed the declared name and the
registration check passed.
"""

import pytest

from stagekit.config.classes import AppConfig, LLMConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.parsers import registry as parser_registry
from stagekit.prompts import registry as prompt_registry
from stagekit.prompts.base import PromptTemplate
from stagekit.stages.base import (
    LLMWorkflowStage,
    PipelineStage,
    StageContext,
    StageValidationError,
)
from stagekit.utils.registry import LazyRegistry


class _EchoParser:
    cache_id = "echo"


class _RecordingModel:
    """Records every template it is asked to send; answers success."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def run_llm_tasks_with(self, *, template, parser, tasks, desc):
        self.sent.append(template.name)
        return [LLMCallResult(value={"ok": True}, success=True) for _ in tasks]


class _Rank(LLMWorkflowStage):
    uses_prompts = ["rank"]  # noqa: RUF012 — the stage API declares class-level lists
    uses_parsers = ["echo"]  # noqa: RUF012


@pytest.fixture(autouse=True)
def registries(monkeypatch):
    """Two prompts and one parser, in registries of their own."""
    prompts = LazyRegistry("prompt", {})
    for name in ("rank", "rank_alt", "task_template"):
        prompts.register(name)(PromptTemplate(name=name, template_str="Rank $x.", required_fields=["x"]))
    parsers = LazyRegistry("parser", {})
    parsers.register("echo")(_EchoParser)
    monkeypatch.setattr(prompt_registry, "PROMPT_REGISTRY", prompts)
    monkeypatch.setattr(parser_registry, "PARSER_REGISTRY", parsers)


def _ctx(tmp_path, stage_cfg: PipelineStageConfig) -> StageContext:
    return StageContext(cfg=AppConfig(), artifacts={}, stage_cfg=stage_cfg, stage_dir=tmp_path)


def test_an_undeclared_template_is_refused_before_any_call(tmp_path):
    model = _RecordingModel()
    ctx = _ctx(tmp_path, PipelineStageConfig(name="rank_stage", stage_type="rank"))
    with pytest.raises(StageValidationError, match=r"(?s)Stage 'rank_stage'.*template 'rank_alt'.*uses_prompts.*global llm_task.*not allowed"):
        _Rank().run_llm_step(model, prompt="rank_alt", parser="echo", tasks=[{"item_id": "1", "x": "a"}], ctx=ctx)
    assert model.sent == []


def test_a_declared_template_is_sent_unchanged(tmp_path):
    model = _RecordingModel()
    ctx = _ctx(tmp_path, PipelineStageConfig(name="rank_stage", stage_type="rank"))
    results = _Rank().run_llm_step(model, prompt="rank", parser="echo", tasks=[{"item_id": "1", "x": "a"}], ctx=ctx)
    assert model.sent == ["rank"]
    assert [r.value for r in results] == [{"ok": True}]


def test_the_global_llm_task_template_is_not_declared_for_a_stage(tmp_path):
    model = _RecordingModel()
    cfg = AppConfig(llm_task=LLMConfig(task_name="g", template="task_template", parser="echo"))
    ctx = StageContext(cfg=cfg, artifacts={}, stage_cfg=PipelineStageConfig(name="rank_stage"), stage_dir=tmp_path)
    with pytest.raises(StageValidationError, match="global llm_task's template is not allowed"):
        _Rank().run_llm_step(model, prompt="task_template", parser="echo", tasks=[{"item_id": "1", "x": "a"}], ctx=ctx)
    assert model.sent == []


def test_the_stage_llm_task_template_counts_as_declared(tmp_path):
    """The snapshot counts a stage's llm_task template, so the stage may send it."""
    model = _RecordingModel()
    stage_cfg = PipelineStageConfig(name="rank_stage", stage_type="rank", llm_task="t")
    stage_cfg.llm_task_cfg = LLMConfig(task_name="t", template="task_template", parser="echo")
    _Rank().run_llm_step(model, prompt="task_template", parser="echo", tasks=[{"item_id": "1", "x": "a"}],
                         ctx=_ctx(tmp_path, stage_cfg))
    assert model.sent == ["task_template"]


# --- the instrument snapshot is left as it was -------------------------------

class _Counter(PipelineStage):
    """A stage without a model."""


def test_the_snapshot_still_counts_a_global_llm_task_no_stage_sends(monkeypatch):
    """The snapshot feeds the frozen repro hash formulas (a stored config
    without a snapshot is hashed with a live one): dropping an unsent global
    llm_task from it would change formula 2 and 3 hashes. That needs a new
    formula version; until then the global template counts, which is
    stricter than the templates sent, not looser."""
    from stagekit.analysis.repro_hash import instrument_snapshot
    from stagekit.pipeline import registry as stage_registry

    reg = LazyRegistry("stage", {})
    reg.register("rank")(_Rank)
    reg.register("count")(_Counter)
    monkeypatch.setattr(stage_registry, "STAGE_REGISTRY", reg)
    cfg = {
        "topics": [],
        "llm_task": {"task_name": "g", "template": "task_template", "parser": "echo"},
        "pipeline": {"stages": [{"name": "rank"}, {"name": "count"}]},
    }
    assert sorted(instrument_snapshot(cfg)["prompts"]) == ["rank", "task_template"]
