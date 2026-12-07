"""What the executor refuses before a pipeline starts: names that do not
resolve and config-named artifacts no earlier stage provides.

The checks are methods of PipelineExecutor that read three things from it
(the order, the stage configs, what was preloaded); the stand-in below
carries exactly those, so no run directory and no model are needed.
"""

from types import SimpleNamespace

import pytest

import stagekit.pipeline.executor as executor_module
from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.pipeline.executor import PipelineExecutor
from stagekit.stages.base import PipelineStage


class Producer(PipelineStage):
    provides_artifacts = ["rows", "skipped"]


class Consumer(PipelineStage):
    required_config = ["rows_artifact"]
    artifact_config_keys = ["rows_artifact"]


class NeedsUnknownNames(PipelineStage):
    uses_prompts = ["no_such_prompt"]


class NeedsUnknownParser(PipelineStage):
    uses_parsers = ["no_such_parser"]


STAGES = {"producer": Producer, "consumer": Consumer,
          "unknown_prompt": NeedsUnknownNames, "unknown_parser": NeedsUnknownParser}


def _executor(monkeypatch, *stage_cfgs: PipelineStageConfig, preloaded=()):
    monkeypatch.setattr(executor_module, "get_stage_fn", lambda stage_type: STAGES[stage_type])
    return SimpleNamespace(
        cfg=AppConfig(), topological_order=[s.name for s in stage_cfgs],
        stage_map={s.name: s for s in stage_cfgs}, preload_stage_artifacts=set(preloaded),
    )


def _stage(name, stage_type, depends_on=(), **override):
    return PipelineStageConfig(name=name, stage_type=stage_type, depends_on=list(depends_on),
                               config_override=override)


class TestConfigNamedArtifacts:
    def test_an_artifact_an_earlier_stage_provides_is_accepted(self, monkeypatch):
        ex = _executor(monkeypatch, _stage("producer", "producer"),
                       _stage("consumer", "consumer", ["producer"], rows_artifact="producer.rows"))
        PipelineExecutor._validate_artifact_contracts(ex)

    def test_a_field_the_producer_does_not_provide_is_refused(self, monkeypatch):
        """A typo in the field would otherwise fail in the middle of the run."""
        ex = _executor(monkeypatch, _stage("producer", "producer"),
                       _stage("consumer", "consumer", ["producer"], rows_artifact="producer.rowz"))
        with pytest.raises(ValueError, match=r"Stage 'consumer': rows_artifact='producer.rowz' "
                                             r"is provided by no earlier stage"):
            PipelineExecutor._validate_artifact_contracts(ex)

    def test_a_stage_that_runs_later_does_not_count(self, monkeypatch):
        ex = _executor(monkeypatch,
                       _stage("consumer", "consumer", rows_artifact="producer.rows"),
                       _stage("producer", "producer"))
        with pytest.raises(ValueError, match="is provided by no earlier stage"):
            PipelineExecutor._validate_artifact_contracts(ex)

    def test_a_preloaded_artifact_counts(self, monkeypatch):
        ex = _executor(monkeypatch,
                       _stage("consumer", "consumer", rows_artifact="other_run.rows"),
                       preloaded={"other_run.rows"})
        PipelineExecutor._validate_artifact_contracts(ex)


class TestDeclaredNamesResolve:
    def test_an_unknown_prompt_is_named_with_its_stage(self, monkeypatch):
        ex = _executor(monkeypatch, _stage("first", "unknown_prompt"))
        with pytest.raises(ValueError, match=r"Stage 'first' \(unknown_prompt\) declares "
                                             r"uses_prompts=\[..., 'no_such_prompt', ...\]"):
            PipelineExecutor._validate_prompt_parser_declarations(ex)

    def test_an_unknown_parser_is_named_with_its_stage(self, monkeypatch):
        ex = _executor(monkeypatch, _stage("first", "unknown_parser"))
        with pytest.raises(ValueError, match=r"Stage 'first' \(unknown_parser\) declares "
                                             r"uses_parsers=\[..., 'no_such_parser', ...\]"):
            PipelineExecutor._validate_prompt_parser_declarations(ex)


class TestUpstreamArtifact:
    """resolve_upstream_artifact reads the ONE dependency's field."""

    def _ctx(self, depends_on, artifacts):
        from stagekit.stages.base import StageContext

        return StageContext(cfg=AppConfig(), artifacts=artifacts,
                            stage_cfg=_stage("reader", "consumer", depends_on), stage_dir=None)

    def test_one_dependency(self):
        class Reader(PipelineStage):
            _upstream_field = "rows"

        assert Reader().resolve_upstream_artifact(self._ctx(["producer"], {"producer.rows": [1]})) == [1]

    @pytest.mark.parametrize("deps", [[], ["producer", "other"]])
    def test_none_or_several_dependencies_are_refused(self, deps):
        """With two, the first one's artifact would be read without a word."""
        class Reader(PipelineStage):
            _upstream_field = "rows"

        with pytest.raises(ValueError, match="exactly one dependency"):
            Reader().resolve_upstream_artifact(
                self._ctx(deps, {"producer.rows": [1], "other.rows": [2]}))


class NeedsModel(PipelineStage):
    requires_model = True


class TestModelForStage:
    """Only a stage that declares it needs a model gets one loaded and recorded."""

    def _executor(self, monkeypatch, loaded):
        from stagekit.config.classes import ModelConfig

        monkeypatch.setattr(executor_module, "get_stage_fn",
                            lambda stage_type: {**STAGES, "needs_model": NeedsModel}[stage_type])
        monkeypatch.setattr(executor_module, "load_model",
                            lambda model_cfg, llm_task_cfg, meta: loaded.append(model_cfg) or "MODEL")
        return SimpleNamespace(
            cfg=AppConfig(), global_llm_task_cfg=None,
            global_model_cfg=ModelConfig(model_name="some-model", model_type="llm", backend="vllm"),
        )

    def test_a_stage_without_model_need_loads_and_records_none(self, monkeypatch):
        loaded: list = []
        ex = self._executor(monkeypatch, loaded)
        assert PipelineExecutor.get_model_for_stage(ex, _stage("producer", "producer")) == (None, None, None)
        assert loaded == []

    def test_a_stage_that_needs_a_model_gets_the_global_one(self, monkeypatch):
        loaded: list = []
        ex = self._executor(monkeypatch, loaded)
        model, model_cfg, _ = PipelineExecutor.get_model_for_stage(ex, _stage("judge", "needs_model"))
        assert model == "MODEL" and model_cfg.model_name == "some-model"
        assert len(loaded) == 1


class TestNamedArtifact:
    """A stage reading an artifact by key says what is missing and what is there."""

    def _ctx(self, artifacts):
        from stagekit.stages.base import StageContext

        return StageContext(cfg=AppConfig(), artifacts=artifacts,
                            stage_cfg=_stage("reader", "consumer", ["producer"]), stage_dir=None)

    def test_a_present_artifact_is_returned(self):
        assert PipelineStage().artifact(self._ctx({"producer.rows": [1]}), "producer.rows") == [1]

    def test_a_missing_artifact_is_named_with_those_available(self):
        with pytest.raises(RuntimeError, match=r"reader: artifact 'producer\.rowz' not found .*producer\.rows"):
            PipelineStage().artifact(self._ctx({"producer.rows": [1]}), "producer.rowz")

    def test_the_upstream_artifact_fails_the_same_way(self):
        class Reader(PipelineStage):
            _upstream_field = "rowz"

        with pytest.raises(RuntimeError, match=r"artifact 'producer\.rowz' not found"):
            Reader().resolve_upstream_artifact(self._ctx({"producer.rows": [1]}))
