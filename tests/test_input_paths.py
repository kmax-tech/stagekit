"""The input files a composed config makes stagekit read, resolved as stagekit resolves them.

A labkit run freezes what its ``data=`` names; the area hands it
``config_input_paths(cfg)`` so that is what stagekit reads. The case it
answers (twostage-argument-demo, copy, 2026-11-21): with an inherited
``STAGEKIT_PROJECT_ROOT`` stagekit read the main checkout's topics file
while labkit froze the copy's; the demo's own guard covered
``data.file_path`` alone.
"""

import pytest

from stagekit.config import paths
from stagekit.config.classes import (
    AppConfig,
    DataConfig,
    PipelineConfig,
    PipelineStageConfig,
)
from stagekit.config.inputs import config_input_paths
from stagekit.pipeline import registry as stage_registry
from stagekit.stages.base import PipelineStage
from stagekit.utils.registry import LazyRegistry


def _make_project(root):
    (root / "config").mkdir(parents=True)
    (root / "config" / "config.yaml").write_text("topics: []\n")
    return root.resolve()


@pytest.fixture()
def project(monkeypatch, tmp_path):
    """A project named by the variable, the run started elsewhere."""
    root = _make_project(tmp_path / "project")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv(paths.ENV_VAR, str(root))
    monkeypatch.chdir(elsewhere)
    paths.reset_project_root()
    yield root
    paths.reset_project_root()


class _Join(PipelineStage):
    input_path_config_keys = ["taxonomy_path", "gold_path"]  # noqa: RUF012 — the stage API declares class-level lists
    output_path_config_keys = ["report_path"]  # noqa: RUF012


@pytest.fixture()
def stages(monkeypatch):
    reg = LazyRegistry("stage", {})
    reg.register("join")(_Join)
    monkeypatch.setattr(stage_registry, "STAGE_REGISTRY", reg)


def test_file_mode_reads_the_file_below_the_root(project):
    cfg = AppConfig(data=DataConfig(mode="file", file_path="data/topics.jsonl"))
    assert config_input_paths(cfg) == {"data.file_path": project / "data" / "topics.jsonl"}


def test_dataset_mode_reads_the_dataset_and_the_split_file(project):
    cfg = AppConfig(data=DataConfig(dataset_path="data/d.jsonl", split_id="s1", split_dir="splits"))
    assert config_input_paths(cfg) == {
        "data.dataset_path": project / "data" / "d.jsonl",
        "data.split_file": project / "splits" / "s1.json",
    }


def test_no_split_reads_no_split_file(project):
    cfg = AppConfig(data=DataConfig(dataset_path="data/d.jsonl", split_id="no_split"))
    assert config_input_paths(cfg) == {"data.dataset_path": project / "data" / "d.jsonl"}


@pytest.mark.usefixtures("project")
def test_mode_none_reads_no_data():
    assert config_input_paths(AppConfig(data=DataConfig(mode="none"))) == {}


@pytest.mark.usefixtures("project")
def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="data.mode 'files'"):
        config_input_paths(AppConfig(data=DataConfig(mode="files")))


@pytest.mark.usefixtures("stages")
def test_a_stage_input_key_counts_its_output_key_does_not(project, tmp_path):
    override = {"taxonomy_path": "data/tax.json", "gold_path": str(tmp_path / "gold.json"),
                "report_path": "out/report.json"}
    cfg = AppConfig(
        data=DataConfig(mode="none"),
        pipeline=PipelineConfig(stages=[PipelineStageConfig(name="j", stage_type="join", config_override=override)]),
    )
    assert config_input_paths(cfg) == {
        "pipeline.stages.j.taxonomy_path": project / "data" / "tax.json",
        "pipeline.stages.j.gold_path": tmp_path / "gold.json",  # absolute: unchanged
    }


@pytest.mark.usefixtures("project", "stages")
def test_an_unknown_stage_type_is_refused():
    cfg = AppConfig(data=DataConfig(mode="none"),
                    pipeline=PipelineConfig(stages=[PipelineStageConfig(name="x", stage_type="renamed")]))
    with pytest.raises(ValueError, match="stage 'x'"):
        config_input_paths(cfg)


def test_an_inherited_root_names_the_file_stagekit_reads_not_the_working_copys(monkeypatch, tmp_path):
    """The working directory is a copy with its own project; the variable,
    inherited, names the main checkout. stagekit reads the main checkout's
    file, and that is the path the function hands to labkit."""
    main = _make_project(tmp_path / "main")
    copy = _make_project(tmp_path / "copy")
    monkeypatch.chdir(copy)
    monkeypatch.setenv(paths.ENV_VAR, str(main))
    paths.reset_project_root()
    try:
        cfg = AppConfig(data=DataConfig(mode="file", file_path="data/topics.jsonl"))
        assert config_input_paths(cfg) == {"data.file_path": main / "data" / "topics.jsonl"}
        assert paths.project_path(cfg.data.file_path) == main / "data" / "topics.jsonl"
    finally:
        paths.reset_project_root()


def test_a_pinned_preload_artifact_is_the_file_in_the_pinned_run(project):
    """pipeline.preload_artifacts reads the pinned run's file (pins.yaml names
    the run): an input of the measurement like the data file."""
    from stagekit.run import pins

    pins.write_pins({"base/toy": pins.Pin(
        coordinate="base/toy", run_dir="output/run-1", run_id="run-1", repro_hash="h",
        artifacts={"classify.predictions": pins.PinnedArtifact(file="artifacts/predictions.json", sha256="x")},
    )})
    cfg = AppConfig(
        data=DataConfig(mode="none"),
        pipeline=PipelineConfig(preload_artifacts={"classify.predictions": "pin:base/toy"}),
    )
    assert config_input_paths(cfg) == {
        "pipeline.preload_artifacts.classify.predictions": project / "output" / "run-1" / "artifacts" / "predictions.json",
    }


@pytest.mark.usefixtures("project")
def test_a_preload_without_a_pin_is_refused():
    from stagekit.run.pins import PinNotFoundError

    cfg = AppConfig(data=DataConfig(mode="none"),
                    pipeline=PipelineConfig(preload_artifacts={"classify.predictions": "pin:none/such"}))
    with pytest.raises(PinNotFoundError):
        config_input_paths(cfg)
