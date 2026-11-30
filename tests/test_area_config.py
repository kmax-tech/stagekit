"""An experiment area composes its own config: no project marker at the repo root, no values for fields nobody reads.

The case (argmining27, area 16, 2026-11-29): with ``STAGEKIT_PROJECT_ROOT``
set and ``compose_app_config(config_dir=<area>/config)``, stagekit still
wanted ``<repo>/config/config.yaml``, and refused an empty
``data.data_loader`` and ``pipeline.variant`` though the area's file-mode
pipeline read neither; the area wrote a marker file and the value
``unused`` twice.
"""

import pytest

from stagekit.config import paths
from stagekit.config.validation import ConfigValidationError
from stagekit.pipeline import registry as stage_registry
from stagekit.run.utils import compose_app_config
from stagekit.stages.base import PipelineStage
from stagekit.utils.registry import LazyRegistry

AREA_CONFIG = """\
defaults:
  - app_schema
  - _self_

topics: []

data:
  mode: file
  file_path: experiments/16-replay/data/items.jsonl
  data_name: items

pipeline:
  name: replay
"""


@pytest.fixture()
def repo(monkeypatch, tmp_path):
    """A repo without config/config.yaml, named by the variable; the area's config directory."""
    repo = tmp_path / "repo"
    area_config = repo / "experiments" / "16-replay" / "config"
    area_config.mkdir(parents=True)
    (area_config.parent / "data").mkdir()
    (area_config.parent / "data" / "items.jsonl").write_text('{"id": "i1"}\n')
    monkeypatch.setenv(paths.ENV_VAR, str(repo))
    monkeypatch.chdir(tmp_path)
    paths.reset_project_root()
    yield repo
    paths.reset_project_root()


def _write(repo, text):
    config_dir = repo / "experiments" / "16-replay" / "config"
    (config_dir / "config.yaml").write_text(text)
    return config_dir


def test_an_area_composes_without_a_marker_and_without_unused_fields(repo):
    cfg = compose_app_config([], config_dir=_write(repo, AREA_CONFIG))
    assert paths.find_project_root() == repo.resolve()
    assert (cfg.data.mode, cfg.data.data_loader, cfg.pipeline.variant) == ("file", "", "")


def test_dataset_mode_still_needs_its_loader(repo):
    text = AREA_CONFIG.replace("  mode: file\n  file_path: experiments/16-replay/data/items.jsonl\n",
                               "  mode: dataset\n  dataset_path: data/items.jsonl\n  split_id: no_split\n")
    with pytest.raises(ConfigValidationError, match=r"data\.data_loader is not set — data\.mode 'dataset'"):
        compose_app_config([], config_dir=_write(repo, text))


class _Rate(PipelineStage):
    optional_config = ["variant"]  # noqa: RUF012 — the stage API declares class-level lists


def test_an_empty_variant_the_config_interpolates_is_refused(repo, monkeypatch):
    """fallacy-detection's pipelines write ${pipeline.variant} into pin
    coordinates; empty there, it would name another pin without a word."""
    reg = LazyRegistry("stage", {})
    reg.register("rate")(_Rate)
    monkeypatch.setattr(stage_registry, "STAGE_REGISTRY", reg)
    text = AREA_CONFIG + "  stages:\n    - name: rate\n      config_override:\n        variant: ${pipeline.variant}\n"
    with pytest.raises(ConfigValidationError, match=r"pipeline\.variant is not set, but the config uses it"):
        compose_app_config([], config_dir=_write(repo, text))
    cfg = compose_app_config(["pipeline.variant=both"], config_dir=_write(repo, text))
    assert cfg.pipeline.stages[0].config_override["variant"] == "both"


def test_without_an_area_config_the_root_needs_its_own(repo):
    with pytest.raises(FileNotFoundError, match=r"has no config/config\.yaml — pass the area's config_dir"):
        compose_app_config([])


def test_a_variable_naming_no_directory_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "missing"))
    paths.reset_project_root()
    try:
        with pytest.raises(paths.ProjectRootError, match=f"{paths.ENV_VAR}=.* is no directory"):
            paths.find_project_root()
    finally:
        paths.reset_project_root()


def test_an_area_without_topics_and_without_a_root_config_has_a_fingerprint(repo):
    """argmining27 area 16 rebuilt from core stages (2026-11-30): topics: [],
    no config/config.yaml at the root; the instrument snapshot asked the root
    config for its topics and raised FileNotFoundError. A root without its
    own config names no topics."""
    from stagekit.analysis.repro_hash import compute_repro_hash
    from stagekit.run.utils import config_topics

    cfg = compose_app_config([], config_dir=_write(repo, AREA_CONFIG))
    assert config_topics() == ()
    assert compute_repro_hash(cfg).startswith("v3-")
