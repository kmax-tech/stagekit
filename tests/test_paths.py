"""Which directory is the project, and which .env is its own.

The case 4a of the stagekit plan (labkit, docs/notes/2026-11-03-stagekit-plan.md) needs: a run started in an experiment
area inside the project (cwd = <project>/experiments/<area>) uses the
project's root and .env, not the area's.
"""

import os

import pytest

from stagekit.config import paths


@pytest.fixture()
def fresh(monkeypatch, tmp_path):
    """No variable, no fixed root, the root forgotten again afterwards."""
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    paths.reset_project_root()
    yield tmp_path
    paths.reset_project_root()


def make_project(root):
    (root / "config").mkdir(parents=True)
    (root / "config" / "config.yaml").write_text("topics: []\n")
    return root


def test_the_search_from_an_area_finds_the_project(fresh, monkeypatch):
    project = make_project(fresh / "project")
    area = project / "experiments" / "04-pilot"
    (area / "config").mkdir(parents=True)
    (area / "config" / "experiment.yaml").write_text("{}\n")  # no config.yaml: not a project
    monkeypatch.chdir(area)
    assert paths.find_project_root() == project.resolve()
    assert paths.CONFIG_DIR == project.resolve() / "config"
    assert paths.PINS_FILE == project.resolve() / "published" / "pins.yaml"


def test_two_config_yaml_on_the_way_up_are_refused(fresh, monkeypatch):
    """An area with its own config directory needs a config.yaml
    (stagekit/run/utils.py) — the nearest one would make the area the
    project. The search does not guess; the variable decides."""
    outer = make_project(fresh / "outer")
    inner = make_project(outer / "experiments" / "04-pilot")
    monkeypatch.chdir(inner)
    with pytest.raises(paths.ProjectRootError, match=f"ambiguous project root: .* set {paths.ENV_VAR}"):
        paths.find_project_root()
    monkeypatch.setenv(paths.ENV_VAR, str(outer))
    paths.reset_project_root()
    assert paths.find_project_root() == outer.resolve()


def test_the_variable_wins_over_the_working_directory(fresh, monkeypatch):
    named = make_project(fresh / "named")
    monkeypatch.chdir(make_project(fresh / "here"))
    monkeypatch.setenv(paths.ENV_VAR, str(named))
    assert paths.find_project_root() == named.resolve()


def test_a_variable_without_config_yaml_names_the_root(fresh, monkeypatch):
    """An area composing its own config directory needs no marker at the
    root (tests/test_area_config.py); a directory that does not exist is
    refused."""
    monkeypatch.setenv(paths.ENV_VAR, str(fresh))
    assert paths.find_project_root() == fresh.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(fresh / "missing"))
    paths.reset_project_root()
    with pytest.raises(paths.ProjectRootError, match=f"{paths.ENV_VAR}=.* is no directory"):
        paths.find_project_root()


def test_no_project_is_refused_on_use_not_on_import(fresh, monkeypatch):
    monkeypatch.chdir(fresh)
    with pytest.raises(paths.ProjectRootError, match="no config/config.yaml in .* or a parent"):
        _ = paths.PROJECT_ROOT
    with pytest.raises(AttributeError):  # other names never look the root up
        _ = paths.__path__  # type: ignore[attr-defined]


def test_the_env_of_the_root_is_loaded_not_the_areas(fresh, monkeypatch):
    project = make_project(fresh / "project")
    (project / ".env").write_text("STAGEKIT_TEST_SERVER=root\n")
    area = project / "experiments" / "04-pilot"
    area.mkdir(parents=True)
    (area / ".env").write_text("STAGEKIT_TEST_SERVER=area\n")
    monkeypatch.chdir(area)
    monkeypatch.delenv("STAGEKIT_TEST_SERVER", raising=False)
    assert paths.load_project_env() == project.resolve() / ".env"
    assert os.environ["STAGEKIT_TEST_SERVER"] == "root"
    monkeypatch.delenv("STAGEKIT_TEST_SERVER")


def test_the_env_follows_the_variable(fresh, monkeypatch):
    named = make_project(fresh / "named")
    (named / ".env").write_text("STAGEKIT_TEST_SERVER=named\n")
    monkeypatch.chdir(make_project(fresh / "here"))
    monkeypatch.setenv(paths.ENV_VAR, str(named))
    monkeypatch.delenv("STAGEKIT_TEST_SERVER", raising=False)
    assert paths.load_project_env() == named.resolve() / ".env"
    assert os.environ["STAGEKIT_TEST_SERVER"] == "named"
    monkeypatch.delenv("STAGEKIT_TEST_SERVER")


def test_no_project_or_no_env_loads_nothing(fresh, monkeypatch):
    monkeypatch.chdir(fresh)
    assert paths.load_project_env() is None
    paths.reset_project_root()
    monkeypatch.chdir(make_project(fresh / "bare"))
    assert paths.load_project_env() is None


def test_a_variable_changed_after_the_root_was_fixed_is_refused(fresh, monkeypatch):
    """Case (b) of the two-stage trial (2026-11-21): the variable set after
    the root was fixed did not take effect, the old root stayed silently."""
    first = make_project(fresh / "first")
    second = make_project(fresh / "second")
    monkeypatch.setenv(paths.ENV_VAR, str(first))
    assert paths.find_project_root() == first.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(second))
    changed = f"{paths.ENV_VAR} changed .*first.* to .*second.*reset_project_root"
    with pytest.raises(paths.ProjectRootChangedError, match=changed):
        paths.find_project_root()
    with pytest.raises(paths.ProjectRootChangedError):
        paths.project_path("data/x.jsonl")


def test_a_variable_set_after_a_search_fixed_the_root_is_refused(fresh, monkeypatch):
    searched = make_project(fresh / "searched")
    monkeypatch.chdir(searched)
    assert paths.find_project_root() == searched.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(make_project(fresh / "named")))
    with pytest.raises(paths.ProjectRootChangedError, match=f"{paths.ENV_VAR} changed from None"):
        paths.find_project_root()


def test_an_unchanged_variable_keeps_the_root(fresh, monkeypatch):
    named = make_project(fresh / "named")
    monkeypatch.setenv(paths.ENV_VAR, str(named))
    monkeypatch.chdir(make_project(fresh / "here"))
    assert paths.find_project_root() == named.resolve()
    assert paths.find_project_root() == named.resolve()


def test_reset_starts_a_new_project_context(fresh, monkeypatch):
    first = make_project(fresh / "first")
    second = make_project(fresh / "second")
    monkeypatch.setenv(paths.ENV_VAR, str(first))
    assert paths.find_project_root() == first.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(second))
    paths.reset_project_root()
    assert paths.find_project_root() == second.resolve()
    assert paths.project_path("data/x.jsonl") == second.resolve() / "data" / "x.jsonl"


def test_a_changed_variable_is_not_taken_for_no_project_by_the_env_loader(fresh, monkeypatch):
    """load_project_env returns None outside a project; a changed variable
    is no such case and must reach the caller."""
    monkeypatch.setenv(paths.ENV_VAR, str(make_project(fresh / "first")))
    paths.find_project_root()
    monkeypatch.setenv(paths.ENV_VAR, str(make_project(fresh / "second")))
    with pytest.raises(paths.ProjectRootChangedError):
        paths.load_project_env()


def test_the_variable_set_to_the_root_already_found_is_no_change(fresh, monkeypatch):
    """fallacy-detection's area tests: the search found the repo, then the
    measure script set the variable to that same repo. The root is the same."""
    project = make_project(fresh / "project")
    monkeypatch.chdir(project / "config")
    assert paths.find_project_root() == project.resolve()
    monkeypatch.setenv(paths.ENV_VAR, str(project / "config" / ".."))  # same directory, other spelling
    assert paths.find_project_root() == project.resolve()
    monkeypatch.delenv(paths.ENV_VAR)
    assert paths.find_project_root() == project.resolve()


def test_a_variable_naming_no_project_after_the_root_was_fixed_is_a_change(fresh, monkeypatch):
    monkeypatch.chdir(make_project(fresh / "project"))
    paths.find_project_root()
    monkeypatch.setenv(paths.ENV_VAR, str(fresh / "missing"))
    with pytest.raises(paths.ProjectRootChangedError, match="now leads to no root .* is no directory"):
        paths.load_project_env()
    monkeypatch.setenv(paths.ENV_VAR, str(fresh))  # another directory, though without config/config.yaml
    with pytest.raises(paths.ProjectRootChangedError, match="now leads to "):
        paths.load_project_env()

