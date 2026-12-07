"""Pinning from the command line, in a project that names its topics in the config.

Each case runs ``python -m stagekit.run.pin`` in a fresh interpreter with
a temporary project: what a run offers for pinning depends on the topics
the project names, and the command has to load them itself.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from stagekit.config.paths import ENV_VAR, MARKER
from stagekit.run.artifact_manager import ArtifactManager

SCORES = [{"id": "a", "ps_mean": 0.7, "ps_min": 0.7, "pred_vote": "sufficient",
           "n_premises": 1, "n_premises_scored": 1, "per_premise": []}]


@pytest.fixture()
def project(tmp_path) -> Path:
    """A project whose config names the CASA topic, with one finished run."""
    (tmp_path / MARKER).parent.mkdir(parents=True)
    (tmp_path / MARKER).write_text("defaults:\n  - app_schema\n  - _self_\n\ntopics:\n  - stagekit_casa\n")
    run_dir = tmp_path / "output" / "pipeline" / "casa-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_id": "run-0001", "experiment_name": "casa-run", "combo_name": "c",
        "run_type": "pipeline", "paths": {"stage_outputs_dir": "stage_outputs"},
    }), encoding="utf-8")
    (run_dir / "pipeline_status.json").write_text(json.dumps({
        "status": "success", "completed_stages": ["casa_score"], "total_stages": 1,
        "finished_at": "2026-12-07T12:00:00",
    }), encoding="utf-8")
    (run_dir / "config_used.yaml").write_text(yaml.dump({"repro_hash": "repro-abc"}), encoding="utf-8")
    ArtifactManager.for_run(run_dir).save_stage_artifacts(
        "casa_score", {"casa_score.casa_scores": SCORES})
    return tmp_path


def _pin(project: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, ENV_VAR: str(project)}
    return subprocess.run([sys.executable, "-m", "stagekit.run.pin", *args], cwd=project,
                          env=env, capture_output=True, text=True, check=False)


def test_a_run_is_pinned_and_listed(project):
    done = _pin(project, "output/pipeline/casa-run", "casa/demo/model", "--note", "first")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "casa_score.casa_scores" in done.stdout
    stored = yaml.safe_load((project / "published" / "pins.yaml").read_text(encoding="utf-8"))
    entry = stored["pins"]["casa/demo/model"] if "pins" in stored else stored["casa/demo/model"]
    assert entry["run_id"] == "run-0001" and list(entry["artifacts"]) == ["casa_score.casa_scores"]

    listed = _pin(project, "--list")
    assert listed.returncode == 0, listed.stderr[-2000:]
    assert "OK" in listed.stdout and "casa/demo/model" in listed.stdout
    assert "1 pin(s), 0 broken" in listed.stdout


def test_a_run_that_offers_nothing_is_refused_with_the_topics_named(project):
    """Without its topic a run offers nothing; the refusal says which topics were asked."""
    (project / MARKER).write_text("defaults:\n  - app_schema\n  - _self_\n\ntopics: []\n")
    done = _pin(project, "output/pipeline/casa-run", "casa/demo/model")
    assert done.returncode == 1
    assert "offers no pinnable artifact" in done.stderr
    assert "topics loaded: none" in done.stderr
    assert not (project / "published" / "pins.yaml").exists()


def test_the_hint_for_a_missing_pin_names_this_command(project):
    env = {**os.environ, ENV_VAR: str(project)}
    code = ("from stagekit.run import pins\n"
            "try:\n    pins.resolve('casa/nowhere')\n"
            "except pins.PinNotFoundError as exc:\n    print(exc)\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=project, env=env,
                         capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "python -m stagekit.run.pin <run_dir> casa/nowhere" in out.stdout
    assert "scripts.pin" not in out.stdout
