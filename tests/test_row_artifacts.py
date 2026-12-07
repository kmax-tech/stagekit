"""Row artifacts: a stage's list of records is written one record per line (JSONL), the shape labkit's recheck reads.

The case (argmining27 area 16, 2026-11-29): the stage's answers were an
indented JSON document, so the area converted them to rows itself, and
the run committed them twice (answer document 1.6 MB, pipeline_outputs.json
1.9 MB). A stage opts in per artifact (``row_artifacts``); every other
artifact is written as before, so readers of existing stages keep working.
"""

import json

import pytest

from stagekit.run.artifact_manager import ArtifactManager

ROWS = [{"id": "a|lr", "answer": "A"}, {"id": "a|rl", "answer": "Ünï"}]


def test_a_row_artifact_is_one_record_per_line_and_reads_back(tmp_path):
    manager = ArtifactManager(tmp_path / "stage_outputs")
    manager.save_stage_artifacts("rate", {"rate.answers": ROWS, "rate.summary": {"n": 2}}, row_keys={"rate.answers"})

    path = manager.resolve_artifact_path("rate", "rate.answers")
    assert path is not None and path.name == "rate__dot__answers.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == ROWS
    assert "Ünï" in lines[1]  # not escaped: the file is read by people too
    assert not path.with_name(path.name + ".sha256").exists()

    assert manager.load_artifact("rate", "rate.answers") == ROWS
    assert manager.load_stage_artifacts("rate") == {"rate.answers": ROWS, "rate.summary": {"n": 2}}
    assert manager.resolve_artifact_path("rate", "rate.summary").name == "rate__dot__summary.json"


def test_a_row_artifact_that_is_no_list_of_records_is_refused(tmp_path):
    manager = ArtifactManager(tmp_path / "stage_outputs")
    for value in ({"n": 2}, ["a", "b"]):
        with pytest.raises(TypeError, match=r"rate\.answers .* list of records"):
            manager.save_stage_artifacts("rate", {"rate.answers": value}, row_keys={"rate.answers"})


def test_a_row_key_the_stage_did_not_return_is_refused(tmp_path):
    manager = ArtifactManager(tmp_path / "stage_outputs")
    with pytest.raises(KeyError, match=r"rate\.rows"):
        manager.save_stage_artifacts("rate", {"rate.answers": ROWS}, row_keys={"rate.rows"})


def test_a_pinned_row_artifact_loads_as_its_records(tmp_path):
    """A later pipeline reads a pinned run's rows (pipeline.preload_artifacts)."""
    from stagekit.run import pins
    from stagekit.utils.serialization import compute_file_hash

    run = tmp_path / "run-1"
    ArtifactManager(run / "stage_outputs").save_stage_artifacts("rate", {"rate.answers": ROWS}, row_keys={"rate.answers"})
    file = "stage_outputs/rate/rate__dot__answers.jsonl"
    pin = pins.Pin(coordinate="rate/toy", run_dir=str(run), run_id="run-1", repro_hash="h",
                   artifacts={"rate.answers": pins.PinnedArtifact(file=file, sha256=compute_file_hash(run / file))})
    assert pins.load(pin, "rate.answers") == ROWS


def test_a_broken_line_in_a_stored_row_artifact_is_named_by_its_number(tmp_path):
    path = tmp_path / "rate__dot__answers.jsonl"
    path.write_text('{"id": 1}\n{"id": \n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2 in .*rate__dot__answers\.jsonl"):
        ArtifactManager.read_artifact_file(path)
