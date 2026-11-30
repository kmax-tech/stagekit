# stagekit/run/artifact_manager.py
import json
from pathlib import Path
from typing import Any

from stagekit.utils.serialization import load_json, load_json_safe, save_json, save_jsonl


STAGE_OUTPUTS_DIRNAME = "stage_outputs"


class ArtifactManager:
    """Manages per-stage artifact directories and completion markers.

    Owns the run's stage_outputs/ directory tree.  All stage persistence
    (artifacts, completion state) goes through this class.  Cross-run
    inputs are not copied anywhere: a pin (stagekit/run/pins.py) points at a
    run, and the artifact is read from that run's tree.
    """

    def __init__(self, stage_outputs_dir: Path):
        self.dir = stage_outputs_dir

    @classmethod
    def for_run(cls, run_dir: Path) -> "ArtifactManager":
        """Manager for a run directory's stage-output tree.

        The run's own manifest names the directory (``paths.stage_outputs_dir``;
        runs before the 2026-07 rename wrote ``paths.artifacts_dir`` =
        ``artifacts``). Without a manifest — a run still in progress —
        the current default applies.
        """
        manifest = load_json_safe(run_dir / "run_manifest.json") or {}
        manifest_paths = manifest.get("paths", {}) or {}
        dirname = (
            manifest_paths.get("stage_outputs_dir")
            or manifest_paths.get("artifacts_dir")
            or STAGE_OUTPUTS_DIRNAME
        )
        return cls(run_dir / dirname)

    # -------------------------------------------------
    # Stage directory
    # -------------------------------------------------

    def stage_dir(self, stage_name: str) -> Path:
        """Return (and create) the canonical directory for a stage."""
        d = self.dir / stage_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    # -------------------------------------------------
    # Completion lifecycle
    # -------------------------------------------------

    def is_stage_completed(self, stage_name: str) -> bool:
        return (self.dir / stage_name / "_completed").exists()

    def mark_stage_completed(self, stage_name: str) -> None:
        (self.stage_dir(stage_name) / "_completed").write_text("done")

    # -------------------------------------------------
    # Artifact persistence
    # -------------------------------------------------

    def save_stage_artifacts(
        self, stage_name: str, artifacts: dict, row_keys: frozenset[str] | set[str] = frozenset(),
    ) -> Path:
        """Write each artifact of *artifacts* to the stage's directory, with ``_keys.json``.

        An artifact whose key is in *row_keys* (the stage's ``row_artifacts``)
        is written one record per line, ``<key>.jsonl`` — the shape labkit's
        recheck reads; every other one as an indented ``<key>.json``, or as
        ``<key>.txt`` when it is no JSON value.

        Raises:
            KeyError: A key in *row_keys* the stage did not return.
            TypeError: A row artifact that is no list of records (dicts).
        """
        missing = sorted(set(row_keys) - set(artifacts))
        if missing:
            raise KeyError(f"{stage_name}: row artifacts {missing} were not returned by the stage")
        stage_dir = self.stage_dir(stage_name)

        key_map = {}  # filename_stem -> original_key

        for key, val in artifacts.items():
            if key == "pipeline_data":
                continue

            safe_key = key.replace(".", "__dot__")
            key_map[safe_key] = key

            if key in row_keys:
                if not (isinstance(val, list) and all(isinstance(r, dict) for r in val)):
                    raise TypeError(f"{key} is a row artifact but no list of records: {type(val).__name__}")
                save_jsonl(val, stage_dir / f"{safe_key}.jsonl", sidecar_hash=False)
                continue
            try:
                save_json(val, stage_dir / f"{safe_key}.json")
            except TypeError:
                (stage_dir / f"{safe_key}.txt").write_text(str(val), encoding="utf-8")

        # Persist key mapping for round-trip fidelity
        if key_map:
            save_json(key_map, stage_dir / "_keys.json")

        return stage_dir

    @staticmethod
    def file_of_stored_key(stage_dir: Path, safe_key: str) -> Path | None:
        """The file holding the artifact stored under *safe_key* — the file stem
        from ``_keys.json`` (``rate__dot__answers``), not the logical key
        ``resolve_artifact_path`` takes (``rate.answers``): rows (``.jsonl``),
        a JSON value (``.json``) or text (``.txt``), None when none exists."""
        for suffix in (".jsonl", ".json", ".txt"):
            path = stage_dir / f"{safe_key}{suffix}"
            if path.exists():
                return path
        return None

    @staticmethod
    def read_artifact_file(path: Path) -> Any:
        """The artifact in *path*: a list of records for ``.jsonl``, the JSON value
        for ``.json``, the text otherwise."""
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line]
        if path.suffix == ".json":
            return json.loads(text)
        return text

    def resolve_artifact_path(self, stage_name: str, artifact_key: str) -> Path | None:
        """Return the on-disk path for an artifact by its logical key, or None."""
        stage_dir = self.dir / stage_name
        keys_path = stage_dir / "_keys.json"
        if not keys_path.exists():
            return None
        key_map = load_json(keys_path)
        for safe_key, original_key in key_map.items():
            if original_key == artifact_key:
                return self.file_of_stored_key(stage_dir, safe_key)
        return None

    def load_artifact(self, stage_name: str, artifact_key: str) -> Any:
        """Load a single artifact by its logical key, or None if missing."""
        path = self.resolve_artifact_path(stage_name, artifact_key)
        return None if path is None else self.read_artifact_file(path)

    def load_stage_artifacts(self, stage_name: str):
        stage_dir = self.dir / stage_name
        if not stage_dir.exists():
            return {}

        keys_path = stage_dir / "_keys.json"
        if not keys_path.exists():
            return {}
        key_map = load_json(keys_path)

        data = {}
        for safe_key, original_key in key_map.items():
            path = self.file_of_stored_key(stage_dir, safe_key)
            if path is not None:
                data[original_key] = self.read_artifact_file(path)
        return data
