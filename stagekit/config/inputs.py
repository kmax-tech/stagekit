"""The input files a composed config makes stagekit read, resolved below the project root.

For the caller that records a run's inputs (a labkit run's ``data=``): it
hands over exactly the files stagekit reads, resolved as stagekit resolves
them (``project_path``), so an inherited ``STAGEKIT_PROJECT_ROOT`` shows up
as the other checkout's path instead of passing unseen. It reads the config
only; it is no monitor of the files a process opens. Not included: the
config files and ``.env`` stagekit composes the config from, prompt and
parser code, and files a topic's data loader or stage reads beyond the
config keys below.
"""

from pathlib import Path

from stagekit.config.classes import AppConfig
from stagekit.config.paths import project_path


def config_input_paths(cfg: AppConfig) -> dict[str, Path]:
    """The input files *cfg* makes stagekit read, by the config key that names each.

    A key names the setting that selects the file; the value is the file.

    - ``data.mode == "file"``: ``data.file_path`` (main_pipeline loads it).
    - ``data.mode == "dataset"``: ``data.dataset_path`` (the topic's data
      loader reads it; resolved as preflight resolves it) and, unless
      ``data.split_id`` is ``no_split``, the split file
      ``<data.split_dir>/<data.split_id>.json`` under the key
      ``data.split_id`` (``load_dataset``).
    - ``data.mode == "none"``: no data file.
    - Each stage's declared input path keys (``input_path_keys``) present
      in its ``config_override``, under ``pipeline.stages.<name>.<key>`` —
      the paths ``PipelineStage.get_config`` hands the stage. Output keys
      are written, not read, and are left out.

    A relative path is below the project root (``project_path``), an
    absolute one unchanged. Existence is not checked (preflight does).
    The stage registry must know the topics' stages (``compose_app_config``
    loads them).

    Raises:
        ValueError: For an unknown ``data.mode``, file mode without
            ``data.file_path``, dataset mode without ``data.split_id``, or a
            stage whose type the stage registry does not know.
        ProjectRootError: For a relative path when there is no project root.
        ProjectRootChangedError: If ``STAGEKIT_PROJECT_ROOT`` changed after
            the root was fixed.
    """
    found: dict[str, Path] = {}
    data = cfg.data
    if data.mode == "file":
        if not data.file_path:
            raise ValueError("data.mode 'file' requires data.file_path")
        found["data.file_path"] = project_path(data.file_path)
    elif data.mode == "dataset":
        if not data.split_id:
            raise ValueError("data.mode 'dataset' requires data.split_id ('no_split' for none)")
        found["data.dataset_path"] = project_path(data.dataset_path)
        if data.split_id != "no_split":
            found["data.split_id"] = project_path(data.split_dir) / f"{data.split_id}.json"
    elif data.mode != "none":
        raise ValueError(f"data.mode {data.mode!r} is none of 'dataset', 'file', 'none'")

    from stagekit.pipeline.registry import get_stage_fn

    for stage in cfg.pipeline.stages:
        stage_type = stage.stage_type or stage.name
        try:
            stage_cls = get_stage_fn(stage_type)
        except ValueError as e:
            raise ValueError(f"stage '{stage.name}': type '{stage_type}' is not in the stage registry") from e
        override = stage.config_override or {}
        for key in sorted(stage_cls.input_path_keys()):
            if override.get(key):
                found[f"pipeline.stages.{stage.name}.{key}"] = project_path(override[key])
    return found
