"""The input files a composed config names, resolved as stagekit resolves them.

For the caller that records a run's inputs (a labkit run's ``data=``): the
files below, resolved as stagekit resolves them (``project_path``, the pin
store), so an inherited ``STAGEKIT_PROJECT_ROOT`` shows up as the other
checkout's path instead of passing unseen. It reads the config (and, for
preloads, the pin store); it is no monitor of the files a process opens,
and it claims no file beyond what it returns.

Not included, with why:

- the config YAML and ``.env`` stagekit composes the config from — they
  shape the config, which the caller records as such;
- ``published/pins.yaml`` itself — it only names the pinned run; the
  pinned artifact file it leads to is included, hash-checked against it
  when loaded;
- the LLM cache (``meta.cache_dir``) — a store of answers read and
  written per call, not a fixed input file;
- prompt and parser code, and files a topic's data loader or stage opens
  beyond the config keys ``config_input_paths`` lists.
"""

from pathlib import Path

from stagekit.config.classes import AppConfig
from stagekit.config.paths import project_path


def config_input_paths(cfg: AppConfig) -> dict[str, Path]:
    """The input files *cfg* names, by a name for each.

    Names: ``data.file_path``, ``data.dataset_path``, ``data.split_file``,
    ``pipeline.preload_artifacts.<artifact key>`` and
    ``pipeline.stages.<stage name>.<key>``. A name that is a config key
    holds that key's path; the others say which file they are.

    - ``data.mode == "file"``: ``data.file_path`` (main_pipeline loads it).
    - ``data.mode == "dataset"``: ``data.dataset_path``, resolved as
      preflight resolves it — the topic's data loader reads it, not
      stagekit, and may treat it as a logical name — and, unless
      ``data.split_id`` is ``no_split``, ``data.split_file``: the split file
      ``<data.split_dir>/<data.split_id>.json`` (``load_dataset``).
    - ``data.mode == "none"``: no data file.
    - Each ``pipeline.preload_artifacts`` entry: the artifact file in the run
      its pin names (``run.pins.resolve``; the executor loads it from there).
    - Each stage's declared input path keys (``input_path_keys``) present
      in its ``config_override`` — the paths ``PipelineStage.get_config``
      hands the stage. Output keys are written, not read, and are left out.

    A relative path is below the project root (``project_path``), an
    absolute one unchanged. Existence is not checked (preflight does).
    The stage registry must know the topics' stages (``compose_app_config``
    loads them).

    Raises:
        ValueError: For an unknown ``data.mode``, file mode without
            ``data.file_path``, dataset mode without ``data.split_id``, or a
            stage whose type the stage registry does not know.
        PinError: For a preload that is no ``pin:<coordinate>``, or names
            an artifact the pin lacks; ``PinNotFoundError`` for a
            coordinate with no pin.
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
            found["data.split_file"] = project_path(data.split_dir) / f"{data.split_id}.json"
    elif data.mode != "none":
        raise ValueError(f"data.mode {data.mode!r} is none of 'dataset', 'file', 'none'")

    from stagekit.pipeline.registry import get_stage_fn
    from stagekit.run import pins

    for artifact_key, spec in cfg.pipeline.preload_artifacts.items():
        pin = pins.resolve(pins.coordinate_from_spec(spec, artifact_key=artifact_key))
        found[f"pipeline.preload_artifacts.{artifact_key}"] = pins.artifact_path(pin, artifact_key)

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
