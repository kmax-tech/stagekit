"""Two helpers every CASA stage shares: a config check and the skip count."""

from stagekit.config.classes import PipelineStageConfig


def artifact_prefix_errors(stage_cfg: PipelineStageConfig, keys: list[str]) -> list[str]:
    """Config-named artifacts must come from a declared dependency.

    The DAG build only checks ``_upstream_field``; a typo in a
    ``*_artifact`` key would otherwise fail mid-run.

    Returns:
        One message per key in *keys* whose value names a stage that is
        not in ``depends_on``; unset keys are not reported.
    """
    errors = []
    co = stage_cfg.config_override or {}
    deps = set(stage_cfg.depends_on or [])
    for key in keys:
        value = co.get(key)
        if value is None:
            continue
        producer = str(value).split(".", 1)[0]
        if producer not in deps:
            errors.append(
                f"stage '{stage_cfg.name}': {key}={value!r} names stage "
                f"'{producer}', which is not in depends_on {sorted(deps)}"
            )
    return errors


def count_reasons(skipped: list[dict]) -> dict[str, int]:
    """Skip records -> ``{reason: count}``."""
    counts: dict[str, int] = {}
    for s in skipped:
        counts[s["reason"]] = counts.get(s["reason"], 0) + 1
    return counts
