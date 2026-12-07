"""Helpers the CASA stages share: a config check, the skip count and refusal, the NLI label check."""

from stagekit.config.classes import PipelineStageConfig
from stagekit.models.base import LLMCallResult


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


def skip_metrics(skipped: list[dict]) -> dict:
    """The two metric entries every CASA stage reports about its skips."""
    return {"skipped_total": len(skipped), "skipped_by_reason": count_reasons(skipped)}


def failure_of(result: LLMCallResult) -> dict[str, str | None]:
    """What a skip record keeps of a failed call, so the skip says why.

    Returns:
        ``error_type`` (``parse_failure``: the answer came and could not
        be read; any other value: no usable answer came, e.g. ``timeout``)
        and ``error``, the last message. Both None when the call succeeded
        with an empty value.
    """
    return {"error_type": result.error_type, "error": result.error}


#: The two labels CASA's vote and its estimand read (MNLI names, lowercased).
REQUIRED_NLI_LABELS = ("contradiction", "entailment")


def require_nli_labels(nli: dict[str, float], *, where: str) -> None:
    """Refuse an NLI result that lacks the labels the scoring reads.

    A checkpoint whose labels are named otherwise (``LABEL_0`` ...) would
    count as zero entailment and zero contradiction in every unit, and the
    vote's tiebreak would then call every argument sufficient.

    Raises:
        RuntimeError: Naming *where* the result came from and its labels.
    """
    missing = [label for label in REQUIRED_NLI_LABELS if label not in nli]
    if missing:
        raise RuntimeError(
            f"{where}: NLI result lacks the labels {missing} (has: {sorted(nli)}); "
            f"CASA's scoring needs an MNLI-style model with the labels {list(REQUIRED_NLI_LABELS)}"
        )
