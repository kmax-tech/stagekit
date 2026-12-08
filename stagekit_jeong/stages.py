"""The three stages of the query chain: augment, query, classify.

Each stage reads only what the one before it wrote: ``jeong_augment``
reads the records and carries claim and premises on, the two later stages
read the upstream artifact. A call that fails or whose answer cannot be
read is a skip with its reason (id + reason), never a silent drop; a stage
that loses every record raises.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple

from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.pipeline.registry import register_stage
from stagekit.stages.artifact_schemas import PREDICTION_BATCH
from stagekit.stages.base import LLMWorkflowStage, StageContext, StageResult

# Helpers that are not CASA's own (skip counting, reading premises and
# claim from a record). They live in the CASA topic until they move into
# the framework (TODO.md); importing them loads none of CASA's extras.
from stagekit_casa.checks import count_reasons, failure_of, skip_metrics
from stagekit_casa.claims import given_context, given_parts
from stagekit_jeong.schemas import JEONG_AUGMENTATIONS, JEONG_QUERIES, JEONG_SKIPPED


class Variant(NamedTuple):
    """The prompts and the step-1 parser of one variant of the chain."""

    augment_prompt: str
    augment_parser: str
    query_prompt: str


#: variant (config key ``variant``) -> its instrument; step 3 is the same for both
VARIANTS: dict[str, Variant] = {
    "cg": Variant("jeong_cg_augment", "jeong_counterargument", "jeong_cg_query"),
    "ex": Variant("jeong_ex_augment", "jeong_explanation", "jeong_ex_query"),
}


def variant_errors(stage_cfg: PipelineStageConfig) -> list[str]:
    """One message if the stage's ``variant`` is not a key of ``VARIANTS``, else none."""
    variant = (stage_cfg.config_override or {}).get("variant")
    if variant in VARIANTS:
        return []
    return [f"stage '{stage_cfg.name}': variant must be one of {sorted(VARIANTS)}, got {variant!r}"]


def refuse_if_nothing_left(stage_name: str, n_input: int, kept: list, skipped: list[dict]) -> None:
    """Raise if there was input and every entry of it was skipped.

    Raises:
        RuntimeError: Naming the stage and the skip counts by reason.
    """
    if n_input and not kept:
        raise RuntimeError(
            f"{stage_name}: every record was skipped ({count_reasons(skipped)}) — nothing to measure"
        )


class _VariantStage(LLMWorkflowStage):
    """A stage whose prompt (and, in step 1, parser) follows from ``variant``.

    The instrument snapshot and the repro hash of a run name the prompts
    and parsers of its variant and no others (``configured_prompts``,
    ``configured_parsers``).
    """

    required_config = ["variant"]
    prompt_config_keys = ["variant"]

    @classmethod
    def check_stage_config(cls, stage_cfg: PipelineStageConfig, cfg: AppConfig) -> list[str]:
        return super().check_stage_config(stage_cfg, cfg) + variant_errors(stage_cfg)

    @classmethod
    def _variant(cls, config_override: Mapping[str, Any] | None) -> Variant | None:
        """The configured variant, or None when the key is missing or unknown
        (``check_stage_config`` reports that)."""
        name = (config_override or {}).get("variant")
        return VARIANTS.get(name) if isinstance(name, str) else None


@register_stage("jeong_augment")
class JeongAugmentStage(_VariantStage):
    """Step 1: the model writes a counterargument to, or an explanation of, each argument.

    Config keys:
        variant: ``cg`` (counterargument) or ``ex`` (explanation) (required).
        premises_field: Record key holding the premises, a list of
            strings (required). The prompt shows them joined by spaces.
        claim_field: Record key holding the claim, a string (required).
        background_field: Record key holding a text that sets the
            situation without being a premise (optional). The prompts
            have no field for it: it stands before the premises, as their
            first sentence, in all three steps. An empty string means the
            record has none. Not part of the source's prompts.

    Artifacts: ``augmentations`` (id, claim, premises, variant,
    augmentation; ``premises`` is the text the prompts show, background
    included) and ``skipped`` (id, reason: no_premise | llm_failed).

    Raises:
        ValueError: If a record lacks a configured field, its premises are
            not a list of non-empty strings, its claim is not a non-empty
            string, or its background is not a string.
        RuntimeError: If every record was skipped.
    """

    requires_data = True
    provides_artifacts = ["augmentations", "skipped"]
    artifact_schemas = {"augmentations": JEONG_AUGMENTATIONS, "skipped": JEONG_SKIPPED}
    required_config = ["variant", "premises_field", "claim_field"]
    optional_config = ["background_field"]
    parser_config_keys = ["variant"]

    @classmethod
    def configured_prompts(cls, config_override) -> list[str]:
        variant = cls._variant(config_override)
        return [variant.augment_prompt] if variant else []

    @classmethod
    def configured_parsers(cls, config_override) -> list[str]:
        variant = cls._variant(config_override)
        return [variant.augment_parser] if variant else []

    def run(self, model, data, ctx: StageContext) -> StageResult:
        data = self.resolve_data(data)
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        variant = VARIANTS[co["variant"]]

        background_field = co.get("background_field")
        tasks, skipped, n_with_background = [], [], 0
        for rec in data:
            premises, claim = given_parts(rec, co["premises_field"], co["claim_field"])
            if not premises:
                skipped.append({"id": rec["id"], "reason": "no_premise"})
                continue
            background = given_context(rec, background_field) if background_field else None
            n_with_background += background is not None
            shown = [background, *premises] if background else premises
            tasks.append({"claim": claim, "premises": " ".join(shown), "item_id": rec["id"]})

        results = self.run_llm_step(
            model, prompt=variant.augment_prompt, parser=variant.augment_parser,
            tasks=tasks, ctx=ctx, label="augment",
        )

        entries = []
        for task, r in zip(tasks, results, strict=True):
            if not r.success or not r.value:
                skipped.append({"id": task["item_id"], "reason": "llm_failed", **failure_of(r)})
                continue
            entries.append({
                "id": task["item_id"], "claim": task["claim"], "premises": task["premises"],
                "variant": co["variant"], "augmentation": r.value["augmentation"],
            })
        refuse_if_nothing_left(stage_name, len(data), entries, skipped)

        self.publish_output(ctx, stage_name, "augmentations", entries)
        metrics = {"count": len(entries), "n_input": len(data), "n_with_background": n_with_background,
                   **skip_metrics(skipped), **LLMCallResult.summarize(results)}
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.augmentations": entries, f"{stage_name}.skipped": skipped},
            data=data,
        )


def refuse_other_variant(stage_name: str, entries: list[dict], variant: str) -> None:
    """Raise if an upstream entry was written for another variant than this stage's.

    Raises:
        ValueError: Naming the stage, its variant and the first such entry.
    """
    for entry in entries:
        if entry["variant"] != variant:
            raise ValueError(
                f"{stage_name}: variant is {variant!r}, but the upstream entry {entry['id']!r} "
                f"was written for {entry['variant']!r}"
            )


@register_stage("jeong_query")
class JeongQueryStage(_VariantStage):
    """Step 2: one question about each argument, made from its augmentation.

    The classifier is later asked this question; it does not read the
    augmentation.

    Config keys:
        variant: As in the ``jeong_augment`` stage it depends on (required).

    Artifacts: ``queries`` (id, claim, premises, variant, query) and
    ``skipped`` (id, reason: llm_failed).

    Raises:
        ValueError: If an upstream entry was written for another variant.
        RuntimeError: If every entry was skipped.
    """

    requires_data = False
    _upstream_field = "augmentations"
    provides_artifacts = ["queries", "skipped"]
    artifact_schemas = {"queries": JEONG_QUERIES, "skipped": JEONG_SKIPPED}
    uses_parsers = ["jeong_query"]

    @classmethod
    def configured_prompts(cls, config_override) -> list[str]:
        variant = cls._variant(config_override)
        return [variant.query_prompt] if variant else []

    def run(self, model, data, ctx: StageContext) -> StageResult:
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        augmentations = self.resolve_upstream_artifact(ctx)
        refuse_other_variant(stage_name, augmentations, co["variant"])

        tasks = [{"claim": a["claim"], "premises": a["premises"], "augmentation": a["augmentation"],
                  "item_id": a["id"]} for a in augmentations]
        results = self.run_llm_step(
            model, prompt=VARIANTS[co["variant"]].query_prompt, parser="jeong_query",
            tasks=tasks, ctx=ctx, label="query",
        )

        entries, skipped = [], []
        for task, r in zip(tasks, results, strict=True):
            if not r.success or not r.value:
                skipped.append({"id": task["item_id"], "reason": "llm_failed", **failure_of(r)})
                continue
            entries.append({"id": task["item_id"], "claim": task["claim"], "premises": task["premises"],
                            "variant": co["variant"], "query": r.value["query"]})
        refuse_if_nothing_left(stage_name, len(augmentations), entries, skipped)

        self.publish_output(ctx, stage_name, "queries", entries)
        metrics = {"count": len(entries), "n_input": len(augmentations), **skip_metrics(skipped),
                   **LLMCallResult.summarize(results)}
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.queries": entries, f"{stage_name}.skipped": skipped},
            data=data,
        )


@register_stage("jeong_classify")
class JeongClassifyStage(LLMWorkflowStage):
    """Step 3: fallacy or non-fallacy, by the question; the same prompt for both variants.

    Artifacts: ``predictions`` (id, type: ``{"fallacy_status": "fallacy" |
    "non-fallacy"}``) and ``skipped`` (id, reason: llm_failed). An argument
    skipped in any of the three stages has no prediction; who scores the
    predictions decides how such an argument counts.

    Raises:
        RuntimeError: If every entry was skipped.
    """

    requires_data = False
    _upstream_field = "queries"
    provides_artifacts = ["predictions", "skipped"]
    artifact_schemas = {"predictions": PREDICTION_BATCH, "skipped": JEONG_SKIPPED}
    uses_prompts = ["jeong_classify"]
    uses_parsers = ["jeong_verdict"]

    def run(self, model, data, ctx: StageContext) -> StageResult:
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        queries = self.resolve_upstream_artifact(ctx)

        tasks = [{"claim": q["claim"], "premises": q["premises"], "query": q["query"], "item_id": q["id"]}
                 for q in queries]
        results = self.run_llm_step(
            model, prompt="jeong_classify", parser="jeong_verdict",
            tasks=tasks, ctx=ctx, label="classify",
        )

        predictions, skipped = [], []
        for task, r in zip(tasks, results, strict=True):
            if not r.success or not r.value:
                skipped.append({"id": task["item_id"], "reason": "llm_failed", **failure_of(r)})
                continue
            predictions.append({"id": task["item_id"], "type": r.value})
        refuse_if_nothing_left(stage_name, len(queries), predictions, skipped)

        self.publish_output(ctx, stage_name, "predictions", predictions)
        metrics = {"count": len(predictions), "n_input": len(queries), **skip_metrics(skipped),
                   **LLMCallResult.summarize(results)}
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.predictions": predictions, f"{stage_name}.skipped": skipped},
            data=data,
        )
