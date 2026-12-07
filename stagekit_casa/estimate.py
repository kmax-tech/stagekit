"""CASA probability estimation (§2.4): NLI over every revised context.

No LLM, no model YAML: the stage loads its own NLI checkpoint. The
revised context is the NLI premise and the argument's conclusion the
hypothesis; the label distribution per unit is the raw material for
``casa_score``. The NLI model name is declared config and therefore part
of the run identity — CASA used ``facebook/bart-large-mnli`` (footnote 6).
"""

import logging

from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.pipeline.registry import register_stage
from stagekit.stages.base import PipelineStage, StageContext, StageResult
from stagekit_casa.checks import artifact_prefix_errors, require_nli_labels
from stagekit_casa.nli_pairs import DEFAULT_NLI_MODEL
from stagekit_casa.schemas import CASA_UNIT_SCORES

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 16


@register_stage("casa_estimate")
class CasaEstimateStage(PipelineStage):
    """NLI(revised context -> conclusion) for every CASA unit; no LLM.

    Config keys:
        units_artifact: ``<stage>.units`` from casa_intervene (required).
        nli_model:      Hugging Face id (default facebook/bart-large-mnli).
                        Its labels must include ``entailment`` and
                        ``contradiction``; another naming is refused.
        batch_size:     Pairs per forward pass (default 16).
    """

    artifact_config_keys = ["units_artifact"]
    requires_data = False
    provides_artifacts = ["unit_scores"]
    artifact_schemas = {"unit_scores": CASA_UNIT_SCORES}
    required_config = ["units_artifact"]
    optional_config = ["nli_model", "batch_size"]

    @classmethod
    def check_stage_config(cls, stage_cfg: PipelineStageConfig, cfg: AppConfig) -> list[str]:
        errors = super().check_stage_config(stage_cfg, cfg)
        errors.extend(artifact_prefix_errors(stage_cfg, ["units_artifact"]))
        return errors

    def run(self, model, data, ctx: StageContext) -> StageResult:
        from stagekit_casa.nli_pairs import (
            score_pairs,  # heavy import kept off the module path
        )

        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        nli_model = co.get("nli_model", DEFAULT_NLI_MODEL)
        batch_size = int(co.get("batch_size", DEFAULT_BATCH_SIZE))

        key = co["units_artifact"]
        units = ctx.artifacts.get(key)
        if units is None:
            raise RuntimeError(
                f"{stage_name}: artifact '{key}' not found (available: {sorted(ctx.artifacts)})"
            )

        pairs = [(u["revised"], u["conclusion"]) for u in units]
        probs = score_pairs(pairs, model_name=nli_model, batch_size=batch_size)
        if probs:
            require_nli_labels(probs[0], where=f"{stage_name}: model '{nli_model}'")
        if len(probs) != len(units):
            raise RuntimeError(
                f"{stage_name}: NLI returned {len(probs)} results for {len(units)} units"
            )

        scores = [
            {"id": u["id"], "premise_index": u["premise_index"],
             "unit_index": u["unit_index"], "nli": p}
            for u, p in zip(units, probs)
        ]
        self.publish_output(ctx, stage_name, "unit_scores", scores)
        entail = [p.get("entailment", 0.0) for p in probs]
        metrics = {
            "count": len(scores),
            "nli_model": nli_model,
            "mean_entailment": round(sum(entail) / len(entail), 4) if entail else None,
        }
        return StageResult(
            metrics=metrics, artifacts={f"{stage_name}.unit_scores": scores}, data=data,
        )
