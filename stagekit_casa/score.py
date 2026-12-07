"""CASA verdicts and diagnostics: units -> premise -> item, plus the readout.

Pure compute, no model. Ported from the lab scorer (counterfactual-worlds
06-casa-repro: ``casa.py::vote_prediction`` / ``score_argument`` and the
diagnostics of ``analysis/story-ausbeute.py``), every knob declared.

Two aggregations, both the paper's own at two different places:
``ps_mean`` — the estimand, mean P(entailment) over a premise's units
(§2.2); ``pred_vote`` — the decision rule, majority over argmax labels
(§3.2). What the paper leaves open is how to combine premises (§2.5 only
says each is checked); ``premise_rule`` makes that choice a parameter:
``any_insufficient`` (CASA's released code: one failing premise fails the
argument) or ``majority`` over the premise votes.

Names, where they could be misread. ``ps_mean`` stands at two levels: in
``per_premise`` it is the estimand above; on the item it is the mean of
those per-premise values (``ps_min`` their minimum). The verdict
``pred_vote`` reads neither — it comes from the votes — so a threshold
fitted on the item's ``ps_mean`` is a second decision rule, not a tuned
version of CASA's. In the metric names ``premise_stages``,
``stages_short``, ``stages_duplicate_context`` and
``stages_negation_unchanged``, a "stage" is one (argument, premise) pair,
the unit CASA samples contexts for — not a pipeline stage. The names are
those of the lab run and of the registered protocol in fallacy-detection
(PROTOCOL-casa-repro.md), which is why they are kept.

Two denominators in the metrics: a scoring stage fed ``predictions``
(fallacy-detection: ``eval_predictions``) scores the items
that got a verdict (lab convention, n=196 on BIG-bench); ``*_all_items``
here counts skipped items as wrong (the paper scores every item).
"""

import logging
import re
from pathlib import Path

from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.pipeline.registry import register_stage
from stagekit.stages.artifact_schemas import PREDICTION_BATCH
from stagekit.stages.base import PipelineStage, StageContext, StageResult
from stagekit.stages.canonical.schema import get_binary_label
from stagekit_casa.checks import artifact_prefix_errors, count_reasons, require_nli_labels
from stagekit_casa.schemas import CASA_SCORES, CASA_SKIPPED

logger = logging.getLogger(__name__)

PREMISE_RULES = ("any_insufficient", "majority")
DEFAULT_PREMISE_RULE = "any_insufficient"

#: What happens to an argument when one of its premises has no unit left
#: (negation failed, no context sampled, every revision failed).
#: ``skip_item``: the argument gets no verdict — under ``any_insufficient``
#: the missing premise could be the one that fails it. ``score_rest``: the
#: verdict comes from the premises that have units (the released code and
#: the lab run). Either way the metrics count such arguments.
MISSING_PREMISE_MODES = ("skip_item", "score_rest")
DEFAULT_MISSING_PREMISE = "skip_item"

#: CASA's verdicts -> the canonical binary label (fallacy = insufficient, §3.1).
VERDICT_TO_STATUS = {"insufficient": "fallacy", "sufficient": "non-fallacy"}

# ── diagnostics (lab: analysis/story-ausbeute.py) ─────────────────────
#: Share of premise tokens that must appear in the revision for Table 8
#: to count as followed.
PREMISE_COVERAGE = 0.8
#: A prompt label that survived into the revision (a parser rest).
PARSER_PREFIX = re.compile(r"^(revised\s+text|text|revised)\s*:", re.IGNORECASE)
# Marker lists are OUR setting, not the paper's: Liu et al. give only
# "Despite being an alcoholic" as an example (Fig. 1 / §2.3). Whoever cites
# these rates cites this list.
CONCESSIVE = re.compile(
    r"\b(despite|although|even though|though|nevertheless|nonetheless|however"
    r"|whereas|in spite of|on the other hand)\b", re.IGNORECASE)
ADVERSATIVE = re.compile(r"\b(but|yet)\b", re.IGNORECASE)
HEDGE = re.compile(
    r"\b(may|might|could|perhaps|possibly|potentially|seems?|appears?"
    r"|arguably|somewhat|relatively|not necessarily)\b", re.IGNORECASE)


# ── pure functions ────────────────────────────────────────────────────

def argmax_label(nli: dict[str, float]) -> str:
    return max(nli, key=lambda label: nli[label])


def vote_prediction(nli_results: list[dict[str, float]]) -> str:
    """CASA's decision rule: majority over argmax labels, prob-sum tiebreak."""
    labels = [argmax_label(r) for r in nli_results]
    contra, entail = labels.count("contradiction"), labels.count("entailment")
    if contra > entail:
        return "insufficient"
    if entail > contra:
        return "sufficient"
    s_contra = sum(r.get("contradiction", 0.0) for r in nli_results)
    s_entail = sum(r.get("entailment", 0.0) for r in nli_results)
    return "insufficient" if s_contra > s_entail else "sufficient"


def score_premise(nli_results: list[dict[str, float]]) -> dict:
    """``ps_mean`` (§2.2) and ``pred_vote`` (§3.2) for one premise's units."""
    return {
        "ps_mean": round(sum(r.get("entailment", 0.0) for r in nli_results) / len(nli_results), 4),
        "pred_vote": vote_prediction(nli_results),
        "n_units": len(nli_results),
    }


def combine_premises(per_premise: list[dict], rule: str, all_nli: list[dict[str, float]]) -> str:
    """The argument's verdict from its premises' verdicts.

    ``any_insufficient``: one failing premise fails the argument (the
    released code). ``majority``: majority over premise votes, ties broken
    by the vote over ALL units of the argument.
    """
    votes = [p["pred_vote"] for p in per_premise]
    if rule == "any_insufficient":
        return "insufficient" if "insufficient" in votes else "sufficient"
    if rule == "majority":
        n_insuff = votes.count("insufficient")
        n_suff = votes.count("sufficient")
        if n_insuff != n_suff:
            return "insufficient" if n_insuff > n_suff else "sufficient"
        return vote_prediction(all_nli)
    raise ValueError(f"unknown premise_rule {rule!r} (valid: {PREMISE_RULES})")


def _tokens(s: str) -> set[str]:
    return {t for t in re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split() if t}


def _markers(pattern: re.Pattern, text: str) -> set[str]:
    return {m.group(0).lower() for m in pattern.finditer(text or "")}


def introduces(pattern: re.Pattern, context: str, revised: str) -> bool:
    """Does the revision bring a marker the context did not have?"""
    return bool(_markers(pattern, revised) - _markers(pattern, context))


def diagnostics(units: list[dict], scores_by_key: dict) -> dict:
    """The lab's story diagnostics as flat metrics, over the scored units.

    Yield and short stages say how many contexts the sampling actually
    delivered; empty interventions (revision == context) and duplicate
    contexts say where n=3 is nominal; premise_missing counts Table 8 not
    followed; parser_prefix_rest is a label that reached the NLI; the
    connector rates come with their own null condition (contradiction
    rate with vs. without a newly introduced concessive).
    """
    by_stage: dict[tuple, list[dict]] = {}
    for u in units:
        by_stage.setdefault((u["id"], u["premise_index"]), []).append(u)

    stages = len(by_stage)
    expected = sum(us[0]["n_requested"] for us in by_stage.values())
    short = sum(1 for us in by_stage.values() if len(us) < us[0]["n_requested"])
    dup = sum(
        1 for us in by_stage.values()
        if len({u["context"].strip() for u in us}) < len(us)
    )
    unchanged = sum(1 for us in by_stage.values() if us[0].get("neg_premise_unchanged"))
    conclusions_unchanged = len({u["id"] for u in units if u.get("neg_conclusion_unchanged")})

    empty = missing = prefix = conc = advers = hedge = 0
    contra_with = [0, 0]      # units, contradictions — new concessive
    contra_without = [0, 0]
    for u in units:
        ctx_text, rev = u["context"].strip(), u["revised"].strip()
        if rev == ctx_text:
            empty += 1
        if PARSER_PREFIX.match(rev):
            prefix += 1
        premise = _tokens(u["premise"])
        if premise and len(premise & _tokens(rev)) / len(premise) < PREMISE_COVERAGE:
            missing += 1
        new_conc = introduces(CONCESSIVE, ctx_text, rev)
        conc += new_conc
        advers += introduces(ADVERSATIVE, ctx_text, rev)
        hedge += introduces(HEDGE, ctx_text, rev)
        nli = scores_by_key.get((u["id"], u["premise_index"], u["unit_index"]))
        if nli:
            slot = contra_with if new_conc else contra_without
            slot[0] += 1
            slot[1] += argmax_label(nli) == "contradiction"

    n = len(units)

    def rate(num, den):
        return round(num / den, 4) if den else None

    return {
        "units": n,
        "premise_stages": stages,
        "units_expected": expected,
        "unit_yield": rate(n, expected),
        "stages_short": short,
        "stages_duplicate_context": dup,
        "stages_negation_unchanged": unchanged,
        "items_conclusion_negation_unchanged": conclusions_unchanged,
        "empty_interventions": empty,
        "premise_missing": missing,
        "parser_prefix_rest": prefix,
        "concessive_introduced": conc,
        "adversative_introduced": advers,
        "hedge_introduced": hedge,
        "contradiction_rate_with_new_concessive": rate(contra_with[1], contra_with[0]),
        "contradiction_rate_without_new_concessive": rate(contra_without[1], contra_without[0]),
    }


def macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    """Macro-F1 over the two classes, no dependency."""
    f1s = []
    for cls in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return sum(f1s) / len(f1s)


def write_stories(claims: list[dict], units: list[dict], scores_by_key: dict,
                  items: list[dict], path: Path, title: str) -> Path:
    """Readable transcript of every unit, next to the machine-readable artifacts.

    Nobody reads JSON; this is what one looks at to judge whether the
    sampled contexts and the intervention are sane (raw-output duty).
    """
    by_item: dict[str, dict] = {i["id"]: i for i in items}
    lines = [f"# CASA stories — {title}", "",
             "Per argument: the contexts sampled for ¬premise ∧ ¬conclusion, their",
             "revision under do(X=1), and the NLI verdict on the revision.", ""]
    for c in claims:
        item = by_item.get(c["id"])
        head = f"## {c['id']}"
        if item:
            head += f" · pred: {item['pred_vote']} · ps_mean: {item['ps_mean']}"
        else:
            head += " · (no verdict)"
        lines += [head, "", f"**Argument** {c['text']}", "",
                  f"- **Conclusion** (#{c['conclusion_index'] + 1}): {c['conclusion']}", ""]
        for j, premise in enumerate(c["premises"]):
            us = [u for u in units if u["id"] == c["id"] and u["premise_index"] == j]
            flag = " · negation UNCHANGED" if us and us[0].get("neg_premise_unchanged") else ""
            neg = us[0]["neg_premise"] if us else "—"
            lines += [f"### Premise {j + 1}: {premise}",
                      f"*¬premise: {neg}{flag} · units: {len(us)}*", ""]
            for u in us:
                nli = scores_by_key.get((u["id"], j, u["unit_index"]), {})
                lines += [f"**Context {u['unit_index'] + 1}** (¬P ∧ ¬C)", f"> {u['context']}", "",
                          "**Revised** (do(X=1))", f"> {u['revised'] or '(empty)'}", ""]
                if nli:
                    lines.append(
                        "`" + " · ".join(f"{k} {v:.3f}" for k, v in sorted(nli.items())) + "`")
                    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ── stage ─────────────────────────────────────────────────────────────

@register_stage("casa_score")
class CasaScoreStage(PipelineStage):
    """CASA verdicts (ps_mean, pred_vote) per item + diagnostics + stories.md.

    Config keys:
        claims_artifact, units_artifact, scores_artifact: producer keys (required).
        premise_rule: any_insufficient (CASA's code, default) | majority.
        missing_premise: skip_item (default) | score_rest — what an argument
            gets when one of its premises has no unit (``MISSING_PREMISE_MODES``).
    Artifacts: ``predictions`` (a verdict per scored argument, as
    ``fallacy_status``), ``casa_scores`` and ``skipped`` (id, reason:
    no_units | premise_without_units, the latter with ``premise_indices``).

    Raises:
        RuntimeError: If a unit has no NLI score, an NLI score lacks the
            labels ``entailment`` and ``contradiction``, or no argument
            received a verdict.
    """

    artifact_config_keys = ["claims_artifact", "units_artifact", "scores_artifact"]
    requires_data = True
    provides_artifacts = ["predictions", "casa_scores", "skipped"]
    publishes = {"casa_scores": "casa_scores.json"}
    artifact_schemas = {"predictions": PREDICTION_BATCH, "casa_scores": CASA_SCORES,
                        "skipped": CASA_SKIPPED}
    required_config = ["claims_artifact", "units_artifact", "scores_artifact"]
    optional_config = ["premise_rule", "missing_premise"]

    @classmethod
    def check_stage_config(cls, stage_cfg: PipelineStageConfig, cfg: AppConfig) -> list[str]:
        errors = super().check_stage_config(stage_cfg, cfg)
        errors.extend(artifact_prefix_errors(
            stage_cfg, ["claims_artifact", "units_artifact", "scores_artifact"],
        ))
        rule = (stage_cfg.config_override or {}).get("premise_rule")
        if rule is not None and rule not in PREMISE_RULES:
            errors.append(
                f"stage '{stage_cfg.name}': premise_rule {rule!r} not in {PREMISE_RULES}"
            )
        mode = (stage_cfg.config_override or {}).get("missing_premise")
        if mode is not None and mode not in MISSING_PREMISE_MODES:
            errors.append(
                f"stage '{stage_cfg.name}': missing_premise {mode!r} not in {MISSING_PREMISE_MODES}"
            )
        return errors

    def run(self, model, data, ctx: StageContext) -> StageResult:
        data = self.resolve_data(data)
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        rule = co.get("premise_rule", DEFAULT_PREMISE_RULE)
        missing_premise = co.get("missing_premise", DEFAULT_MISSING_PREMISE)

        claims = self._artifact(ctx, co["claims_artifact"], stage_name)
        units = self._artifact(ctx, co["units_artifact"], stage_name)
        unit_scores = self._artifact(ctx, co["scores_artifact"], stage_name)

        scores_by_key = {
            (s["id"], s["premise_index"], s["unit_index"]): s["nli"] for s in unit_scores
        }
        missing = [u for u in units if (u["id"], u["premise_index"], u["unit_index"]) not in scores_by_key]
        if missing:
            raise RuntimeError(
                f"{stage_name}: {len(missing)}/{len(units)} units have no NLI score "
                f"(first: {missing[0]['id']}|p{missing[0]['premise_index']})"
            )

        if unit_scores:
            require_nli_labels(unit_scores[0]["nli"], where=f"{stage_name}: {co['scores_artifact']}")

        items, predictions, skipped = [], [], []
        n_unscored_premise = 0
        for c in claims:
            per_premise = []
            all_nli = []
            without_units: list[int] = []
            for j, premise in enumerate(c["premises"]):
                stage_units = [u for u in units if u["id"] == c["id"] and u["premise_index"] == j]
                if not stage_units:
                    without_units.append(j)
                    continue
                nli = [scores_by_key[(u["id"], u["premise_index"], u["unit_index"])]
                       for u in stage_units]
                per_premise.append({"premise_index": j, "premise": premise,
                                    "n_requested": stage_units[0]["n_requested"],
                                    **score_premise(nli)})
                all_nli.extend(nli)
            if not per_premise:
                skipped.append({"id": c["id"], "reason": "no_units"})
                continue
            if without_units:
                n_unscored_premise += 1
                if missing_premise == "skip_item":
                    skipped.append({"id": c["id"], "reason": "premise_without_units",
                                    "premise_indices": without_units})
                    continue
            verdict = combine_premises(per_premise, rule, all_nli)
            items.append({
                "id": c["id"],
                "ps_mean": round(sum(p["ps_mean"] for p in per_premise) / len(per_premise), 4),
                "ps_min": min(p["ps_mean"] for p in per_premise),
                "pred_vote": verdict,
                "n_premises": len(c["premises"]),
                "n_premises_scored": len(per_premise),
                "per_premise": per_premise,
            })
            predictions.append({"id": c["id"], "type": {"fallacy_status": VERDICT_TO_STATUS[verdict]}})

        if claims and not items:
            raise RuntimeError(f"{stage_name}: no item received a verdict")

        write_stories(
            claims, units, scores_by_key, items, ctx.stage_dir / "stories.md",
            f"{ctx.cfg.meta.experiment_name} · {ctx.cfg.data.data_name}",
        )
        self.publish_output(ctx, stage_name, "casa_scores", items)

        metrics = {
            "count": len(items),
            "premise_rule": rule,
            "n_items_input": len(data),
            "n_items_with_claims": len(claims),
            "missing_premise": missing_premise,
            "skipped_no_units": sum(1 for s in skipped if s["reason"] == "no_units"),
            "skipped_by_reason": count_reasons(skipped),
            "items_with_unscored_premise": n_unscored_premise,
            "pred_insufficient": sum(1 for i in items if i["pred_vote"] == "insufficient"),
            **self._all_items_metrics(data, predictions),
            **diagnostics(units, scores_by_key),
        }
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.predictions": predictions,
                       f"{stage_name}.casa_scores": items,
                       f"{stage_name}.skipped": skipped},
            data=data,
        )

    @staticmethod
    def _artifact(ctx: StageContext, key: str, stage_name: str):
        value = ctx.artifacts.get(key)
        if value is None:
            raise RuntimeError(
                f"{stage_name}: artifact '{key}' not found (available: {sorted(ctx.artifacts)})"
            )
        return value

    @staticmethod
    def _all_items_metrics(data: list[dict], predictions: list[dict]) -> dict:
        """The second denominator: every gold-labelled item, skips count as wrong.

        An item whose label cannot be read (none, or a value outside the
        binary scheme) is in neither denominator; ``n_items_unlabelled``
        says how many there are.
        """
        pred_by_id = {p["id"]: get_binary_label(p["type"]) for p in predictions}
        y_true, y_pred = [], []
        n_unlabelled = 0
        for rec in data:
            try:
                gold = get_binary_label(rec.get("labels", {}))
            except (KeyError, ValueError):
                n_unlabelled += 1
                continue
            y_true.append(gold)
            y_pred.append(pred_by_id.get(rec["id"], 1 - gold))
        if not y_true:
            return {"n_items_all": 0, "n_items_unlabelled": n_unlabelled}
        acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
        return {
            "n_items_all": len(y_true),
            "n_items_unlabelled": n_unlabelled,
            "n_items_scored": sum(1 for rec in data if rec.get("id") in pred_by_id),
            "accuracy_all_items": round(acc, 4),
            "macro_f1_all_items": round(macro_f1(y_true, y_pred), 4),
        }
