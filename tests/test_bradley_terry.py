"""Bradley-Terry in the core: order-corrected preferences of pairwise_choice rows -> log-strengths per group.

Hand-checked values: two options, the first chosen in both orders, prior
0.5 -> win mass 1.5 against 0.5, so s_1 / s_2 = 3 and the log-strengths,
normalised to sum 0, are +-ln(3)/2 = +-0.5493.
"""

import math

import pytest

from stagekit.analysis.bradley_terry import (
    bradley_terry,
    fold_orders,
    strengths_by_group,
)
from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.stages.base import StageContext


def _row(group, first, second, order, chosen):
    return {"form": group, "first": first, "second": second, "order": order, "chosen": chosen}


def test_two_options_one_always_chosen_give_plus_minus_half_log_three():
    strengths = bradley_terry(["c1", "n1"], {("c1", "n1"): 1.5, ("n1", "c1"): 0.5}, iters=200, prior=0.0)
    assert strengths["c1"] == pytest.approx(math.log(3) / 2)
    assert strengths["n1"] == pytest.approx(-math.log(3) / 2)


def test_the_prior_keeps_an_option_that_wins_everything_finite():
    """Without pseudo-ties an option that wins every comparison diverges."""
    strengths = bradley_terry(["c1", "n1"], {("c1", "n1"): 1.0}, iters=200, prior=0.5)
    assert strengths["c1"] == pytest.approx(math.log(3) / 2)
    assert sum(strengths.values()) == pytest.approx(0.0)


def test_the_fold_cancels_a_pure_position_preference():
    """Slot A chosen in both orders is the first option once and the second
    once: no preference between the options."""
    rows = [_row("l", "c1", "n1", "lr", "first"), _row("l", "c1", "n1", "rl", "second")]
    prefs, dropped = fold_orders(rows, group_by=["form"])
    assert prefs == {(("l",), "c1", "n1"): 0.5}
    assert dropped == []


def test_a_pair_with_one_order_unreadable_is_dropped_and_named():
    rows = [_row("l", "c1", "n1", "lr", "first"), _row("l", "c1", "n1", "rl", None),
            _row("l", "c1", "n2", "lr", "first"), _row("l", "c1", "n2", "rl", "first")]
    prefs, dropped = fold_orders(rows, group_by=["form"])
    assert prefs == {(("l",), "c1", "n2"): 1.0}
    assert dropped == [(("l",), "c1", "n1")]


def test_a_tie_is_refused_by_the_fold_and_not_counted_as_a_loss_of_the_first_option():
    """``pairwise_choice`` writes ``chosen`` "tie" for a third answer; the fold has no rule for it."""
    rows = [{**_row("l", "c1", "n1", "lr", "tie"), "id": "r1"}, _row("l", "c1", "n1", "rl", "first")]
    with pytest.raises(ValueError, match=r"r1.*'tie'.*'first' or 'second'"):
        fold_orders(rows, group_by=["form"])


def test_strengths_are_fitted_per_group():
    rows = [_row(g, "c1", "n1", order, chosen)
            for g, chosen_lr, chosen_rl in (("l", "first", "first"), ("g", "second", "second"))
            for order, chosen in (("lr", chosen_lr), ("rl", chosen_rl))]
    out, dropped = strengths_by_group(rows, group_by=["form"], iters=200, prior=0.5)
    assert dropped == []
    by = {(r["form"], r["option"]): r["log_strength"] for r in out}
    assert by[("l", "c1")] == pytest.approx(math.log(3) / 2)
    assert by[("g", "c1")] == pytest.approx(-math.log(3) / 2)
    assert {r["n_pairs"] for r in out} == {1}


def test_the_stage_reads_the_upstream_choices_and_writes_strength_rows(tmp_path):
    from stagekit.stages.pairwise import BradleyTerryStage

    rows = [_row("l", "c1", "n1", "lr", "first"), _row("l", "c1", "n1", "rl", "first")]
    stage_cfg = PipelineStageConfig(name="rank", stage_type="bradley_terry", depends_on=["rate"],
                                    config_override={"group_by": ["form"], "iters": 200, "prior": 0.5})
    ctx = StageContext(cfg=AppConfig(), artifacts={"rate.choices": rows}, stage_cfg=stage_cfg, stage_dir=tmp_path)
    result = BradleyTerryStage().run(None, None, ctx)
    strengths = {r["option"]: r["log_strength"] for r in result.artifacts["rank.strengths"]}
    assert strengths["c1"] == pytest.approx(math.log(3) / 2)
    assert result.metrics == {"groups": 1, "options": 2, "pairs": 1, "pairs_dropped": 0}
    assert BradleyTerryStage.row_artifacts == ["strengths"]


def test_the_stage_needs_iters_and_prior_named():
    """Both move the numbers, so they stand in the config (and its hash)."""
    from stagekit.stages.pairwise import BradleyTerryStage

    stage_cfg = PipelineStageConfig(name="rank", stage_type="bradley_terry", depends_on=["rate"],
                                    config_override={"group_by": ["form"]})
    errors = BradleyTerryStage.check_stage_config(stage_cfg, AppConfig())
    assert any("requires 'iters'" in e for e in errors) and any("requires 'prior'" in e for e in errors)
