import json

import numpy as np
import pytest

from experiments import ablate_inventory_economics as ablation


def agent_metrics(profit=100.0, stockout=10.0, stockout_pp=None, orders=None):
    return {
        "reference_profit_mean": profit,
        "stockout_units_mean": stockout,
        "stockout_units_pp_mean": stockout_pp or [2.0] * 5,
        "mean_order_qty_pp": orders or [1.0] * 5,
    }


def candidate(shortage=0.10, margin=0.0148, **agent_overrides):
    agents = {
        name: agent_metrics(**agent_overrides.get(name, {}))
        for name in ablation.AGENTS
    }


def run_metrics(train_seed, validation_seed, **overrides):
    return {
        "train_seed": train_seed,
        "validation_seed": validation_seed,
        "weeks": 52,
        "metrics": agent_metrics(**overrides),
    }


def paired_candidate(shortage=0.10, margin=0.0148, overrides=None):
    overrides = overrides or {}
    agents = {}
    for name in ablation.AGENTS:
        runs = [
            run_metrics(train_seed, validation_seed, **overrides.get((name, train_seed, validation_seed), {}))
            for train_seed in ablation.CALIBRATION_TRAIN_SEEDS
            for validation_seed in ablation.CALIBRATION_VALIDATION_SEEDS
        ]
        agents[name] = {"runs": runs, "aggregate": ablation._aggregate([run["metrics"] for run in runs])}
    return {
        "shortage_penalty_rate": shortage,
        "margin_bonus_weight": margin,
        "agents": agents,
    }
    return {
        "shortage_penalty_rate": shortage,
        "margin_bonus_weight": margin,
        "agents": agents,
    }


def test_parameter_grid_is_exact_cartesian_product():
    grid = ablation.parameter_grid()
    assert len(grid) == 9
    assert {(item["shortage_penalty_rate"], item["margin_bonus_weight"]) for item in grid} == {
        (shortage, margin)
        for shortage in (0.05, 0.10, 0.20)
        for margin in (0.0, 0.0148, 0.0296)
    }


def test_seed_roles_are_disjoint_and_calibration_requests_never_use_holdout():
    ablation.validate_seed_roles()
    requests = ablation.calibration_requests()
    called_seeds = {request["train_seed"] for request in requests} | {
        request["validation_seed"] for request in requests
    }
    assert called_seeds.isdisjoint(ablation.LOCKED_HOLDOUT_SEEDS)
    assert len(requests) == 9 * len(ablation.AGENTS) * 3 * 3


def test_summary_recomputes_reference_profit_at_fixed_ten_percent():
    records = [{
        "revenue": 1_000.0,
        "procurement": 300.0,
        "storage": 100.0,
        "shortage": 999_999.0,
        "total_cost": 1_000_399.0,
        "stockout_units": 3,
        "stockout_units_pp": [1, 0, 0, 0, 2],
        "order_qty": [1, 2, 3, 4, 5],
        "retail_m2_pct": 90.0,
        "order_clipped_by_footprint": True,
    }] * 52
    summary = ablation.summarize_records(records, purchase_cost=np.array([100, 200, 300, 400, 500]))
    # Fixed reference shortage = 1*100*.1 + 2*500*.1 = 110 per week.
    assert summary["reference_profit_mean"] == pytest.approx(1_000 - 300 - 100 - 110)
    assert summary["candidate_profit_mean"] == pytest.approx(1_000 - 1_000_399)
    assert summary["weeks"] == 52


def test_summary_rejects_partial_or_53_period_episode():
    with pytest.raises(ValueError, match="52"):
        ablation.summarize_records([])
    with pytest.raises(ValueError, match="52"):
        ablation.summarize_records([{}] * 53)


def test_guardrails_are_per_seed_pair_agent_and_product():
    control = paired_candidate(margin=0.0)
    regressed = paired_candidate(
        overrides={
            ("q_learning", 1101, 2101): {"profit": 98.0},
            ("sarsa", 1102, 2102): {"stockout_pp": [2, 2, 2, 2, 4]},
        }
    )
    assessment = ablation.assess_candidate(regressed, control)
    assert assessment["eligible"] is False
    assert assessment["agents"]["q_learning"]["all_pairs_pass"] is False
    assert assessment["agents"]["sarsa"]["all_pairs_pass"] is False
    assert len(assessment["agents"]["sac"]["pairs"]) == 9


def test_each_shortage_rate_uses_its_matching_zero_margin_control():
    cells = [
        paired_candidate(shortage=0.05, margin=0.0),
        paired_candidate(shortage=0.05, margin=0.0148),
        paired_candidate(shortage=0.10, margin=0.0),
    ]
    assessed = ablation.assess_cells(cells)
    candidate_005 = next(cell for cell in assessed if cell["shortage_penalty_rate"] == 0.05 and cell["margin_bonus_weight"] == 0.0148)
    assert candidate_005["control"] == {"shortage_penalty_rate": 0.05, "margin_bonus_weight": 0.0}


def test_zero_order_product_disqualifies_candidate():
    control = paired_candidate(margin=0.0)
    broken = paired_candidate(overrides={("sac", 1101, 2101): {"orders": [1, 1, 0, 1, 1]}})
    assert ablation.assess_candidate(broken, control)["eligible"] is False


def test_winner_tie_break_is_deterministic_and_no_winner_is_explicit():
    control = paired_candidate(margin=0.0)
    near_default = ablation.assess_candidate(paired_candidate(0.10, 0.0148), control)
    farther_control = paired_candidate(0.20, 0.0)
    farther = ablation.assess_candidate(farther_control, farther_control)
    selected = ablation.select_winner([farther, near_default])
    assert selected["status"] == "winner"
    assert selected["shortage_penalty_rate"] == pytest.approx(0.10)
    assert ablation.select_winner([{**near_default, "eligible": False}]) == {
        "status": "no_winner"
    }


def test_fake_pair_runner_never_receives_holdout_seed():
    calls = []

    def fake_runner(agent_name, cell, train_seed, validation_seed):
        calls.append((agent_name, train_seed, validation_seed))
        return {**agent_metrics(), "weeks": 52}

    artifact = ablation.run_full_calibration(run_pair=fake_runner)
    used = {seed for _, train_seed, validation_seed in calls for seed in (train_seed, validation_seed)}
    assert used.isdisjoint(ablation.LOCKED_HOLDOUT_SEEDS)
    assert artifact["selection"]["status"] == "winner"


def test_artifact_schema_retains_auditable_seed_runs():
    artifact = ablation.run_full_calibration(
        run_pair=lambda *_args: {**agent_metrics(), "weeks": 52}
    )
    assert artifact["schema_version"] == 2
    assert artifact["products"] == list(ablation.PRODUCT_LABELS)
    for cell in artifact["cells"]:
        for agent in ablation.AGENTS:
            runs = cell["metrics"][agent]["runs"]
            assert len(runs) == 9
            assert all(run["weeks"] == 52 for run in runs)
            assert all("train_seed" in run and "validation_seed" in run for run in runs)


def test_output_path_guard_rejects_checkpoints_and_paths_outside_outputs(tmp_path):
    with pytest.raises(ValueError):
        ablation.validate_output_path("outputs/actor.pth")
    with pytest.raises(ValueError):
        ablation.validate_output_path(str(tmp_path / "result.json"))
    assert ablation.validate_output_path("outputs/economics_ablation.json").name == "economics_ablation.json"
