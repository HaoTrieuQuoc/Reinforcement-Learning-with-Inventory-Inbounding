import hashlib
import json
from pathlib import Path

import pytest
import torch

from experiments import train_inventory_economics_agents as training


def test_winner_must_be_frozen_by_completed_ablation(tmp_path):
    artifact = tmp_path / "ablation.json"
    artifact.write_text(json.dumps({"schema_version": 2, "selection": {"status": "no_winner"}}))
    with pytest.raises(ValueError, match="winner"):
        training.load_frozen_winner(artifact)

    artifact.write_text(json.dumps({
        "schema_version": 2,
        "storage_carrying_rate_annual": 0.17,
        "selection": {
            "status": "winner",
            "shortage_penalty_rate": 0.1,
            "margin_bonus_weight": 0.0,
        },
    }))
    winner = training.load_frozen_winner(artifact)
    assert winner["shortage_penalty_rate"] == 0.1
    assert winner["margin_bonus_weight"] == 0.0
    assert winner["annual_carrying_rate"] == 0.17
    assert winner["ablation_artifact_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert training.economics_kwargs(winner)["annual_carrying_rate"] == 0.17


def test_all_five_seed_roles_are_disjoint():
    training.validate_seed_roles()
    roles = training.seed_roles()
    flattened = [seed for seeds in roles.values() for seed in seeds]
    assert len(flattened) == len(set(flattened))


def test_checkpoint_validation_enforces_26_to_5_architecture(tmp_path):
    valid = tmp_path / "actor.pth"
    torch.save({"fc1.weight": torch.zeros((256, 26)), "mean.weight": torch.zeros((5, 256))}, valid)
    digest = training.validate_checkpoint(valid)
    assert digest == hashlib.sha256(valid.read_bytes()).hexdigest()

    invalid = tmp_path / "bad.pth"
    torch.save({"fc1.weight": torch.zeros((256, 25)), "mean.weight": torch.zeros((5, 256))}, invalid)
    with pytest.raises(ValueError, match="26.*5"):
        training.validate_checkpoint(invalid)


def test_release_gate_is_per_agent_seed_and_sku():
    baseline = training.fake_metric(profit=100, stockout=10, stockout_pp=[2] * 5)
    results = {
        agent: {42: training.fake_metric(profit=110, stockout=9, stockout_pp=[2] * 5)}
        for agent in training.AGENTS
    }
    baselines = {42: baseline}
    assert training.assess_release(results, baselines)["pass"] is True

    results["sarsa"][42] = training.fake_metric(
        profit=110, stockout=9, stockout_pp=[2, 2, 2, 2, 4]
    )
    assessment = training.assess_release(results, baselines)
    assert assessment["pass"] is False
    assert assessment["agents"]["sarsa"]["seeds"]["42"]["stockout_pp_ok"] is False


def test_selection_gate_allows_bounded_sku_tradeoff_but_release_stays_strict(monkeypatch):
    monkeypatch.setattr(training, "CHECKPOINT_SELECTION_SEEDS", (5101,))
    baseline = training.fake_metric(profit=100, stockout=100, stockout_pp=[20] * 5)
    candidate = training.fake_metric(profit=103, stockout=105, stockout_pp=[35, 20, 20, 20, 10])
    assert training._selection_pass({5101: candidate}, {5101: baseline}) is True
    strict = training._assess_against_random(candidate, baseline)
    assert strict["stockout_pp_ok"] is False


def test_atomic_promotion_refuses_existing_release(tmp_path):
    source = tmp_path / "run" / "actor.pth"
    source.parent.mkdir()
    source.write_bytes(b"new")
    destination = tmp_path / "actor_economics.pth"
    manifest = tmp_path / "economics_release.json"
    destination.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        training.promote_release(source, destination, manifest, {"run_id": "new-run"})
    assert destination.read_bytes() == b"old"
    assert not manifest.exists()


def test_holdout_runner_requires_frozen_checkpoint(tmp_path):
    events = []
    checkpoint = tmp_path / "actor.pth"

    def freeze():
        checkpoint.write_bytes(b"frozen")
        events.append("freeze")

    def holdout(seed):
        assert checkpoint.exists()
        events.append(f"holdout:{seed}")

    training.run_terminal_holdouts(freeze, holdout, seeds=(42, 2026, 4242))
    assert events == ["freeze", "holdout:42", "holdout:2026", "holdout:4242"]


def test_terminal_holdout_ledger_refuses_rerun(tmp_path):
    ledger = tmp_path / "economics_retrain.json"
    training.assert_holdout_unconsumed(ledger)
    ledger.write_text(json.dumps({"run_id": "finished", "holdout": {"sac": {"42": {}}}}))
    with pytest.raises(RuntimeError, match="already consumed"):
        training.assert_holdout_unconsumed(ledger)


def test_completed_artifact_has_52_week_all_agent_all_sku_schema_and_hashes():
    artifact_path = training.RESULT_PATH
    if not artifact_path.exists():
        pytest.skip("full retrain artifact not present")
    artifact = json.loads(artifact_path.read_text())
    assert artifact["historical_hashes_before"] == training.HISTORICAL_HASHES
    assert artifact["historical_hashes_after"] == training.HISTORICAL_HASHES
    for agent in training.AGENTS:
        for seed in map(str, training.LOCKED_HOLDOUT_SEEDS):
            metric = artifact["holdout"][agent][seed]
            assert metric["weeks"] == 52
            assert len(metric["stockout_units_pp_total"]) == 5
            assert len(metric["order_qty_pp_total"]) == 5
    if not artifact["release"]["pass"]:
        assert not training.RELEASE_ACTOR_PATH.exists()
        assert not training.RELEASE_MANIFEST_PATH.exists()
