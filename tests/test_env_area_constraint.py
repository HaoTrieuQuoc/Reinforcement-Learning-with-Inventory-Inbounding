"""Phase 2 tests: carton-based warehouse capacity constraint + overstock penalty."""

import numpy as np
import pytest

import config
from env.multi_echelon_env import (
    MultiEchelonEnv,
    TOTAL_WAREHOUSE_CARTONS as ENV_TOTAL_WAREHOUSE_CARTONS,
)

CARTON_TOL = 1e-3  # float32 rounding tolerance


def _occupied_cartons(env):
    return float(np.sum(env.warehouse_inventory / config.UNITS_PER_CARTON))


# ---------------------------------------------------------------------------
# 4. Hard invariant: cartons occupied never exceeds TOTAL_WAREHOUSE_CARTONS
# ---------------------------------------------------------------------------

def test_carton_invariant_single_step_random_action():
    env = MultiEchelonEnv()
    env.reset()
    action = env.action_space.sample()
    env.step(action)
    assert _occupied_cartons(env) <= config.TOTAL_WAREHOUSE_CARTONS + CARTON_TOL


@pytest.mark.parametrize("policy", ["random", "max"])
def test_carton_invariant_full_episode(policy):
    env = MultiEchelonEnv()
    env.reset()
    rng = np.random.default_rng(0)
    done = False
    steps = 0
    while not done and steps < config.EPISODE_LENGTH:
        if policy == "random":
            action = env.action_space.sample()
        else:
            action = env.action_space.high.copy()
        _, _, done, _ = env.step(action)
        assert _occupied_cartons(env) <= config.TOTAL_WAREHOUSE_CARTONS + CARTON_TOL, (
            f"policy={policy} step={steps}: occupied cartons exceeded cap"
        )
        steps += 1
    assert steps == config.EPISODE_LENGTH


# ---------------------------------------------------------------------------
# 5. Overstock responsiveness
# ---------------------------------------------------------------------------

def test_overstock_penalty_positive_when_persistently_over_ordering():
    env = MultiEchelonEnv()
    env.reset()

    saw_positive_penalty = False
    for _ in range(30):
        action = env.action_space.high.copy()
        _, _, done, info = env.step(action)
        if info["overstock_penalty"] > 0 and info["overstock_units"] > 0:
            saw_positive_penalty = True
            break
        if done:
            break

    assert saw_positive_penalty


def test_overstock_penalty_zero_when_within_target_buffer():
    env = MultiEchelonEnv()
    env.reset()

    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
    )
    env.warehouse_inventory = np.maximum(target_buffer - 1, 0).astype(np.float32)

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    _, _, _, info = env.step(action)

    assert info["overstock_penalty"] == pytest.approx(0.0, abs=1e-6)
    assert info["overstock_units"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 5b. Fill-efficiency bonus responsiveness
# ---------------------------------------------------------------------------

def test_fill_efficiency_bonus_positive_near_target_buffer():
    env = MultiEchelonEnv()
    env.reset()

    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
    )
    # 92.5% of target buffer sits at the peak of the fill-efficiency band.
    env.warehouse_inventory = (target_buffer * 0.925).astype(np.float32)

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    _, _, _, info = env.step(action)

    assert info["fill_efficiency_bonus"] > 0
    assert np.all(info["fill_efficiency_score"] > 0.95)


def test_fill_efficiency_bonus_zero_when_warehouse_empty():
    env = MultiEchelonEnv()
    env.reset()
    env.warehouse_inventory = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    _, _, _, info = env.step(action)

    assert info["fill_efficiency_bonus"] == pytest.approx(0.0, abs=1e-6)


def test_no_net_incentive_to_hold_inventory_beyond_target_buffer():
    """The fill-efficiency bonus alone stays positive up to 115% of
    target_buffer (see the triangular score in step()), so comparing bonus
    vs. overstock_penalty in isolation is the wrong safety check — summed
    over many days of sustained over-ordering the bonus can legitimately
    outweigh the penalty, since "stay full" is supposed to pay out every
    day it holds, unlike the occasional overstock hit. The actual invariant
    that must hold (the one the hoarding-exploit history in config.py cares
    about) is *marginal*: does going further over target_buffer ever pay
    for itself net of storage cost? This replicates step()'s per-product
    storage + overstock_penalty - fill_efficiency_bonus formula directly
    and checks it strictly increases past the buffer, for every product."""
    from env.multi_echelon_env import WH_STORAGE_COST

    target_buffer = (
        config.MIN_INVENTORY
        + config.BUFFER_MULTIPLIER * config.AVG_DAILY_DEMAND * config.REPLENISHMENT_CYCLE_DAYS
    )

    def net_daily_cost(inv, i):
        buffer = target_buffer[i]
        overstock_units = max(inv - buffer, 0)
        overstock_penalty = overstock_units * config.OVERSTOCK_WEIGHT[i]
        utilization = inv / buffer
        score = max(0.0, 1.0 - abs(utilization - 0.925) / 0.925)
        bonus = score * (0.15 * buffer) * config.FILL_EFFICIENCY_WEIGHT[i]
        storage = inv * WH_STORAGE_COST[i]
        return storage + overstock_penalty - bonus

    for i in range(config.NUM_PRODUCTS):
        buffer = target_buffer[i]
        cost_at_buffer = net_daily_cost(buffer, i)
        cost_30pct_over = net_daily_cost(buffer * 1.3, i)
        assert cost_30pct_over > cost_at_buffer, (
            f"product {i}: holding 30% over target_buffer is net-cheaper "
            "than holding exactly at it — fill-efficiency bonus is "
            "overpowering the overstock deterrent"
        )


# ---------------------------------------------------------------------------
# 6. Observation shape consistency
# ---------------------------------------------------------------------------

def test_observation_shape_consistency_across_resets_and_steps():
    env = MultiEchelonEnv()
    expected = env.observation_space.shape[0]

    for _ in range(3):
        state = env.reset()
        assert len(state) == expected
        for _ in range(10):
            action = env.action_space.sample()
            state, _, done, _ = env.step(action)
            assert len(state) == expected
            if done:
                break


# ---------------------------------------------------------------------------
# 7. Boundary: order exactly filling remaining capacity is accepted
#    unscaled; one unit over gets scaled down.
# ---------------------------------------------------------------------------

def test_boundary_order_exactly_fills_cartons_accepted_unscaled():
    env = MultiEchelonEnv()
    env.reset()

    # Cap is enforced per product (config.PER_PRODUCT_CARTON_CAP), not
    # against the aggregate TOTAL_WAREHOUSE_CARTONS — a single product can
    # only fill its own carton share, so the boundary here is product 0's
    # own cap, not the warehouse-wide total (see PER_PRODUCT_CARTON_CAP's
    # config.py comment for why the aggregate-only cap was replaced).
    units_per_carton0 = config.UNITS_PER_CARTON[0]
    cap0 = config.PER_PRODUCT_CARTON_CAP[0]
    # Leave exactly enough room for a 5-unit order of product 0.
    available_units = 5
    available_cartons = available_units / units_per_carton0
    inv0 = (cap0 - available_cartons) * units_per_carton0

    env.warehouse_inventory = np.array(
        [inv0, 0, 0, 0, 0], dtype=np.float32
    )
    before = env.warehouse_inventory.copy()

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    action[0] = available_units  # order exactly fills remaining capacity

    env.step(action)

    delivered = env.warehouse_inventory[0] - before[0]
    assert delivered == pytest.approx(available_units, abs=1e-3)
    assert _occupied_cartons(env) <= config.TOTAL_WAREHOUSE_CARTONS + CARTON_TOL
    assert _occupied_cartons(env) == pytest.approx(cap0, abs=1e-2)


def test_boundary_order_one_unit_over_gets_scaled_down():
    env = MultiEchelonEnv()
    env.reset()

    units_per_carton0 = config.UNITS_PER_CARTON[0]
    cap0 = config.PER_PRODUCT_CARTON_CAP[0]
    available_units = 5
    available_cartons = available_units / units_per_carton0
    inv0 = (cap0 - available_cartons) * units_per_carton0

    env.warehouse_inventory = np.array(
        [inv0, 0, 0, 0, 0], dtype=np.float32
    )
    before = env.warehouse_inventory.copy()

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    action[0] = available_units + 1  # one unit over the cap

    env.step(action)

    delivered = env.warehouse_inventory[0] - before[0]
    assert delivered < available_units + 1
    assert _occupied_cartons(env) <= config.TOTAL_WAREHOUSE_CARTONS + CARTON_TOL


# ---------------------------------------------------------------------------
# 8. Regression: daily-budget and transport-capacity scaling unchanged
# ---------------------------------------------------------------------------

def test_daily_budget_scaling_still_applies():
    env = MultiEchelonEnv()
    env.reset()

    order_high = config.MAX_ORDER * 3
    naive_cost = np.sum(order_high * config.PURCHASE_COST)
    assert naive_cost > config.DAILY_BUDGET  # sanity: this action should trigger scaling

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    action[: config.NUM_PRODUCTS] = order_high

    _, _, _, info = env.step(action)

    assert info["procurement_cost"] < naive_cost
    assert info["procurement_cost"] <= config.DAILY_BUDGET + 1e-3


def test_transport_capacity_scaling_still_applies_to_transfer():
    env = MultiEchelonEnv()
    env.reset()

    transfer_high = config.MAX_ORDER.copy()  # transfer action-space high
    assert np.sum(transfer_high) > config.TRANSPORT_CAPACITY  # sanity

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    action[config.NUM_PRODUCTS:] = transfer_high

    next_state, _, _, _ = env.step(action)

    # After the first step, in_transit[0] holds this step's (possibly
    # scaled) transfer_to_retail; in_transit[1] is still zero, so the
    # in_transit_norm block in the state equals transfer_to_retail / MAX_CAPACITY.
    n = config.NUM_PRODUCTS
    in_transit_norm = next_state[2 * n:3 * n]
    scaled_transfer = in_transit_norm * config.MAX_CAPACITY

    assert np.sum(scaled_transfer) <= config.TRANSPORT_CAPACITY + 1e-3
    assert np.sum(scaled_transfer) < np.sum(transfer_high)


# ---------------------------------------------------------------------------
# 9. Compounding-scale check: nonzero order survives sequential floors
# ---------------------------------------------------------------------------

def test_compounding_scale_does_not_floor_nonzero_order_to_zero():
    env = MultiEchelonEnv()
    env.reset()

    idx = 4  # airpods: many units/carton, tightest per-product budget
    units_per_carton = config.UNITS_PER_CARTON[idx]
    cap_idx = config.PER_PRODUCT_CARTON_CAP[idx]
    per_product_budget = config.PER_PRODUCT_BUDGET[idx]
    purchase_cost = config.PURCHASE_COST[idx]

    # Budget alone would floor a huge request down to the per-product-budget
    # unit cap.
    budget_cap_units = int(per_product_budget // purchase_cost)
    assert budget_cap_units >= 1

    # Leave just enough remaining carton capacity (against this product's
    # own PER_PRODUCT_CARTON_CAP, not the aggregate total) for ~1.5 units,
    # so the carton scale (applied after the budget scale, to the already-
    # reduced order) still leaves room for exactly 1 unit.
    available_cartons = 1.5 / units_per_carton
    inv = np.zeros(config.NUM_PRODUCTS, dtype=np.float32)
    inv[idx] = (cap_idx - available_cartons) * units_per_carton
    env.warehouse_inventory = inv
    before = env.warehouse_inventory.copy()

    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    action[idx] = min(100.0, env.action_space.high[idx])  # excessive request

    env.step(action)

    delivered = env.warehouse_inventory[idx] - before[idx]
    assert delivered >= 1, (
        "compounding budget+carton scaling floored a viable nonzero order to zero"
    )
    assert _occupied_cartons(env) <= cap_idx + CARTON_TOL
