"""
pipeline.py - Apple Store Inventory Management (Multi-Echelon)
Chay train:   python pipeline.py
Chay UI:      python pipeline.py --ui
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from env.multi_echelon_env import MultiEchelonEnv
from env.single_product_env import SingleProductEnv, ProductDemandView
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.sac_alphalr import SACAlphaLR
from agent.replay_buffer import ReplayBuffer

os.makedirs("outputs", exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
ENV_LABEL = "Multi-Echelon (Warehouse + Retail)"

# Fixed seed used ONLY to rank checkpoints during training (see
# _eval_cost_on_fixed_seed below) and by dashboard/backend/rollout.py's
# default rollout. Training itself must stay unseeded (see train()'s env
# without a seeded demand_generator) so the policy sees a different demand
# draw every episode and doesn't overfit to one year's pattern.
CHECKPOINT_EVAL_SEED = 42


def _eval_cost_on_fixed_seed(agent, seed=CHECKPOINT_EVAL_SEED):
    """Total 365-day cost for this policy against one fixed demand curve.

    Training episodes each draw a different random demand sequence (the
    env's demand generator isn't seeded during train()'s rollouts), so
    comparing raw per-episode `ec` costs to pick a "best" checkpoint isn't
    apples-to-apples — an episode can look cheap purely because that
    year's demand happened to be light, not because the policy is better.
    Evaluating every candidate against the same fixed seed removes that
    noise and makes "best" mean best on a consistent yardstick.
    """
    env = MultiEchelonEnv(demand_generator=HolidayDemandGenerator(seed=seed))
    s = env.reset()
    total = 0.0
    done = False
    while not done:
        a = agent.select_action(s, deterministic=True)
        s, _, done, info = env.step(a)
        total += info["total_cost"]
    return total


def train(episodes=200, start_steps=None, bs=256):
    env = MultiEchelonEnv()
    sd = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    ma = env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, device)
    buf = ReplayBuffer(sd, ad)

    # Random-action warm-up before the policy starts acting. Default is
    # 10 full episodes' worth of steps (~10x the old fixed 1000), not a
    # fixed step count: order actions for the priciest products carry an
    # immediate large cost (order_cost) but only pay off many steps later
    # (avoided understock_penalty), so the critic needs to see enough
    # large-order transitions in the replay buffer BEFORE the actor starts
    # optimizing against it — otherwise the actor never has a reason to
    # try a large order in the first place (it's never seen one pay off),
    # and stays collapsed near zero for those action dimensions
    # indefinitely. A full-episode rollout audit after the understock-
    # penalty fix (config.UNDERSTOCK_WEIGHT) showed exactly this: the
    # reward math favored reordering, but with only 1000 warm-up steps
    # (~1.4% of a 200-episode run) the policy never explored large enough
    # orders to learn that.
    if start_steps is None:
        start_steps = 10 * EPISODE_LENGTH

    stats = {"rewards":[], "costs":[], "stockouts":[], "inv_retail":[], "inv_warehouse":[], "times":[]}
    best_eval_cost = float("inf"); t0 = time.time(); total_steps = 0

    print(f"Training SAC-AlphaLR on {ENV_LABEL}")
    print(f"  State dim: {sd}, Action dim: {ad}, Episodes: {episodes}")
    print(f"  Device: {device}")
    print(f"  Random warm-up steps: {start_steps}")
    print()

    for ep in range(episodes):
        s = env.reset()
        er, ec, es, irl, iwl = 0, 0, 0, [], []
        done, st = False, 0

        while not done:
            if total_steps < start_steps:
                a = env.action_space.sample()
            else:
                a = agent.select_action(s, deterministic=False)
            ns, r, done, info = env.step(a)
            buf.add(s, a, r, ns, done)
            s = ns; er += r; ec += info["total_cost"]; es += info["stockout_ratio"]
            irl.append(info.get("retail_inventory_level",0))
            iwl.append(info.get("wh_inventory_level",0))
            total_steps += 1; st += 1
            if len(buf) > bs:
                agent.train(buf, bs)

        stats["rewards"].append(er); stats["costs"].append(ec)
        stats["stockouts"].append(es/max(st,1))
        stats["inv_retail"].append(float(np.mean(irl)) if irl else 0)
        stats["inv_warehouse"].append(float(np.mean(iwl)) if iwl else 0)
        stats["times"].append(time.time() - t0)

        # Rank checkpoints on the fixed-seed eval, not the noisy per-
        # episode training cost (see _eval_cost_on_fixed_seed docstring).
        # Only checked every 10 episodes (full 365-step eval rollout has
        # real cost too) and past the warm-up + a short settling window,
        # so we're not saving a checkpoint that's still mostly random.
        if ep >= episodes // 4 and (ep + 1) % 10 == 0:
            eval_cost = _eval_cost_on_fixed_seed(agent)
            if eval_cost < best_eval_cost:
                best_eval_cost = eval_cost
                torch.save(agent.actor.state_dict(), "outputs/actor.pth")

        if (ep+1)%10==0 or ep==0:
            so = es/max(st,1)
            print(f"  Ep {ep+1:4d}/{episodes} | cost={ec:14.0f} | stockout={so:.4f} | retail_inv={stats['inv_retail'][-1]:.0f} | wh_inv={stats['inv_warehouse'][-1]:.0f}")

    stats["train_time"] = time.time() - t0
    print(f"\nTraining complete! Time: {stats['train_time']:.1f}s")
    print(f"Best fixed-seed eval cost: {best_eval_cost:,.0f} VND")
    print()

    # Evaluate
    evaluate(agent, save=True)
    return stats

def evaluate(agent=None, save=False):
    env = MultiEchelonEnv()
    if agent is None:
        sd, ad, ma = env.observation_space.shape[0], env.action_space.shape[0], env.action_space.high
        agent = SACAlphaLR(sd, ad, ma, device)
        if os.path.exists("outputs/actor.pth"):
            agent.actor.load_state_dict(torch.load("outputs/actor.pth", map_location=device))
            agent.actor.eval()

    s = env.reset()
    recs = []; done = False
    while not done:
        a = agent.select_action(s, deterministic=True)
        ns, r, done, info = env.step(a)
        recs.append({
            "day": len(recs)+1,
            "total_cost": int(info["total_cost"]),
            "procurement": int(info.get("procurement_cost",0)),
            "wh_storage": int(info.get("wh_storage_cost",0)),
            "retail_storage": int(info.get("retail_storage_cost",0)),
            "transport": int(info.get("transport_cost",0)),
            "shortage": int(info.get("shortage_cost",0)),
            "stockout_ratio": float(info["stockout_ratio"]),
            "retail_inventory": float(info.get("retail_inventory_level",0)),
            "wh_inventory": float(info.get("wh_inventory_level",0)),
            "shortage_units": int(info.get("shortage_units",0)),
        })
        s = ns

    total = sum(r["total_cost"] for r in recs)
    so = np.mean([r["stockout_ratio"] for r in recs])
    print(f"Evaluation ({len(recs)} days):")
    print(f"  Total cost: {total:,.0f} VND")
    print(f"  Avg daily: {total/len(recs):,.0f} VND")
    print(f"  Avg stockout: {so:.4f}")
    print(f"  Avg retail inv: {np.mean([r['retail_inventory'] for r in recs]):.0f}")
    print(f"  Avg wh inv: {np.mean([r['wh_inventory'] for r in recs]):.0f}")

    if save:
        with open("outputs/eval_results.json", "w") as f:
            json.dump({"total_cost": total, "avg_daily_cost": total/len(recs),
                       "avg_stockout": float(so), "days": len(recs), "records": recs}, f, indent=2)
        print(f"  Saved to outputs/eval_results.json")
    return recs

def _eval_single_product_cost(agent, product_idx, seed=CHECKPOINT_EVAL_SEED):
    """Same purpose as _eval_cost_on_fixed_seed, scoped to one product's env."""
    env = SingleProductEnv(
        product_idx,
        demand_generator=ProductDemandView(HolidayDemandGenerator(seed=seed), product_idx),
    )
    s = env.reset()
    total = 0.0
    done = False
    while not done:
        a = agent.select_action(s, deterministic=True)
        s, _, done, info = env.step(a)
        total += info["total_cost"]
    return total


def train_single_product(product_idx, episodes=200, start_steps=None, bs=256):
    """Train one SAC agent scoped to a single product's 2-action env.

    Exists because 7 straight retrains of the joint 10-action MultiEchelonEnv
    all left at least 3-4 of 5 products stuck never reordering, with WHICH
    product "won" the shared critic's attention shifting randomly between
    runs — see env/single_product_env.py's module docstring for the full
    diagnostic history. Training 5 of these independently removes the
    joint-action-space competition that caused that: each agent's actor/
    critic only ever has to represent one product's order/transfer dynamics.
    """
    product_name = PRODUCTS[product_idx]
    env = SingleProductEnv(product_idx)
    sd = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    ma = env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, device)
    buf = ReplayBuffer(sd, ad)

    if start_steps is None:
        start_steps = 10 * EPISODE_LENGTH

    best_eval_cost = float("inf")
    t0 = time.time()
    total_steps = 0
    checkpoint_path = f"outputs/actor_{product_name}.pth"

    print(f"Training SAC-AlphaLR on single-product env: {product_name}")
    print(f"  State dim: {sd}, Action dim: {ad}, Episodes: {episodes}")

    for ep in range(episodes):
        s = env.reset()
        ec = 0
        done, st = False, 0

        while not done:
            if total_steps < start_steps:
                a = env.action_space.sample()
            else:
                a = agent.select_action(s, deterministic=False)
            ns, r, done, info = env.step(a)
            buf.add(s, a, r, ns, done)
            s = ns
            ec += info["total_cost"]
            total_steps += 1
            st += 1
            if len(buf) > bs:
                agent.train(buf, bs)

        if ep >= episodes // 4 and (ep + 1) % 10 == 0:
            eval_cost = _eval_single_product_cost(agent, product_idx)
            if eval_cost < best_eval_cost:
                best_eval_cost = eval_cost
                torch.save(agent.actor.state_dict(), checkpoint_path)

        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [{product_name}] Ep {ep+1:4d}/{episodes} | cost={ec:14.0f}")

    train_time = time.time() - t0
    print(f"[{product_name}] Training complete! Time: {train_time:.1f}s")
    print(f"[{product_name}] Best fixed-seed eval cost: {best_eval_cost:,.0f} VND\n")
    return {"product": product_name, "train_time": train_time, "best_eval_cost": best_eval_cost}


def train_all_products(episodes=200, start_steps=None):
    """Train all 5 single-product agents sequentially.

    Sequential, not parallel: each run is independent (its own env, agent,
    replay buffer) so there's no correlation to preserve across products —
    running them one after another just keeps this simple and avoids 5x
    GPU/CPU contention during training.
    """
    results = []
    for idx in range(NUM_PRODUCTS):
        results.append(train_single_product(idx, episodes=episodes, start_steps=start_steps))
    return results


def launch_ui():
    print("Launching Streamlit UI...")
    os.system("python -m streamlit run ui/app.py")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, default=200)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--split5", action="store_true",
                         help="Train 5 independent single-product agents instead of the joint agent")
    args = parser.parse_args()

    if args.ui:
        launch_ui()
    elif args.eval:
        evaluate()
    elif args.split5:
        train_all_products(episodes=args.ep)
    else:
        train(episodes=args.ep)
