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
from agent.sac_alphalr import SACAlphaLR
from agent.replay_buffer import ReplayBuffer

os.makedirs("outputs", exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
ENV_LABEL = "Multi-Echelon (Warehouse + Retail)"

def train(episodes=200, start_steps=1000, bs=256):
    env = MultiEchelonEnv()
    sd = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    ma = env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, device)
    buf = ReplayBuffer(sd, ad)

    stats = {"rewards":[], "costs":[], "stockouts":[], "inv_retail":[], "inv_warehouse":[], "times":[]}
    best_cost = float("inf"); t0 = time.time(); total_steps = 0

    print(f"Training SAC-AlphaLR on {ENV_LABEL}")
    print(f"  State dim: {sd}, Action dim: {ad}, Episodes: {episodes}")
    print(f"  Device: {device}")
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

        if ep >= episodes//2 and ec < best_cost:
            best_cost = ec
            torch.save(agent.actor.state_dict(), "outputs/actor.pth")

        if (ep+1)%10==0 or ep==0:
            so = es/max(st,1)
            print(f"  Ep {ep+1:4d}/{episodes} | cost={ec:14.0f} | stockout={so:.4f} | retail_inv={stats['inv_retail'][-1]:.0f} | wh_inv={stats['inv_warehouse'][-1]:.0f}")

    stats["train_time"] = time.time() - t0
    print(f"\nTraining complete! Time: {stats['train_time']:.1f}s")
    print(f"Best cost: {best_cost:,.0f} VND")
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

def launch_ui():
    print("Launching Streamlit UI...")
    os.system("python -m streamlit run ui/app.py")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, default=200)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--ui", action="store_true")
    args = parser.parse_args()

    if args.ui:
        launch_ui()
    elif args.eval:
        evaluate()
    else:
        train(episodes=args.ep)
