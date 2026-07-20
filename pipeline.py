"""Huấn luyện và đánh giá SAC cho môi trường bán lẻ theo tuần.

Lệnh chính:
    python pipeline.py --ep 200   # huấn luyện và lưu outputs/actor_service.pth
    python pipeline.py --eval     # đánh giá checkpoint hiện có
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from agent.replay_buffer import ReplayBuffer
from agent.sac_alphalr import SACAlphaLR
from config import (
    MAX_ORDER,
    NUM_PRODUCTS,
    TARGET_FILL_RATE,
    TARGET_MAX_END_INVENTORY_DAYS,
    WARNING_FILL_RATE,
    WEEKLY_STOCKOUT_TARGET_UNITS,
)
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

CHECKPOINT_PATH = "outputs/actor_service.pth"
EVALUATION_PATH = "outputs/service_eval_results.json"
EVALUATION_SEED = 42
TRAIN_SEED = 7201
SELECTION_SEEDS = (7301, 7302, 7303)
NUM_WEEKS = 52
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_agent(env, device=DEVICE):
    """Khởi tạo SAC đúng kích thước trạng thái/hành động của môi trường tuần."""
    state_dim = env.state_dim
    return SACAlphaLR(
        state_dim, NUM_PRODUCTS, MAX_ORDER, device, service_projection=True
    )


def _run_episode(env, agent, deterministic=True, replay_buffer=None, warmup=False):
    """Chạy tối đa 52 quyết định tuần và tùy chọn ghi kinh nghiệm để học."""
    state = env.reset()
    records = []
    episode_reward = 0.0
    done = False

    while not done and len(records) < NUM_WEEKS:
        if warmup:
            action = np.random.uniform(0, MAX_ORDER).astype(np.float32)
            state_t = torch.as_tensor(
                state, dtype=torch.float32, device=agent.device
            ).unsqueeze(0)
            action_t = torch.as_tensor(
                action, dtype=torch.float32, device=agent.device
            ).unsqueeze(0)
            action = (
                agent._project_service_action(state_t, action_t)[0]
                .detach().cpu().numpy()
            )
        else:
            action = agent.select_action(state, deterministic=deterministic)

        next_state, reward, done, info = env.step(action)
        if replay_buffer is not None:
            replay_buffer.add(state, action, reward, next_state, done)

        records.append(info)
        episode_reward += float(reward)
        state = next_state

    return records, episode_reward


def _total_cost(records):
    return sum(float(record["total_cost"]) for record in records)


def _service_metrics(records):
    """Metrics used to select a policy, separate from accounting reward."""
    demand = np.sum([record["demand_units_pp"] for record in records], axis=0)
    sold = np.sum([record["sold_units_pp"] for record in records], axis=0)
    shortage = np.asarray([record["stockout_units"] for record in records])
    fill_rate_pp = np.divide(
        sold, demand, out=np.ones_like(sold, dtype=np.float64), where=demand > 0
    )
    inventory_days = np.asarray(
        [record["inventory_days_pp"] for record in records], dtype=np.float64
    )
    return {
        "profit": float(sum(record["revenue"] - record["total_cost"] for record in records)),
        "fill_rate_total": float(sold.sum() / demand.sum()) if demand.sum() else 1.0,
        "fill_rate_pp": fill_rate_pp.tolist(),
        "stockout_weekly_mean": float(shortage.mean()),
        "stockout_weekly_p95": float(np.percentile(shortage, 95)),
        "stockout_weekly_max": float(shortage.max()),
        "weeks_above_target": int(
            np.sum(shortage > WEEKLY_STOCKOUT_TARGET_UNITS)
        ),
        "mean_end_inventory_days": float(inventory_days.mean()),
    }


def _selection_key(metrics):
    eligible = (
        metrics["fill_rate_total"] >= TARGET_FILL_RATE
        and min(metrics["fill_rate_pp"]) >= WARNING_FILL_RATE
        and metrics["stockout_weekly_mean"] <= WEEKLY_STOCKOUT_TARGET_UNITS
        and metrics["mean_end_inventory_days"] <= TARGET_MAX_END_INVENTORY_DAYS
    )
    return (
        int(eligible),
        metrics["fill_rate_total"],
        min(metrics["fill_rate_pp"]),
        -metrics["stockout_weekly_p95"],
        metrics["profit"],
    )


def evaluate(agent=None, checkpoint_path=CHECKPOINT_PATH, save=False):
    """Đánh giá chính sách trên cùng một kịch bản nhu cầu để dễ đối chiếu."""
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
    if agent is None:
        agent = _make_agent(env)
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)
        agent.actor.load_state_dict(state_dict)
        agent.actor.eval()

    records, _ = _run_episode(env, agent, deterministic=True)
    total_cost = _total_cost(records)
    total_revenue = sum(float(record["revenue"]) for record in records)
    stockout_units = sum(int(record["stockout_units"]) for record in records)
    service = _service_metrics(records)

    summary = {
        "weeks": len(records),
        "total_cost": total_cost,
        "total_revenue": total_revenue,
        "estimated_profit": total_revenue - total_cost,
        "stockout_units": stockout_units,
        "service": service,
    }

    print(f"Đánh giá {summary['weeks']} tuần")
    print(f"  Tổng chi phí: {total_cost:,.0f} VND")
    print(f"  Tổng doanh thu: {total_revenue:,.0f} VND")
    print(f"  Lợi nhuận ước tính: {summary['estimated_profit']:,.0f} VND")
    print(f"  Số đơn vị thiếu hàng: {stockout_units:,}")
    print(
        f"  Thiếu TB/P95/max: {service['stockout_weekly_mean']:.1f} / "
        f"{service['stockout_weekly_p95']:.1f} / {service['stockout_weekly_max']:.0f}"
    )
    print(f"  Fill rate: {service['fill_rate_total']:.2%}")

    if save:
        os.makedirs(os.path.dirname(EVALUATION_PATH), exist_ok=True)
        with open(EVALUATION_PATH, "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def train(episodes=200, batch_size=256, warmup_episodes=10):
    """Train SAC and select by service gates on disjoint validation seeds."""
    if episodes < 1:
        raise ValueError("Số episode phải lớn hơn hoặc bằng 1.")

    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    env = WeeklyRetailEnv(HolidayDemandGenerator(seed=TRAIN_SEED))
    agent = _make_agent(env)
    state_dim = env.state_dim
    replay_buffer = ReplayBuffer(state_dim, NUM_PRODUCTS, capacity=100_000)
    best_key = None
    best_state = None
    start_time = time.time()

    print("Huấn luyện SAC-AlphaLR cho bài toán nhập hàng theo tuần")
    print(f"  Trạng thái: {state_dim}, hành động: {NUM_PRODUCTS}")
    print(f"  Thiết bị: {DEVICE}, số episode: {episodes}")

    for episode in range(episodes):
        warmup = episode < min(warmup_episodes, episodes)
        records, episode_reward = _run_episode(
            env,
            agent,
            deterministic=False,
            replay_buffer=replay_buffer,
            warmup=warmup,
        )

        if not warmup and len(replay_buffer) >= batch_size:
            # Mỗi chuyển tiếp của episode được dùng xấp xỉ một lần cập nhật.
            for _ in range(len(records)):
                agent.train(replay_buffer, batch_size)

        should_evaluate = episode == episodes - 1 or (episode + 1) % 10 == 0
        if should_evaluate:
            selection_runs = []
            for seed in SELECTION_SEEDS:
                eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=seed))
                eval_records, _ = _run_episode(eval_env, agent, deterministic=True)
                selection_runs.append(_service_metrics(eval_records))
            aggregate = {
                "profit": float(np.mean([run["profit"] for run in selection_runs])),
                "fill_rate_total": float(np.mean([run["fill_rate_total"] for run in selection_runs])),
                "fill_rate_pp": np.mean([run["fill_rate_pp"] for run in selection_runs], axis=0).tolist(),
                "stockout_weekly_mean": float(np.mean([run["stockout_weekly_mean"] for run in selection_runs])),
                "stockout_weekly_p95": float(np.mean([run["stockout_weekly_p95"] for run in selection_runs])),
                "stockout_weekly_max": float(np.max([run["stockout_weekly_max"] for run in selection_runs])),
                "weeks_above_target": int(np.sum([run["weeks_above_target"] for run in selection_runs])),
                "mean_end_inventory_days": float(np.mean([run["mean_end_inventory_days"] for run in selection_runs])),
            }
            candidate_key = _selection_key(aggregate)
            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in agent.actor.state_dict().items()
                }

        if episode == 0 or (episode + 1) % 10 == 0 or episode == episodes - 1:
            print(
                f"  Episode {episode + 1:4d}/{episodes} | "
                f"chi phí={_total_cost(records):,.0f} | reward={episode_reward:.3f}"
            )

    if best_state is None:
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in agent.actor.state_dict().items()
        }

    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save(best_state, CHECKPOINT_PATH)
    agent.actor.load_state_dict(best_state)
    agent.actor.eval()

    print(f"Hoàn tất sau {time.time() - start_time:.1f} giây")
    print(f"Đã lưu checkpoint service: {CHECKPOINT_PATH}")
    evaluate(agent, save=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện SAC quản lý nhập hàng")
    parser.add_argument("--ep", type=int, default=200, help="Số episode huấn luyện")
    parser.add_argument("--batch-size", type=int, default=256, help="Kích thước mini-batch")
    parser.add_argument("--eval", action="store_true", help="Chỉ đánh giá checkpoint")
    args = parser.parse_args()

    if args.eval:
        evaluate(save=True)
    else:
        train(episodes=args.ep, batch_size=args.batch_size)
