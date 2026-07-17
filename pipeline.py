"""Huấn luyện và đánh giá SAC cho môi trường bán lẻ theo tuần.

Lệnh chính:
    python pipeline.py --ep 200   # huấn luyện và lưu outputs/actor.pth
    python pipeline.py --eval     # đánh giá checkpoint hiện có
    python pipeline.py --ui       # mở Dashboard Streamlit
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from agent.replay_buffer import ReplayBuffer
from agent.sac_alphalr import SACAlphaLR
from config import MAX_ORDER, NUM_PRODUCTS
from env.advanced_demand_generator import HolidayDemandGenerator
from env.weekly_retail_env import WeeklyRetailEnv

CHECKPOINT_PATH = "outputs/actor.pth"
EVALUATION_PATH = "outputs/eval_results.json"
EVALUATION_SEED = 42
NUM_WEEKS = 52
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_agent(env, device=DEVICE):
    """Khởi tạo SAC đúng kích thước trạng thái/hành động của môi trường tuần."""
    state_dim = len(env.reset())
    return SACAlphaLR(state_dim, NUM_PRODUCTS, MAX_ORDER, device)


def _run_episode(env, agent, deterministic=True, replay_buffer=None, warmup=False):
    """Chạy tối đa 52 quyết định tuần và tùy chọn ghi kinh nghiệm để học."""
    state = env.reset()
    records = []
    episode_reward = 0.0
    done = False

    while not done and len(records) < NUM_WEEKS:
        if warmup:
            action = np.random.uniform(0, MAX_ORDER).astype(np.float32)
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

    summary = {
        "weeks": len(records),
        "total_cost": total_cost,
        "total_revenue": total_revenue,
        "estimated_profit": total_revenue - total_cost,
        "stockout_units": stockout_units,
    }

    print(f"Đánh giá {summary['weeks']} tuần")
    print(f"  Tổng chi phí: {total_cost:,.0f} VND")
    print(f"  Tổng doanh thu: {total_revenue:,.0f} VND")
    print(f"  Lợi nhuận ước tính: {summary['estimated_profit']:,.0f} VND")
    print(f"  Số đơn vị thiếu hàng: {stockout_units:,}")

    if save:
        os.makedirs(os.path.dirname(EVALUATION_PATH), exist_ok=True)
        with open(EVALUATION_PATH, "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def train(episodes=200, batch_size=256, warmup_episodes=10):
    """Huấn luyện SAC và lưu checkpoint có chi phí đánh giá thấp nhất."""
    if episodes < 1:
        raise ValueError("Số episode phải lớn hơn hoặc bằng 1.")

    env = WeeklyRetailEnv()
    agent = _make_agent(env)
    state_dim = len(env.reset())
    replay_buffer = ReplayBuffer(state_dim, NUM_PRODUCTS, capacity=100_000)
    best_cost = float("inf")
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
            eval_env = WeeklyRetailEnv(HolidayDemandGenerator(seed=EVALUATION_SEED))
            eval_records, _ = _run_episode(eval_env, agent, deterministic=True)
            eval_cost = _total_cost(eval_records)
            if eval_cost < best_cost:
                best_cost = eval_cost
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
    print(f"Đã lưu checkpoint: {CHECKPOINT_PATH}")
    evaluate(agent, save=True)


def launch_streamlit():
    """Mở giao diện Streamlit bằng đúng Python của môi trường hiện tại."""
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "ui/app.py"],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện SAC quản lý nhập hàng")
    parser.add_argument("--ep", type=int, default=200, help="Số episode huấn luyện")
    parser.add_argument("--batch-size", type=int, default=256, help="Kích thước mini-batch")
    parser.add_argument("--eval", action="store_true", help="Chỉ đánh giá checkpoint")
    parser.add_argument("--ui", action="store_true", help="Mở Dashboard Streamlit")
    args = parser.parse_args()

    if args.ui:
        launch_streamlit()
    elif args.eval:
        evaluate()
    else:
        train(episodes=args.ep, batch_size=args.batch_size)
