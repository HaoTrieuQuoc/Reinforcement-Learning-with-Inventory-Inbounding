import os
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), ".."
))

from config import PRODUCTS

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


COLORS = {
    "baseline": "#2196F3",
    "multi_echelon": "#FF9800",
    "perishable": "#4CAF50",
    "stochastic": "#F44336",
}

LABELS = {
    "baseline": "Single-Echelon (Baseline)",
    "multi_echelon": "Multi-Echelon (2-Tier)",
    "perishable": "Perishable Inventory",
    "stochastic": "Stochastic Supply",
}


def load_results():
    results = {}
    summary_path = "experiments/results/summary.json"
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    else:
        summary = None

    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        log_dir = f"experiments/logs/{env_name}"
        if not os.path.exists(log_dir):
            print(f"Warning: no logs found for {env_name}")
            continue

        try:
            results[env_name] = {
                "rewards": np.load(
                    f"{log_dir}/episode_rewards.npy"
                ),
                "costs": np.load(
                    f"{log_dir}/episode_costs.npy"
                ),
                "stockout": np.load(
                    f"{log_dir}/episode_stockout.npy"
                ),
            }
            meta_path = f"{log_dir}/meta.json"
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    results[env_name]["meta"] = json.load(f)
        except Exception as e:
            print(f"Error loading {env_name}: {e}")

    return results, summary


def smooth_curve(data, window=10):
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def plot_reward_curves(results, output_dir):
    plt.figure(figsize=(14, 6))

    for env_name, data in results.items():
        rewards = data["rewards"]
        smoothed = smooth_curve(rewards, window=10)
        color = COLORS.get(env_name, "#333")
        label = LABELS.get(env_name, env_name)

        plt.plot(
            smoothed, color=color,
            label=f"{label} (smoothed)",
            linewidth=1.5
        )

    plt.xlabel("Episode")
    plt.ylabel("Reward (negative cost, scaled)")
    plt.title("Training Reward Curves Across Environments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/reward_comparison.png", dpi=150
    )
    plt.close()


def plot_cost_curves(results, output_dir):
    plt.figure(figsize=(14, 6))

    for env_name, data in results.items():
        costs = data["costs"]
        smoothed = smooth_curve(costs, window=10)
        color = COLORS.get(env_name, "#333")
        label = LABELS.get(env_name, env_name)

        plt.plot(
            smoothed, color=color,
            label=f"{label} (smoothed)",
            linewidth=1.5
        )

    plt.xlabel("Episode")
    plt.ylabel("Total Cost (VND)")
    plt.title("Total Cost Curves Across Environments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/cost_comparison.png", dpi=150
    )
    plt.close()


def plot_stockout_curves(results, output_dir):
    plt.figure(figsize=(14, 6))

    for env_name, data in results.items():
        stockout = data["stockout"]
        smoothed = smooth_curve(stockout, window=10)
        color = COLORS.get(env_name, "#333")
        label = LABELS.get(env_name, env_name)

        plt.plot(
            smoothed, color=color,
            label=f"{label} (smoothed)",
            linewidth=1.5
        )

    plt.xlabel("Episode")
    plt.ylabel("Stockout Ratio")
    plt.title("Stockout Ratio Curves Across Environments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/stockout_comparison.png", dpi=150
    )
    plt.close()


def plot_cost_breakdown_comparison(results, output_dir):
    categories = []
    cost_values = []

    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        if env_name in results:
            costs = results[env_name]["costs"]
            if len(costs) >= 20:
                avg_cost = np.mean(costs[-20:])
            else:
                avg_cost = np.mean(costs)
            categories.append(LABELS.get(env_name, env_name))
            cost_values.append(avg_cost)

    if not categories:
        return

    plt.figure(figsize=(10, 6))
    bars = plt.bar(
        range(len(categories)),
        cost_values,
        color=[COLORS.get(k, "#333")
               for k in ["baseline", "multi_echelon",
                         "perishable", "stochastic"]
               if k in results],
    )

    for bar, val in zip(bars, cost_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,.0f}",
            ha="center", va="bottom",
            fontsize=10,
        )

    plt.xticks(
        range(len(categories)),
        categories,
        rotation=15, ha="right"
    )
    plt.ylabel("Average Total Cost per Episode (VND)")
    plt.title("Cost Comparison: Final 20 Episodes Average")
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/cost_bar_chart.png", dpi=150
    )
    plt.close()


def plot_stockout_comparison(results, output_dir):
    categories = []
    stockout_values = []

    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        if env_name in results:
            stockout = results[env_name]["stockout"]
            if len(stockout) >= 20:
                avg_stockout = np.mean(stockout[-20:])
            else:
                avg_stockout = np.mean(stockout)
            categories.append(LABELS.get(env_name, env_name))
            stockout_values.append(avg_stockout)

    if not categories:
        return

    plt.figure(figsize=(10, 6))
    bars = plt.bar(
        range(len(categories)),
        stockout_values,
        color=[COLORS.get(k, "#333")
               for k in ["baseline", "multi_echelon",
                         "perishable", "stochastic"]
               if k in results],
    )

    for bar, val in zip(bars, stockout_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.4f}",
            ha="center", va="bottom",
            fontsize=10,
        )

    plt.xticks(
        range(len(categories)),
        categories,
        rotation=15, ha="right"
    )
    plt.ylabel("Stockout Ratio")
    plt.title("Stockout Ratio Comparison: Final 20 Episodes")
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/stockout_bar_chart.png", dpi=150
    )
    plt.close()


def generate_latex_table(results, summary, output_dir):
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Comparative Performance of SAC-AlphaLR "
        "Across Apple Store Inventory Environments}",
        "\\label{tab:comparison}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Environment & Avg Cost (VND) & Best Cost (VND) "
        "& Stockout Ratio & Train Time (s) \\\\",
        "\\midrule",
    ]

    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        if summary and env_name in summary:
            s = summary[env_name]
            cost_str = f"{s['final_avg_cost_per_ep']:,.0f}"
            best_str = f"{s['best_cost_per_ep']:,.0f}"
            stockout_str = f"{s['final_avg_stockout_ratio']:.4f}"
            time_str = f"{s['total_train_time']:.1f}"
            lines.append(
                f"    {s['label']} & {cost_str} & {best_str} "
                f"& {stockout_str} & {time_str} \\\\"
            )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    table = "\n".join(lines)
    with open(
        f"{output_dir}/results_table.tex", "w"
    ) as f:
        f.write(table)

    markdown_lines = [
        "## Comparative Results\n",
        "| Environment | Avg Cost (VND) | Best Cost (VND) "
        "| Stockout Ratio | Train Time (s) |",
        "|---|---|---|---|---|",
    ]

    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        if summary and env_name in summary:
            s = summary[env_name]
            markdown_lines.append(
                f"| {s['label']} | "
                f"{s['final_avg_cost_per_ep']:,.0f} | "
                f"{s['best_cost_per_ep']:,.0f} | "
                f"{s['final_avg_stockout_ratio']:.4f} | "
                f"{s['total_train_time']:.1f} |"
            )

    with open(
        f"{output_dir}/results_table.md", "w"
    ) as f:
        f.write("\n".join(markdown_lines))


def generate_report(results, summary, output_dir):
    lines = [
        "# Experimental Evaluation Report",
        "## SAC-AlphaLR on Apple Store Inventory Environments\n",
        "### Environments Tested\n",
    ]

    for env_name, label in LABELS.items():
        lines.append(f"- **{label}**")

    lines.extend([
        "\n### Results Summary\n",
    ])

    if summary:
        for env_name in ["baseline", "multi_echelon",
                         "perishable", "stochastic"]:
            if env_name in summary:
                s = summary[env_name]
                lines.extend([
                    f"**{s['label']}**:",
                    f"- Avg Cost (last 20 ep): "
                    f"{s['final_avg_cost_per_ep']:,.0f} VND",
                    f"- Best Cost: "
                    f"{s['best_cost_per_ep']:,.0f} VND",
                    f"- Stockout Ratio: "
                    f"{s['final_avg_stockout_ratio']:.4f}",
                    f"- Training Time: "
                    f"{s['total_train_time']:.1f}s\n",
                ])

    lines.extend([
        "### Key Findings\n",
        "1. The **Multi-Echelon environment** captures the "
        "warehouse-retail dynamics from the Apple Store context, "
        "requiring coordinated decisions at both levels.",
        "2. The **Perishable environment** adds expiration risk, "
        "forcing the agent to balance fresh stock ordering against "
        "potential waste.",
        "3. The **Stochastic Supply environment** introduces lead "
        "time and supply uncertainty, testing the agent's ability "
        "to plan ahead under uncertainty.",
        "\n### Comparison to Literature (Zhang et al., 2025)\n",
        "- The original paper tests only a single-echelon FMCG "
        "system with stable demand.",
        "- Our work extends to the Apple Store domain with "
        "realistic demand patterns (holidays, seasonality).",
        "- We introduce three new challenging environments that "
        "better reflect real-world supply chain complexity.",
    ])

    with open(
        f"{output_dir}/experimental_report.md", "w"
    ) as f:
        f.write("\n".join(lines))


def main():
    os.makedirs("experiments/results", exist_ok=True)
    output_dir = "experiments/results"

    results, summary = load_results()

    if not results:
        print("No results found. Run experiments/run.py first.")
        return

    print(f"Loaded results for {len(results)} environments")

    plot_reward_curves(results, output_dir)
    plot_cost_curves(results, output_dir)
    plot_stockout_curves(results, output_dir)
    plot_cost_breakdown_comparison(results, output_dir)
    plot_stockout_comparison(results, output_dir)

    if summary:
        generate_latex_table(results, summary, output_dir)

    generate_report(results, summary, output_dir)

    print(f"All analysis saved to {output_dir}/")

    print("\n=== Environment Comparison (Final 20 Episodes) ===")
    print(f"{'Environment':25s} {'Avg Cost':>16s} "
          f"{'Stockout':>10s}")
    print("-" * 53)
    for env_name in ["baseline", "multi_echelon",
                     "perishable", "stochastic"]:
        if env_name in results:
            r = results[env_name]
            avg_c = (
                np.mean(r["costs"][-20:])
                if len(r["costs"]) >= 20
                else np.mean(r["costs"])
            )
            avg_s = (
                np.mean(r["stockout"][-20:])
                if len(r["stockout"]) >= 20
                else np.mean(r["stockout"])
            )
            label = LABELS.get(env_name, env_name)
            print(
                f"{label:25s} {avg_c:16.0f} {avg_s:10.4f}"
            )


if __name__ == "__main__":
    main()
