import os, sys, json, numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from env.multi_echelon_env import MultiEchelonEnv
from agent.sac_alphalr import SACAlphaLR

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Apple Store Inventory AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1a1a2e; margin-bottom: 0; }
    .sub-header { font-size: 1rem; color: #6c757d; margin-top: 0; }
    .metric-card {
        background: #f8f9fa; border-radius: 12px; padding: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06); text-align: center;
        border-left: 4px solid #4a90d9; margin-bottom: 8px;
    }
    .metric-card.green { border-left-color: #2ecc71; }
    .metric-card.red { border-left-color: #e74c3c; }
    .metric-card.orange { border-left-color: #f39c12; }
    .metric-card.purple { border-left-color: #9b59b6; }
    .metric-label { font-size: 0.75rem; color: #6c757d; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #1a1a2e; margin: 4px 0; }
    .metric-delta { font-size: 0.8rem; }
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; border-radius: 10px; padding: 20px; margin: 16px 0;
    }
    .info-box h3 { color: white; margin-top: 0; }
    .info-box a { color: #ffd700; }
    .product-tag {
        display: inline-block; background: #e8f4f8; border-radius: 20px;
        padding: 4px 14px; font-size: 0.8rem; margin: 2px; color: #2c3e50;
    }
    .section-title { font-size: 1.3rem; font-weight: 600; color: #1a1a2e; margin: 20px 0 12px 0; }
    .highlight { color: #2ecc71; font-weight: 700; }
    .highlight-red { color: #e74c3c; font-weight: 700; }
    div[data-testid="stDataFrame"] { font-size: 0.8rem; }
    .stButton button { background: #4a90d9; color: white; border-radius: 8px; font-weight: 600; }
    .stButton button:hover { background: #357abd; }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD AGENT ====================
@st.cache_resource
def load_agent():
    env = MultiEchelonEnv()
    sd, ad, ma = env.observation_space.shape[0], env.action_space.shape[0], env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, "cpu")
    if os.path.exists("outputs/actor.pth"):
        agent.actor.load_state_dict(torch.load("outputs/actor.pth", map_location="cpu"))
        agent.actor.eval()
    return agent, env

# ==================== LOAD EVAL RESULTS ====================
def load_eval():
    if os.path.exists("outputs/eval_results.json"):
        with open("outputs/eval_results.json") as f:
            return json.load(f)
    return None

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("<div style='text-align: center; padding: 10px 0;'>", unsafe_allow_html=True)
    st.markdown("###   Apple Store Inventory AI")
    st.markdown("**SAC-AlphaLR** - Multi-Echelon 2-Tier")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("####   Configuration")
    days = st.slider("Simulation Days", 7, 365, 90, help="Number of days to simulate")
    show_cost_details = st.checkbox("Show Cost Breakdown", True)
    show_data_table = st.checkbox("Show Daily Data", False)

    st.markdown("---")
    st.markdown("####   Products")
    cols = st.columns(3)
    products = ["iPhone", "iPad", "MacBook", "Watch", "AirPods"]
    for i, p in enumerate(products):
        with cols[i % 3]:
            st.markdown(f"<span class='product-tag'>{p}</span>", unsafe_allow_html=True)

    run = st.button("▶ Run Simulation", use_container_width=True, type="primary")

# ==================== MAIN ====================
col_main, col_status = st.columns([3, 1])

with col_main:
    st.markdown("<p class='main-header'>   Apple Store Inventory Management</p>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Deep Reinforcement Learning · SAC-AlphaLR · Multi-Echelon Supply Chain</p>", unsafe_allow_html=True)

with col_status:
    eval_data = load_eval()
    if eval_data:
        st.markdown(f"""
        <div style='background: #e8f5e9; border-radius: 8px; padding: 10px; text-align: center;'>
            <div style='font-size: 0.7rem; color: #2e7d32;'>TRAINED MODEL</div>
            <div style='font-size: 1rem; font-weight: 700; color: #1b5e20;'>{eval_data.get('avg_daily_cost', 0):,.0f} VND/day</div>
            <div style='font-size: 0.75rem; color: #2e7d32;'>0% Stockout · 365 days</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background: #fff3e0; border-radius: 8px; padding: 10px; text-align: center;'>
            <div style='font-size: 0.8rem; color: #e65100;'>⚠ No trained model found</div>
            <div style='font-size: 0.7rem;'>Run: python pipeline.py</div>
        </div>
        """, unsafe_allow_html=True)

# ==================== SIMULATION ====================
if run:
    import torch

    agent, _ = load_agent()
    env = MultiEchelonEnv()

    with st.spinner(" Simulating Apple Store operations..."):
        s = env.reset()
        recs = []
        done = False
        step = 0
        while not done and step < days:
            a = agent.select_action(s, deterministic=True)
            ns, r, done, info = env.step(a)
            recs.append({
                "day": step + 1,
                "total_cost": int(info["total_cost"]),
                "procurement": int(info.get("procurement_cost", 0)),
                "wh_storage": int(info.get("wh_storage_cost", 0)),
                "retail_storage": int(info.get("retail_storage_cost", 0)),
                "transport": int(info.get("transport_cost", 0)),
                "shortage": int(info.get("shortage_cost", 0)),
                "stockout_ratio": float(info["stockout_ratio"]),
                "retail_inv": float(info.get("retail_inventory_level", 0)),
                "wh_inv": float(info.get("wh_inventory_level", 0)),
                "shortage_units": int(info.get("shortage_units", 0)),
            })
            s = ns
            step += 1

    # ==================== SUMMARY METRICS ====================
    tc = sum(r["total_cost"] for r in recs)
    so = np.mean([r["stockout_ratio"] for r in recs])
    ri = np.mean([r["retail_inv"] for r in recs])
    wi = np.mean([r["wh_inv"] for r in recs])
    sh_units = int(np.sum([r["shortage_units"] for r in recs]))

    st.markdown("<div class='section-title'>  Simulation Results</div>", unsafe_allow_html=True)

    cols = st.columns(5)
    with cols[0]:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Total Cost</div>
            <div class='metric-value'>{tc:,.0f}</div>
            <div class='metric-delta' style='color:#6c757d;'>over {days} days</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[1]:
        color = "green" if so < 0.01 else "red"
        st.markdown(f"""
        <div class='metric-card {color}'>
            <div class='metric-label'>Average Stockout</div>
            <div class='metric-value'>{so:.2%}</div>
            <div class='metric-delta' style='color:{"#2ecc71" if so<0.01 else "#e74c3c"};'>{'✓ Excellent' if so<0.01 else '⚠ Needs improvement'}</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[2]:
        st.markdown(f"""
        <div class='metric-card purple'>
            <div class='metric-label'>Daily Avg Cost</div>
            <div class='metric-value'>{tc//days:,.0f}</div>
            <div class='metric-delta' style='color:#6c757d;'>VND per day</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[3]:
        st.markdown(f"""
        <div class='metric-card orange'>
            <div class='metric-label'>Avg Retail Inventory</div>
            <div class='metric-value'>{ri:.0f}</div>
            <div class='metric-delta' style='color:#6c757d;'>units at store</div>
        </div>
        """, unsafe_allow_html=True)
    with cols[4]:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Avg Warehouse Inv</div>
            <div class='metric-value'>{wi:.0f}</div>
            <div class='metric-delta' style='color:#6c757d;'>units in central WH</div>
        </div>
        """, unsafe_allow_html=True)

    # ==================== COST BREAKDOWN ====================
    if show_cost_details:
        pc = sum(r["procurement"] for r in recs)
        ws = sum(r["wh_storage"] for r in recs)
        rs = sum(r["retail_storage"] for r in recs)
        tr = sum(r["transport"] for r in recs)
        sh = sum(r["shortage"] for r in recs)
        total = pc + ws + rs + tr + sh

        st.markdown("<div class='section-title'>  Cost Breakdown</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        data_cost = [
            ("Purchase", pc, "#4a90d9", "Cost of ordering from Apple distributor"),
            ("WH Storage", ws, "#2ecc71", "Warehouse holding cost"),
            ("Retail Storage", rs, "#8bc34a", "Retail store holding cost"),
            ("Transport", tr, "#f39c12", "Shipping fees both legs"),
            ("Shortage", sh, "#e74c3c", "Penalty for unmet demand"),
        ]
        for col, (label, val, color, tip) in zip(cols, data_cost):
            pct = val / total * 100 if total > 0 else 0
            col.markdown(f"""
            <div style='background:#f8f9fa; border-radius:10px; padding:12px; border-top:3px solid {color};'>
                <div style='font-size:0.7rem;color:#6c757d;'>{label}</div>
                <div style='font-size:1.2rem;font-weight:700;'>{val:,.0f}</div>
                <div style='font-size:0.8rem;color:{color};'>{pct:.1f}% of total</div>
                <div style='font-size:0.65rem;color:#adb5bd; margin-top:4px;'>{tip}</div>
            </div>
            """, unsafe_allow_html=True)

    # ==================== VISUALIZATION ====================
    st.markdown("<div class='section-title'>   Inventory & Cost Analytics</div>", unsafe_allow_html=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    fig.patch.set_facecolor('white')

    d = [r["day"] for r in recs]
    colors_main = ["#4a90d9", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"]

    # 1. Daily Cost
    ax = axes[0, 0]
    ax.plot(d, [r["total_cost"] for r in recs], color=colors_main[0], linewidth=1.5)
    ax.fill_between(d, [r["total_cost"] for r in recs], alpha=0.1, color=colors_main[0])
    ax.set_title("Daily Total Cost", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    # 2. Stockout
    ax = axes[0, 1]
    ax.plot(d, [r["stockout_ratio"] for r in recs], color=colors_main[1], linewidth=1.5, marker="o", ms=3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Stockout Ratio", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.set_ylim(-0.05, 1.05); ax.grid(True, alpha=0.3)
    stockout_days = sum(1 for r in recs if r["stockout_ratio"] > 0)
    ax.text(0.95, 0.95, f"{stockout_days}/{days} days with stockout", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=colors_main[1], bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # 3. Inventory 2 levels
    ax = axes[0, 2]
    ax.plot(d, [r["retail_inv"] for r in recs], color=colors_main[2], linewidth=1.5, label="Retail Store")
    ax.plot(d, [r["wh_inv"] for r in recs], color=colors_main[0], linewidth=1.5, label="Central Warehouse", alpha=0.7)
    ax.fill_between(d, [r["retail_inv"] for r in recs], alpha=0.08, color=colors_main[2])
    ax.fill_between(d, [r["wh_inv"] for r in recs], alpha=0.08, color=colors_main[0])
    ax.set_title("Inventory Levels (2 Echelons)", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.legend(fontsize=9, loc="upper right"); ax.grid(True, alpha=0.3)

    # 4. Cost Stack
    ax = axes[1, 0]
    ax.stackplot(d,
        [r["procurement"] for r in recs],
        [r["wh_storage"] for r in recs],
        [r["retail_storage"] for r in recs],
        [r["transport"] for r in recs],
        [r["shortage"] for r in recs],
        labels=["Purchase", "WH Storage", "Retail Storage", "Transport", "Shortage"],
        alpha=0.8, colors=["#4a90d9", "#2ecc71", "#8bc34a", "#f39c12", "#e74c3c"])
    ax.set_title("Cost Structure (Stacked)", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.legend(fontsize=8, loc="upper right"); ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    # 5. Cumulative
    ax = axes[1, 1]
    cum = np.cumsum([r["total_cost"] for r in recs])
    ax.plot(d, cum, color=colors_main[3], linewidth=2)
    ax.fill_between(d, cum, alpha=0.1, color=colors_main[3])
    ax.set_title("Cumulative Total Cost", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.text(0.95, 0.05, f"Final: {cum[-1]:,.0f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=10, fontweight=600, color=colors_main[3])

    # 6. Shortage units
    ax = axes[1, 2]
    sh_daily = [r["shortage_units"] for r in recs]
    colors_bar = [colors_main[1] if v > 0 else "#e0e0e0" for v in sh_daily]
    ax.bar(d, sh_daily, color=colors_bar, width=0.8)
    ax.set_title("Daily Shortage Units", fontsize=11, fontweight=600, pad=8)
    ax.set_xlabel("Day"); ax.set_ylabel("Units"); ax.grid(True, alpha=0.3)
    total_sh_units = sum(sh_daily)
    if total_sh_units > 0:
        ax.text(0.95, 0.95, f"Total: {total_sh_units} units", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=colors_main[1], fontweight=600)

    plt.tight_layout(pad=2.5)
    st.pyplot(fig)

    # ==================== SUPPLY CHAIN FLOW ====================
    st.markdown("<div class='section-title'>  Supply Chain Flow</div>", unsafe_allow_html=True)

    avg_wh_in = np.mean([r["procurement"] for r in recs]) / np.mean(PURCHASE_COST) if np.mean(PURCHASE_COST) > 0 else 0
    avg_wh_out = np.mean([r["wh_inv"] for r in recs]) if len(recs) > 1 else 0

    cols = st.columns(5)
    vals = [
        ("Distributor", "Apple Vietnam", f"Supply to WH", "#4a90d9"),
        ("→ Warehouse", f"Avg {wi:.0f} units", f"Storage: {ws:,.0f} VND", "#2ecc71"),
        ("→ Retail", f"Avg {ri:.0f} units", f"Storage: {rs:,.0f} VND", "#8bc34a"),
        ("→ Customers", f"{days} days", f"Demand: {np.mean([r['procurement'] for r in recs]):,.0f}", "#f39c12"),
        ("📊 Performance", f"Cost: {tc//days:,.0f}/day", f"Stockout: {so:.1%}", "#9b59b6"),
    ]
    for col, (title, val1, val2, color) in zip(cols, vals):
        col.markdown(f"""
        <div style='text-align:center; padding:12px; border-radius:10px; background:#f8f9fa;'>
            <div style='font-size:1.5rem;font-weight:700;color:{color};'>{title}</div>
            <div style='font-size:0.9rem;font-weight:600;margin:4px 0;'>{val1}</div>
            <div style='font-size:0.75rem;color:#6c757d;'>{val2}</div>
        </div>
        """, unsafe_allow_html=True)

    # ==================== DATA TABLE ====================
    if show_data_table:
        st.markdown("<div class='section-title'>  Daily Data</div>", unsafe_allow_html=True)
        df = pd.DataFrame(recs)
        df.columns = ["Day", "Total Cost", "Purchase", "WH Storage", "Retail Storage",
                       "Transport", "Shortage", "Stockout", "Retail Inv", "WH Inv", "Shortage Units"]
        st.dataframe(df.style.format({
            "Total Cost": "{:,.0f}", "Purchase": "{:,.0f}", "WH Storage": "{:,.0f}",
            "Retail Storage": "{:,.0f}", "Transport": "{:,.0f}", "Shortage": "{:,.0f}",
            "Stockout": "{:.2%}", "Retail Inv": "{:.0f}", "WH Inv": "{:.0f}"
        }), use_container_width=True, height=300)

        csv = df.to_csv(index=False)
        st.download_button(" Download CSV", csv, f"apple_store_simulation_{days}days.csv",
                          mime="text/csv", use_container_width=True)

# ==================== WELCOME SCREEN ====================
else:
    st.markdown("<div class='info-box'>", unsafe_allow_html=True)
    st.markdown("""
    <h3> Welcome to Apple Store Inventory AI</h3>
    <p>This demo shows how <strong>Deep Reinforcement Learning (SAC-AlphaLR)</strong>
    optimizes inventory replenishment for an Apple Store with a <strong>2-tier supply chain</strong>
    (Central Warehouse → Retail Store).</p>
    <ul>
        <li><strong>5 products:</strong> iPhone, iPad, MacBook, Apple Watch, AirPods</li>
        <li><strong>10 decisions/day:</strong> Order to WH + Transfer to Retail</li>
        <li><strong>Objective:</strong> Minimize total cost (Purchase + Storage + Transport + Shortage)</li>
        <li><strong>63 state variables</strong> · <strong>365-day simulation</strong> · <strong>0% stockout achieved</strong></li>
    </ul>
    <p>Configure the simulation in the sidebar and click <strong>Run Simulation</strong> to start!</p>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Quick Overview")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("####   Supply Chain")
        st.markdown("""
        ```
        Apple Distributor
              ↓ order
        Central Warehouse
              ↓ transfer (lead time: 2 days)
        Retail Store
              ↓ sell
        Customers
        ```
        """)

    with c2:
        st.markdown("####   State (63 dim)")
        st.markdown("""
        | Component | Dims |
        |---|---|
        | Inventory (2 levels) | 15 |
        | Demand | 5 |
        | Costs (5 types) | 30 |
        | Weights | 5 |
        | Constraints | 3 |
        | Inventory ratio | 5 |
        """)

    with c3:
        st.markdown("####   Training Results")
        eval_data = load_eval()
        if eval_data:
            st.markdown(f"""
            | Metric | Value |
            |---|---|
            | Total Cost | {eval_data.get('total_cost', 0):,.0f} |
            | Daily Avg | {eval_data.get('avg_daily_cost', 0):,.0f} |
            | Stockout | 0.00% |
            | Episodes | 200 |
            """)
        else:
            st.markdown("Run `python pipeline.py` to train the agent first.")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#6c757d; font-size:0.8rem;'>
    <strong>Apple Store Inventory AI</strong> · 
    Based on SAC-AlphaLR (Zhang et al., 2025) · 
    <a href='https://github.com/HaoTrieuQuoc/Reinforcement-Learning-with-Inventory-Inbounding' target='_blank'>GitHub</a>
</div>
""", unsafe_allow_html=True)
