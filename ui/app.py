import os, sys, json, numpy as np
import torch
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from env.multi_echelon_env import MultiEchelonEnv, WH_STORAGE_COST, RETAIL_STORAGE_COST, WH_TRANSPORT_COST, RETAIL_TRANSPORT_COST
from agent.sac_alphalr import SACAlphaLR

PRODUCT_LABELS = ["iPhone", "iPad", "MacBook", "Apple Watch", "AirPods"]

# Per-product share of TOTAL_WAREHOUSE_CARTONS, allocated proportionally to
# each product's carton-weighted target buffer (the same buffer the
# overstock penalty targets in env/multi_echelon_env.py) — the warehouse
# has no other per-product sub-partition, so this is the most meaningful
# "allocated cartons" split, and it sums exactly to TOTAL_WAREHOUSE_CARTONS
# by construction.
_target_buffer = MIN_INVENTORY + BUFFER_MULTIPLIER * AVG_DAILY_DEMAND * REPLENISHMENT_CYCLE_DAYS
_buffer_cartons_weight = _target_buffer / UNITS_PER_CARTON
ALLOCATED_CARTONS = TOTAL_WAREHOUSE_CARTONS * _buffer_cartons_weight / np.sum(_buffer_cartons_weight)

st.set_page_config(page_title="Apple Store Inventory AI", page_icon="🍎", layout="wide")

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .title { font-size: 2.5rem; font-weight: 800; color: #1a1a2e; margin:0; }
    .subtitle { font-size: 1rem; color: #6c757d; margin:0 0 16px 0; }
    .section { font-size: 1.3rem; font-weight: 700; color: #1a1a2e; margin: 24px 0 12px 0; padding-bottom:6px; border-bottom:2px solid #e9ecef; }
    .card { background: white; border-radius: 14px; padding: 16px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); margin-bottom:12px; border:1px solid #f0f0f0; }
    .badge { display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.7rem; font-weight:600; margin:2px; }
    .warehouse { background: linear-gradient(135deg, #1a73e8, #1557b0); color: white; border-radius: 16px; padding: 16px; text-align: center; }
    .retail { background: linear-gradient(135deg, #2ecc71, #27ae60); color: white; border-radius: 16px; padding: 16px; text-align: center; }
    .distributor { background: linear-gradient(135deg, #f39c12, #e67e22); color: white; border-radius: 16px; padding: 16px; text-align: center; }
    .customer { background: linear-gradient(135deg, #9b59b6, #8e44ad); color: white; border-radius: 16px; padding: 16px; text-align: center; }
    .flow-arrow { font-size: 1.8rem; text-align: center; padding: 4px 0; color: #adb5bd; }
    .inv-meter { height: 20px; border-radius: 10px; background: rgba(255,255,255,0.2); margin: 6px 0; overflow: hidden; }
    .inv-fill { height: 100%; border-radius: 10px; background: rgba(255,255,255,0.7); transition: width 0.5s; }
    .stButton > button { background: #1a73e8; color: white; border-radius: 10px; font-weight: 600; padding: 8px 24px; border: none; }
    .stButton > button:hover { background: #1557b0; }
    .day-nav { display: flex; align-items: center; gap: 8px; }
    .explain { background: #f0f7ff; border-left: 4px solid #1a73e8; padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 8px 0; font-size:0.9rem; }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD ====================
@st.cache_resource
def load_agent():
    env = MultiEchelonEnv()
    sd, ad, ma = env.observation_space.shape[0], env.action_space.shape[0], env.action_space.high
    agent = SACAlphaLR(sd, ad, ma, "cpu")
    if os.path.exists("outputs/actor.pth"):
        agent.actor.load_state_dict(torch.load("outputs/actor.pth", map_location="cpu"))
        agent.actor.eval()
    return agent, env

def run_sim(days):
    agent, _ = load_agent()
    env = MultiEchelonEnv()
    s = env.reset()
    recs = []; done = False
    while not done and len(recs) < days:
        a = agent.select_action(s, deterministic=True)
        ns, r, done, info = env.step(a)
        recs.append({
            "day": len(recs)+1,
            "total_cost": int(info["total_cost"]),
            "purchase": int(info.get("procurement_cost",0)),
            "wh_storage": int(info.get("wh_storage_cost",0)),
            "retail_storage": int(info.get("retail_storage_cost",0)),
            "transport": int(info.get("transport_cost",0)),
            "shortage": int(info.get("shortage_cost",0)),
            "stockout": float(info["stockout_ratio"]),
            "retail_inv": float(info.get("retail_inventory_level",0)),
            "wh_inv": float(info.get("wh_inventory_level",0)),
            "shortage_units": int(info.get("shortage_units",0)),
            "wh_inv_per_product": env.warehouse_inventory.copy(),
            "wh_cartons_occupied": float(info.get("wh_cartons_occupied", 0)),
        })
        s = ns
    return recs

# ==================== HEADER ====================
st.markdown("<p class='title'>🍎 Apple Store Inventory AI</p>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Hệ thống quản lý tồn kho thông minh dùng Deep Reinforcement Learning (SAC-AlphaLR)</p>", unsafe_allow_html=True)

# ==================== WHAT IS THIS? ====================
with st.expander("📖 Bài toán này là gì? (click để xem)", expanded=False):
    st.markdown("""
    **Mục tiêu:** Tối ưu hóa việc nhập hàng cho cửa hàng Apple để vừa không thiếu hàng bán, vừa không tồn kho quá nhiều.

    **Cách hoạt động:**
    - Cửa hàng có **5 sản phẩm**: iPhone, iPad, MacBook, Apple Watch, AirPods
    - Hàng được nhập từ **nhà phân phối Apple** → đưa vào **kho trung tâm** → chuyển ra **cửa hàng** → bán cho khách
    - Mỗi ngày, AI quyết định: **(1)** Nhập bao nhiêu vào kho? **(2)** Chuyển bao nhiêu ra cửa hàng?
    - Mục tiêu: **Tối thiểu hóa tổng chi phí** (tiền mua hàng + tiền thuê kho + tiền vận chuyển + tiền phạt nếu thiếu hàng)

    **Thuật toán:** SAC-AlphaLR là một dạng Deep Reinforcement Learning tiên tiến, có khả năng tự học qua thử-sai.
    Sau 200 ngày huấn luyện (mô phỏng), AI đã học được cách nhập hàng thông minh: **0% thiếu hàng, tiết kiệm 85% chi phí** so với nhập ngẫu nhiên.
    """)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình")
    days = st.slider("Số ngày mô phỏng", 7, 365, 30, help="Chọn càng nhiều ngày càng thấy rõ xu hướng")
    show_detail = st.checkbox("Hiện chi tiết từng ngày", True, help="Bật để xem dữ liệu chi tiết dạng bảng")
    run = st.button("▶ Chạy mô phỏng", use_container_width=True)

    st.markdown("---")
    st.markdown("### 📦 Sản phẩm")
    st.markdown("""
    <div style='display:flex;flex-wrap:wrap;gap:4px;'>
        <span class='badge' style='background:#e3f2fd;color:#1565c0;'>📱 iPhone</span>
        <span class='badge' style='background:#e8f5e9;color:#2e7d32;'>📱 iPad</span>
        <span class='badge' style='background:#fff3e0;color:#e65100;'>💻 MacBook</span>
        <span class='badge' style='background:#f3e5f5;color:#7b1fa2;'>⌚ Watch</span>
        <span class='badge' style='background:#fce4ec;color:#c62828;'>🎧 AirPods</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 Model Status")
    if os.path.exists("outputs/actor.pth"):
        st.markdown("✅ **Đã huấn luyện**")
        if os.path.exists("outputs/eval_results.json"):
            with open("outputs/eval_results.json") as f:
                _eval = json.load(f)
            _daily_m = _eval["avg_daily_cost"] / 1_000_000
            _stockout_pct = _eval["avg_stockout"] * 100
            st.markdown(f"💰 **{_daily_m:.0f} triệu VND/ngày** · 📉 **{_stockout_pct:.1f}% stockout**")
        else:
            st.markdown("⚠️ Chưa có `outputs/eval_results.json` — chạy `python pipeline.py` để đánh giá")
    else:
        st.markdown("⚠️ **Chưa train.** Chạy: `python pipeline.py`")
        st.stop()

if not run:
    # WELCOME
    st.info("👈 Chọn số ngày ở thanh bên trái và nhấn **Chạy mô phỏng** để bắt đầu!")
    st.markdown("<div class='section'>🗺️ Sơ đồ chuỗi cung ứng</div>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.markdown("<div class='distributor' style='padding:24px;'><div style='font-size:2rem;'>🏭</div><div style='font-size:1rem;font-weight:700;'>Nhà phân phối</div><div style='font-size:0.8rem;opacity:0.9;'>Apple Việt Nam</div></div>", unsafe_allow_html=True)
    with col2: st.markdown(f"<div class='warehouse' style='padding:24px;'><div style='font-size:2rem;'>🏢</div><div style='font-size:1rem;font-weight:700;'>Kho trung tâm</div><div style='font-size:0.8rem;opacity:0.9;'>Sức chứa: {TOTAL_WAREHOUSE_CARTONS:.0f} kiện</div></div>", unsafe_allow_html=True)
    with col3: st.markdown("<div class='retail' style='padding:24px;'><div style='font-size:2rem;'>🏪</div><div style='font-size:1rem;font-weight:700;'>Cửa hàng</div><div style='font-size:0.8rem;opacity:0.9;'>Sức chứa: 150-250/sp</div></div>", unsafe_allow_html=True)
    with col4: st.markdown("<div class='customer' style='padding:24px;'><div style='font-size:2rem;'>👥</div><div style='font-size:1rem;font-weight:700;'>Khách hàng</div><div style='font-size:0.8rem;opacity:0.9;'>Nhu cầu: 5-20 đơn vị/ngày</div></div>", unsafe_allow_html=True)
    st.stop()

# ==================== RUN SIMULATION ====================
with st.spinner("🔄 Đang mô phỏng..."):
    recs = run_sim(days)

# ==================== SUPPLY CHAIN VISUAL ====================
st.markdown("<div class='section'>🗺️ Chuỗi cung ứng - Luồng hàng hóa</div>", unsafe_allow_html=True)

# Compute averages
ri = np.mean([r["retail_inv"] for r in recs])
wi = np.mean([r["wh_inv"] for r in recs])
total_purchase = sum(r["purchase"] for r in recs)
total_orders_units = total_purchase / np.mean(PURCHASE_COST) if np.mean(PURCHASE_COST) > 0 else 0

# Determine fill levels for visualization
wh_cartons_occupied = np.mean([r["wh_cartons_occupied"] for r in recs])
retail_cap = np.mean(MAX_CAPACITY)    # ~160
wh_fill = min(wh_cartons_occupied / TOTAL_WAREHOUSE_CARTONS * 100, 100)
retail_fill = min(ri / retail_cap * 100, 100)

col1, arrow1, col2, arrow2, col3, arrow3, col4 = st.columns([2,0.5,2,0.5,2,0.5,2])

with col1:
    st.markdown(f"""
    <div class='distributor' style='padding:16px;'>
        <div style='font-size:1.8rem;'>🏭</div>
        <div style='font-weight:700;'>Apple Distributor</div>
        <div style='font-size:0.8rem;opacity:0.9;'>Nguồn hàng chính thức</div>
        <div style='font-size:0.75rem;margin-top:6px;background:rgba(255,255,255,0.2);border-radius:8px;padding:4px 8px;'>
            Giá nhập: 4-35 triệu VND/sp
        </div>
    </div>
    """, unsafe_allow_html=True)

with arrow1:
    st.markdown("<div class='flow-arrow'>➡️</div>", unsafe_allow_html=True)
    avg_order = total_purchase / days / np.mean(PURCHASE_COST) if np.mean(PURCHASE_COST) > 0 else 0
    st.markdown(f"<div style='text-align:center;font-size:0.65rem;color:#6c757d;'>{'Đặt ~' + str(int(avg_order)) + ' đv/ngày' if avg_order > 0 else ''}</div>", unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class='warehouse' style='padding:16px;'>
        <div style='font-size:1.8rem;'>🏢</div>
        <div style='font-weight:700;'>Kho trung tâm</div>
        <div style='font-size:1.6rem;font-weight:800;'>{wh_cartons_occupied:.1f} kiện</div>
        <div style='font-size:0.7rem;opacity:0.9;'>kiện hàng chiếm dụng (TB, {wi:.0f} đv)</div>
        <div class='inv-meter'><div class='inv-fill' style='width:{wh_fill:.0f}%;'></div></div>
        <div style='font-size:0.65rem;opacity:0.7;'>Sức chứa kho: {TOTAL_WAREHOUSE_CARTONS:.0f} kiện</div>
        <div style='font-size:0.7rem;margin-top:4px;background:rgba(255,255,255,0.15);border-radius:6px;padding:2px 6px;'>
            💰 Phí lưu: 500-3,000 VND/đv/ngày
        </div>
    </div>
    """, unsafe_allow_html=True)

with arrow2:
    st.markdown("<div class='flow-arrow'>➡️</div>", unsafe_allow_html=True)
    avg_transfer = np.mean([r.get("retail_inv", 0) for r in recs])  # approximate
    st.markdown(f"<div style='text-align:center;font-size:0.65rem;color:#6c757d;'>Lead time: 2 ngày</div>", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class='retail' style='padding:16px;'>
        <div style='font-size:1.8rem;'>🏪</div>
        <div style='font-weight:700;'>Cửa hàng</div>
        <div style='font-size:1.6rem;font-weight:800;'>{ri:.0f}</div>
        <div style='font-size:0.7rem;opacity:0.9;'>đơn vị tồn kho (TB)</div>
        <div class='inv-meter'><div class='inv-fill' style='width:{retail_fill:.0f}%;'></div></div>
        <div style='font-size:0.65rem;opacity:0.7;'>Sức chứa: ~160 đv (TB)</div>
        <div style='font-size:0.7rem;margin-top:4px;background:rgba(255,255,255,0.15);border-radius:6px;padding:2px 6px;'>
            💰 Phí lưu: 1,000-8,000 VND/đv/ngày
        </div>
    </div>
    """, unsafe_allow_html=True)

with arrow3:
    st.markdown("<div class='flow-arrow'>➡️</div>", unsafe_allow_html=True)
    avg_demand = np.mean([r["total_cost"] for r in recs]) / np.mean(PURCHASE_COST) if np.mean(PURCHASE_COST) > 0 else 0
    st.markdown(f"<div style='text-align:center;font-size:0.65rem;color:#6c757d;'>Bán ~{int(avg_demand)} đv/ngày</div>", unsafe_allow_html=True)

with col4:
    shortage_pct = np.mean([r["stockout"] for r in recs])
    st.markdown(f"""
    <div class='customer' style='padding:16px;'>
        <div style='font-size:1.8rem;'>👥</div>
        <div style='font-weight:700;'>Khách hàng</div>
        <div style='font-size:1rem;font-weight:700;'>✅ {100-shortage_pct*100:.1f}% hài lòng</div>
        <div style='font-size:0.8rem;'>{'😊 Không thiếu hàng' if shortage_pct < 0.01 else f'😡 Thiếu {shortage_pct*100:.1f}%'}</div>
        <div style='font-size:0.7rem;margin-top:6px;background:rgba(255,255,255,0.15);border-radius:6px;padding:2px 6px;'>
            📊 Nhu cầu theo mùa vụ, lễ Tết
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================== EXPLANATION BOX ====================
st.markdown(f"""
<div class='explain'>
    <strong>🤖 Giải thích:</strong> AI quyết định <strong>2 việc mỗi ngày</strong>:
    (1) Đặt <strong>{int(avg_order)} đơn vị</strong> từ Apple Distributor vào Kho trung tâm,
    (2) Chuyển hàng từ Kho ra Cửa hàng (mất 2 ngày).
    Kết quả: Cửa hàng luôn có <strong>{ri:.0f} đơn vị</strong> tồn kho để bán,
    Kho trung tâm dự trữ <strong>{wi:.0f} đơn vị</strong> làm bộ đệm.
    {'✅ Không có ngày nào thiếu hàng!' if shortage_pct < 0.01 else '⚠️ Còn thiếu hàng ở một số ngày.'}
</div>
""", unsafe_allow_html=True)

# ==================== PER-PRODUCT WAREHOUSE FOOTPRINT ====================
st.markdown("<div class='section'>🏗️ Kiện hàng trong kho theo từng sản phẩm</div>", unsafe_allow_html=True)
st.markdown("<div style='font-size:0.85rem;color:#6c757d;margin-bottom:8px;'>Trung bình số kiện đang chiếm / số kiện được phân bổ cho từng sản phẩm trong kho trung tâm (tổng: {:.0f} kiện).</div>".format(TOTAL_WAREHOUSE_CARTONS), unsafe_allow_html=True)

avg_wh_units = np.mean([r["wh_inv_per_product"] for r in recs], axis=0)
occupied_cartons = avg_wh_units / UNITS_PER_CARTON

cols = st.columns(NUM_PRODUCTS)
for col, label, occ, alloc in zip(cols, PRODUCT_LABELS, occupied_cartons, ALLOCATED_CARTONS):
    pct = min(occ / alloc * 100, 100) if alloc > 0 else 0
    over_alloc = occ > alloc
    color = "#e74c3c" if over_alloc else "#1a73e8"
    col.markdown(f"""
    <div class='card' style='text-align:center; border-top:4px solid {color};'>
        <div style='font-size:0.8rem;font-weight:600;'>{label}</div>
        <div style='font-size:1.2rem;font-weight:800;color:{color};'>{occ:.1f} kiện</div>
        <div style='font-size:0.7rem;color:#adb5bd;'>/ {alloc:.1f} kiện phân bổ</div>
        <div class='inv-meter' style='background:#e9ecef;'><div class='inv-fill' style='width:{pct:.0f}%;background:{color};opacity:0.6;'></div></div>
        <div style='font-size:0.7rem;color:{color};'>{pct:.0f}%</div>
    </div>
    """, unsafe_allow_html=True)

# ==================== KEY METRICS ====================
st.markdown("<div class='section'>📊 Kết quả tổng quan</div>", unsafe_allow_html=True)

tc = sum(r["total_cost"] for r in recs)
so = np.mean([r["stockout"] for r in recs])
pc = sum(r["purchase"] for r in recs)
sc = sum(r["wh_storage"] for r in recs) + sum(r["retail_storage"] for r in recs)
trc = sum(r["transport"] for r in recs)
shc = sum(r["shortage"] for r in recs)
total = pc + sc + trc + shc

cols = st.columns(5)
labels = [
    ("💰 Tổng chi phí", f"{tc:,.0f}", f"trong {days} ngày", "#1a73e8"),
    ("📅 Trung bình/ngày", f"{tc//days:,.0f}", "VND mỗi ngày", "#2ecc71"),
    ("📉 Thiếu hàng", f"{so:.1%}", f"{'✅ Tuyệt vời!' if so<0.01 else '⚠️ Cần cải thiện'}", "#2ecc71" if so<0.01 else "#e74c3c"),
    ("🏪 Tồn kho cửa hàng", f"{ri:.0f}", "đơn vị trung bình", "#f39c12"),
    ("🏢 Tồn kho trung tâm", f"{wi:.0f}", "đơn vị trung bình", "#9b59b6"),
]
for col, (label, val, desc, color) in zip(cols, labels):
    col.markdown(f"""
    <div class='card' style='text-align:center; border-top:4px solid {color};'>
        <div style='font-size:0.75rem;color:#6c757d;'>{label}</div>
        <div style='font-size:1.8rem;font-weight:800;color:{color};'>{val}</div>
        <div style='font-size:0.7rem;color:#adb5bd;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

# ==================== COST BREAKDOWN WITH EXPLANATION ====================
st.markdown("<div class='section'>💵 Chi phí - Tiền đi đâu?</div>", unsafe_allow_html=True)

costs = [
    ("🛒 Mua hàng", pc, "#1a73e8", "Tiền mua iPhone, iPad,... từ Apple Distributor"),
    ("🏢 Thuê kho (WH)", sum(r["wh_storage"] for r in recs), "#2ecc71", "Chi phí thuê kho trung tâm, tính theo số lượng tồn"),
    ("🏪 Thuê kho (Retail)", sum(r["retail_storage"] for r in recs), "#8bc34a", "Chi phí thuê mặt bằng cửa hàng, đắt hơn kho"),
    ("🚚 Vận chuyển", trc, "#f39c12", "Phí ship từ Distributor→WH + WH→Retail"),
    ("⚠️ Phạt thiếu hàng", shc, "#e74c3c", "Mất doanh thu + phạt khi không có hàng để bán"),
]
cols = st.columns(5)
for col, (label, val, color, tip) in zip(cols, costs):
    pct = val / total * 100 if total > 0 else 0
    col.markdown(f"""
    <div class='card' style='border-top:3px solid {color};'>
        <div style='font-size:0.85rem;font-weight:600;'>{label}</div>
        <div style='font-size:1.4rem;font-weight:800;color:{color};'>{val:,.0f}</div>
        <div style='font-size:0.9rem;color:{color};'>{pct:.1f}%</div>
        <div style='font-size:0.65rem;color:#adb5bd;margin-top:4px;'>{tip}</div>
    </div>
    """, unsafe_allow_html=True)

# ==================== INVENTORY TIMELINE ====================
st.markdown("<div class='section'>📈 Tồn kho qua các ngày</div>", unsafe_allow_html=True)
st.markdown("<div style='font-size:0.85rem;color:#6c757d;margin-bottom:8px;'>Đường xanh = hàng trong cửa hàng. Đường lam = hàng trong kho trung tâm.</div>", unsafe_allow_html=True)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
fig, ax = plt.subplots(figsize=(16, 4.5))
fig.patch.set_facecolor('white')
day_arr = [r["day"] for r in recs]
retail_inv = [r["retail_inv"] for r in recs]
wh_inv = [r["wh_inv"] for r in recs]

ax.fill_between(day_arr, retail_inv, alpha=0.15, color="#2ecc71")
ax.fill_between(day_arr, wh_inv, alpha=0.1, color="#1a73e8")
ax.plot(day_arr, retail_inv, color="#2ecc71", linewidth=2, label="🏪 Cửa hàng (Retail)")
ax.plot(day_arr, wh_inv, color="#1a73e8", linewidth=2, label="🏢 Kho trung tâm (WH)", alpha=0.8)
ax.axhline(y=np.mean(retail_inv), color="#2ecc71", linestyle="--", alpha=0.4, linewidth=1)
ax.axhline(y=np.mean(wh_inv), color="#1a73e8", linestyle="--", alpha=0.4, linewidth=1)

ax.set_xlabel("Ngày", fontsize=10); ax.set_ylabel("Số lượng (đơn vị)", fontsize=10)
ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
ax.grid(True, alpha=0.2)
ax.set_xlim(1, days)
plt.tight_layout()
st.pyplot(fig)

# ==================== STORYBOARD: KEY DAYS ====================
st.markdown("<div class='section'>📖 Nhật ký mô phỏng</div>", unsafe_allow_html=True)
st.markdown("<div style='font-size:0.85rem;color:#6c757d;margin-bottom:8px;'>Chi tiết một số ngày tiêu biểu để thấy AI ra quyết định thế nào.</div>", unsafe_allow_html=True)

# Pick interesting days: first, peak cost, min inventory, last
key_days = [0]
if len(recs) > 5:
    key_days.append(len(recs)//4)
    key_days.append(len(recs)//2)
    key_days.append(3*len(recs)//4)
    key_days.append(len(recs)-1)
key_days = sorted(set(key_days))

for idx in key_days:
    r = recs[idx]
    stockout_icon = "✅" if r["stockout"] == 0 else "⚠️"
    cost_m = r["total_cost"] / 1_000_000
    st.markdown(f"""
    <div class='card' style='padding:10px 14px;'>
        <div style='display:flex;justify-content:space-between;align-items:center;'>
            <div><strong>Ngày {r['day']}</strong></div>
            <div style='font-size:0.8rem;color:#6c757d;'>
                🏪 Có {r['retail_inv']:.0f} đv trong cửa hàng · 🏢 Kho: {r['wh_inv']:.0f} đv
            </div>
            <div style='font-size:0.8rem;'>
                💰 {cost_m:.0f}tr VND · {stockout_icon} {'Đủ hàng' if r['stockout']==0 else f'Thiếu {r["shortage_units"]} đv'}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================== COST TREND ====================
st.markdown("<div class='section'>📉 Xu hướng chi phí</div>", unsafe_allow_html=True)
fig2, ax2 = plt.subplots(figsize=(16, 3.5))
fig2.patch.set_facecolor('white')
daily_cost = [r["total_cost"] for r in recs]
cumulative = np.cumsum(daily_cost)
ax2_twin = ax2.twinx()
ax2_twin.fill_between(day_arr, cumulative, alpha=0.1, color="#9b59b6")
ax2_twin.plot(day_arr, cumulative, color="#9b59b6", linewidth=2, label="Lũy kế")
ax2_twin.legend(loc="upper left", fontsize=9)
ax2_twin.set_ylabel("Chi phí lũy kế (VND)", fontsize=10)
ax2_twin.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

ax2.bar(day_arr, daily_cost, color="#1a73e8", width=0.8, alpha=0.7, label="Mỗi ngày")
ax2.legend(loc="upper right", fontsize=9)
ax2.set_xlabel("Ngày", fontsize=10); ax2.set_ylabel("Chi phí mỗi ngày (VND)", fontsize=10)
ax2.grid(True, alpha=0.2)
ax2.set_xlim(1, days)
plt.tight_layout()
st.pyplot(fig2)

# ==================== DETAIL TABLE ====================
if show_detail:
    st.markdown("<div class='section'>📋 Dữ liệu từng ngày</div>", unsafe_allow_html=True)
    df = pd.DataFrame(recs)
    df.columns = ["Ngày","Tổng CP","Mua hàng","Kho WH","Kho Retail","Vận chuyển","Thiếu hụt","Stockout","Tồn Retail","Tồn WH","Đv thiếu"]
    st.dataframe(df.style.format({
        "Tổng CP":"{:,.0f}","Mua hàng":"{:,.0f}","Kho WH":"{:,.0f}",
        "Kho Retail":"{:,.0f}","Vận chuyển":"{:,.0f}","Thiếu hụt":"{:,.0f}",
        "Stockout":"{:.2%}","Tồn Retail":"{:.0f}","Tồn WH":"{:.0f}"
    }), use_container_width=True, height=280)
    csv = df.to_csv(index=False)
    st.download_button("📥 Tải CSV", csv, f"apple_store_{days}days.csv", mime="text/csv")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#6c757d; font-size:0.75rem;'>
    <strong>Apple Store Inventory AI</strong> · 
    Based on SAC-AlphaLR (Zhang et al., 2025) · 
    <a href='https://github.com/HaoTrieuQuoc/Reinforcement-Learning-with-Inventory-Inbounding' target='_blank'>GitHub</a>
</div>
""", unsafe_allow_html=True)
