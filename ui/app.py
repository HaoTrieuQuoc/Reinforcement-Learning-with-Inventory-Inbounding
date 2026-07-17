import os, sys, numpy as np
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from env.weekly_retail_env import WeeklyRetailEnv, RETAIL_STORAGE_COST_DAY, SHORTAGE_PENALTY_UNIT, PLAN_DAYS
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent

P = ["iPhone","iPad","MacBook","Watch","AirPods"]
MONTHS = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]
HOL_TAG = {1:"Tết",4:"Summer Sale",7:"Back to School",9:"Mid-Autumn",10:"Black Friday",11:"Christmas",12:"New Year"}
ALGO_COLORS = {"Ngẫu nhiên":"#e74c3c","Q-learning":"#2196F3","SARSA":"#9C27B0","SAC-AlphaLR":"#2ecc71"}

st.set_page_config(page_title="Weekly Order Optimizer - Apple Store", page_icon="📦", layout="wide")
st.markdown("""
<style>
    *{font-family:'Segoe UI',sans-serif}
    .big{font-size:2rem;font-weight:800;margin:0}
    .sub{color:#888;margin:0 0 16px 0}
    .s{font-size:1.2rem;font-weight:700;margin:24px 0 12px 0;padding-bottom:4px;border-bottom:2px solid #eee}
    .m{background:white;border-radius:10px;padding:14px;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.06)}
    .wa{background:#fff3e0;color:#e65100;font-size:0.75rem;padding:8px 12px;border-radius:8px;margin:8px 0}
    .algo-card{background:#f8f9fa;border-radius:12px;padding:12px;border:1px solid #e9ecef;text-align:center;margin-bottom:8px}
</style>
""", unsafe_allow_html=True)

st.markdown("<p class='big'>📦 Apple Store — Weekly Order Optimizer</p>", unsafe_allow_html=True)
st.markdown("<p class='sub'>So sánh 4 thuật toán · Tối thiểu chi phí retail · Nhập theo tuần</p>", unsafe_allow_html=True)

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình")
    show_detail = st.checkbox("Hiện chi tiết từng tuần", True)
    run = st.button("▶ Chạy mô phỏng + so sánh 5 thuật toán", use_container_width=True, type="primary")
    
    with st.expander("📊 Nhu cầu ngày thường", expanded=False):
        d_vals = [st.number_input(P[i],1,500,[15,8,4,7,20][i],key=f"d_{i}") for i in range(5)]
    
    with st.expander("🎉 Hệ số ngày lễ", expanded=False):
        hols = {
            20:st.slider("Tết (20)",1.0,5.0,3.0,0.1,key="h1"),
            100:st.slider("Summer Sale (100)",1.0,5.0,1.8,0.1,key="h2"),
            200:st.slider("Back to School (200)",1.0,5.0,2.0,0.1,key="h3"),
            250:st.slider("Mid-Autumn (250)",1.0,5.0,1.5,0.1,key="h4"),
            300:st.slider("Black Friday (300)",1.0,5.0,2.8,0.1,key="h5"),
            330:st.slider("Christmas (330)",1.0,5.0,2.2,0.1,key="h6"),
            355:st.slider("New Year (355)",1.0,5.0,2.0,0.1,key="h7"),
        }

# ===== POLICIES =====
def policy_random(env, state):
    return np.random.uniform(0, MAX_ORDER)

def run_one_year(policy_fn, env_fn, **kwargs):
    """Run 52 weeks using a stateless policy function."""
    env = env_fn()
    weeks = []
    s = env.reset()
    done = False
    for _ in range(52):
        a = policy_fn(env, s)
        ns, r, done, info = env.step(a)
        info["order_qty"] = np.asarray(info["order_qty"]).tolist()
        weeks.append(info)
        s = ns
        if done:
            break
    return weeks

def run_agent(agent, env_fn, train_episodes=100):
    """Run an RL agent (Q-learning / SARSA) after training."""
    env = env_fn()
    agent.train_episode(env, episodes=train_episodes)
    # Evaluate
    env2 = env_fn()
    state = env2.reset()
    weeks = []
    for _ in range(52):
        a = agent.act(state, train=False)
        ns, r, done, info = env2.step(a)
        info["order_qty"] = np.asarray(info["order_qty"]).tolist()
        weeks.append(info)
        state = ns
        if done:
            break
    return weeks

def run_sac(demand, holidays):
    """Run SAC-AlphaLR if a compatible pre-trained model exists."""
    try:
        from agent.sac_alphalr import SACAlphaLR
        import torch
        sd, ad = 26, 5
        agent = SACAlphaLR(sd, ad, MAX_ORDER, "cpu")
        if os.path.exists("outputs/actor.pth"):
            state_dict = torch.load("outputs/actor.pth", map_location="cpu")
            # Check shape compatibility: first layer weight should be (256, 26)
            fc1_w = state_dict[list(state_dict.keys())[1]]
            last_w = state_dict[list(state_dict.keys())[-2]]
            if fc1_w.shape[1] == sd and last_w.shape[1] == ad:
                agent.actor.load_state_dict(state_dict)
                agent.actor.eval()
                env = WeeklyRetailEnv(demand_generator=HolidayDemandGenerator(mean=demand, holidays=holidays))
                state = env.reset()
                weeks = []
                for _ in range(52):
                    a = agent.select_action(state, deterministic=True)
                    ns, r, done, info = env.step(a)
                    info["order_qty"] = np.asarray(info["order_qty"]).tolist()
                    weeks.append(info)
                    state = ns
                    if done: break
                return weeks
    except Exception as e:
        pass
    return None

# ===== RUN =====
if run:
    demand_arr = np.array(d_vals, dtype=np.float32)
    hd = {d:{"name":"","width":14 if d in[20,330,355] else(21 if d==200 else(7 if d in[100,300] else 5)),"peak":v} for d,v in hols.items()}
    
    with st.spinner("⏳ Đang chạy 4 thuật toán..."):
        def make_env():
            return WeeklyRetailEnv(demand_generator=HolidayDemandGenerator(mean=demand_arr, holidays=hd))
        
        results = {}
        results["Ngẫu nhiên"] = run_one_year(policy_random, make_env)
        results["Q-learning"] = run_agent(QLearningAgent(), make_env, train_episodes=200)
        results["SARSA"] = run_agent(SARSAAgent(), make_env, train_episodes=200)
        sac_res = run_sac(demand_arr, hd)
        if sac_res:
            results["SAC-AlphaLR"] = sac_res
    
    # ===== SUMMARY =====
    st.markdown("<div class='s'>📊 Tổng chi phí cả năm — So sánh 5 thuật toán</div>", unsafe_allow_html=True)
    
    totals = {name: sum(w["total_cost"] for w in weeks) for name, weeks in results.items()}
    baseline = totals.get("Ngẫu nhiên", 1)
    
    cols = st.columns(len(results))
    best_name = min(totals, key=totals.get)
    for col, (name, total) in zip(cols, sorted(totals.items(), key=lambda x: x[1])):
        is_best = name == best_name
        savings_pct = (baseline - total) / baseline * 100
        color = ALGO_COLORS.get(name, "#666")
        col.markdown(f"""
        <div class='algo-card' style='border-top:4px solid {color};'>
            <div style='font-size:0.85rem;font-weight:600;'>{name}</div>
            <div style='font-size:1.6rem;font-weight:800;color:{color};'>{total/1e9:.2f}B</div>
            <div style='font-size:0.75rem;color:#888;'>{'✅ TỐT NHẤT' if is_best else f'Tiết kiệm {savings_pct:.1f}% so với ngẫu nhiên'}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # ===== COST STRUCTURE =====
    st.markdown("<div class='s'>🧩 Cơ cấu chi phí theo từng thuật toán</div>", unsafe_allow_html=True)
    
    struct_rows = []
    for name, weeks in results.items():
        pt = sum(w["procurement"] for w in weeks)
        st_c = sum(w["storage"] for w in weeks)
        sht = sum(w["shortage"] for w in weeks)
        t = pt + st_c + sht
        struct_rows.append({"Thuật toán": name,
            "Mua (B)": f"{pt/1e9:.2f}", "Kho (B)": f"{st_c/1e9:.2f}",
            "Thiếu (B)": f"{sht/1e9:.2f}", "Tổng (B)": f"{t/1e9:.2f}",
                    "Mua %": f"{pt/t*100:.1f}%" if t>0 else "",
                    "Kho %": f"{st_c/t*100:.1f}%" if t>0 else "",
                    "Thiếu %": f"{sht/t*100:.1f}%" if t>0 else ""})
    st.dataframe(pd.DataFrame(struct_rows), use_container_width=True, hide_index=True)
    
    # ===== MONTHLY BARS =====
    st.markdown("<div class='s'>📈 Biểu đồ so sánh theo tháng</div>", unsafe_allow_html=True)
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    
    dpm = [31,28,31,30,31,30,31,31,30,31,30,31]
    mb = np.cumsum([0]+dpm)
    
    fig, ax = plt.subplots(figsize=(15, 5.5))
    x = np.arange(12)
    width = 0.15
    algos = list(results.keys())
    
    for idx, (name, weeks) in enumerate(results.items()):
        monthly = np.zeros(12)
        for w, info in enumerate(weeks):
            m = next(i for i in range(12) if mb[i] <= w*7 < mb[i+1])
            monthly[m] += info["total_cost"]
        offset = (idx - len(algos)/2 + 0.5) * width
        color = ALGO_COLORS.get(name, "#888")
        ax.bar(x + offset, monthly/1e9, width, label=name, color=color, alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{MONTHS[m]}\n{HOL_TAG.get(m+1,'')}" for m in range(12)], fontsize=7)
    ax.set_ylabel("Tỷ VND"); ax.set_title("Chi phí theo tháng — 5 thuật toán"); ax.legend(fontsize=8); ax.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig)
    
    # ===== WEEKLY ORDER + DETAIL =====
    if show_detail:
        # Tab navigation: select algorithm to view details
        tabs = st.tabs(list(results.keys()))
        for ti, (name, weeks) in enumerate(results.items()):
            with tabs[ti]:
                st.markdown(f"**{name}** — chi tiết 52 tuần")
                detail = []
                for w, info in enumerate(weeks):
                    oq = np.asarray(info.get("order_qty", [0]*5))
                    row = {"Tuần": w+1}
                    for i in range(5):
                        row[f"📦{P[i]}"] = int(oq[i]) if len(oq) > i else 0
                    row["💰 Mua (tr)"] = f"{info['procurement']/1e6:.0f}"
                    row["🏪 Kho (tr)"] = f"{info['storage']/1e6:.0f}"
                    row["⚠️ Thiếu (tr)"] = f"{info['shortage']/1e6:.0f}"
                    row["📉 ĐV thiếu"] = info.get("stockout_units", 0)
                    row["💵 Tổng (tr)"] = f"{info['total_cost']/1e6:.0f}"
                    detail.append(row)
                df = pd.DataFrame(detail)
                st.dataframe(df, use_container_width=True, hide_index=True, height=500)
                
                csv = pd.DataFrame([{
                    "week": w+1,
                    **{f"order_{P[i].lower()}": int(np.asarray(info.get("order_qty",[0]*5))[i]) if i < len(np.asarray(info.get("order_qty",[0]*5))) else 0 for i in range(5)},
                    "procurement": info["procurement"], "storage": info["storage"],
                    "shortage": info["shortage"], "total": info["total_cost"]
                } for w,info in enumerate(weeks)]).to_csv(index=False)
                st.download_button(f"📥 Tải CSV ({name})", csv, f"apple_{name.lower().replace(' ','_')}.csv")

else:
    st.info("👈 Nhấn **Chạy mô phỏng** để so sánh 5 thuật toán")
    st.markdown(f"""
    <div class='wa'>
    <strong>⚠️ Cấu trúc chi phí:</strong> Phí thiếu hụt gấp <strong>10 lần</strong> giá nhập.
    (iPhone: phạt {SHORTAGE_PENALTY_UNIT[0]/1e6:.0f}tr/đv vs giá nhập 25tr) → <strong>thiếu hàng là không thể chấp nhận</strong>.
    Phí lưu kho: {RETAIL_STORAGE_COST_DAY[0]:,.0f} VND/iPhone/ngày (cao, vì là retail).
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    ### 4 thuật toán được so sánh
    
    | Thuật toán | Loại | Huấn luyện |
    |---|---|---|
    | ❌ **Ngẫu nhiên** | Baseline | Không |
    | 🧠 **Q-learning** | Tabular RL (off-policy) | 200 episodes (ngay khi chạy) |
    | 🧠 **SARSA** | Tabular RL (on-policy) | 200 episodes (ngay khi chạy) |
    | 🎯 **SAC-AlphaLR** | Deep RL | 200 episodes (pre-trained) |
    
    Mỗi tuần: agent quyết định nhập bao nhiêu mỗi sản phẩm (5 quyết định).
    Mục tiêu: tối thiểu tổng chi phí (Mua hàng + Lưu kho + Phạt thiếu).
    """)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;font-size:0.75rem;'>Apple Store Weekly Order Optimizer</div>", unsafe_allow_html=True)
