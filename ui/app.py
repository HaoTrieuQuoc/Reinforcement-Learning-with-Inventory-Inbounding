import os, sys, numpy as np
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from env.weekly_retail_env import WeeklyRetailEnv, RETAIL_STORAGE_COST_DAY, SHORTAGE_PENALTY_UNIT, PLAN_DAYS
from env.advanced_demand_generator import HolidayDemandGenerator

P = ["iPhone", "iPad", "MacBook", "Watch", "AirPods"]
MONTHS = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]
HOLIDAY_TAG = {1:"Tết",4:"Summer Sale",7:"Back to School",9:"Mid-Autumn",10:"Black Friday",11:"Christmas",12:"New Year"}

st.set_page_config(page_title="Apple Store - Weekly Order Optimizer", page_icon="📦", layout="wide")
st.markdown("""
<style>
    *{font-family:'Segoe UI',sans-serif}
    .big{font-size:2rem;font-weight:800;margin:0}
    .sub{color:#888;margin:0 0 16px 0}
    .card{background:#f8f9fa;border-radius:12px;padding:16px;border:1px solid #e9ecef;margin-bottom:8px}
    .s{font-size:1.2rem;font-weight:700;margin:24px 0 12px 0;padding-bottom:4px;border-bottom:2px solid #e9ecef}
    .m{background:white;border-radius:10px;padding:14px;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.06)}
    .g{color:#2ecc71;font-weight:700}
    .r{color:#e74c3c;font-weight:700}
    .ht{display:inline-block;background:#fff3e0;color:#e65100;border-radius:12px;padding:2px 10px;font-size:0.7rem;margin:2px}
    .wa{background:#fff3e0;color:#e65100;font-size:0.75rem;padding:8px 12px;border-radius:8px;margin:8px 0}
</style>
""", unsafe_allow_html=True)

st.markdown("<p class='big'>📦 Apple Store — Weekly Order Optimizer</p>", unsafe_allow_html=True)
st.markdown("<p class='sub'>Nhập hàng mỗi tuần · So sánh Chiến lược Dự báo vs Ngẫu nhiên · Mục tiêu: tối thiểu chi phí, không thiếu hàng</p>", unsafe_allow_html=True)

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình")
    show_detail = st.checkbox("Hiện chi tiết tuần + số lượng nhập", True)
    run = st.button("▶ Chạy mô phỏng 1 năm", use_container_width=True, type="primary")
    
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
def random_policy(env, state):
    """Ngẫu nhiên: mỗi tuần order đại 1 số."""
    return np.random.uniform(0, MAX_ORDER)

def smart_policy(env, state):
    """Dự báo: order đúng forecast + 30% buffer — đảm bảo không thiếu."""
    forecast = env._weekly_forecast()
    inv = env.inventory
    target = forecast * 1.3
    order = np.maximum(0, target - inv * 0.5)  # 50% inventory rollover
    return np.minimum(order, MAX_ORDER)

def run_year(demand, holidays):
    dg = HolidayDemandGenerator(mean=demand, holidays=holidays)
    
    rand_weeks, smart_weeks = [], []
    for policy, store in [(random_policy, rand_weeks), (smart_policy, smart_weeks)]:
        env = WeeklyRetailEnv(demand_generator=dg)
        state = env.reset()
        for _ in range(52):
            a = policy(env, state) if policy.__name__ == "smart_policy" else policy(env, state)
            ns, r, done, info = env.step(a)
            info["order_qty"] = np.array(info["order_qty"], dtype=np.int32).tolist()
            store.append(info)
            state = ns
            if done: break
    return rand_weeks, smart_weeks

# ===== RUN =====
if run:
    demand_arr = np.array(d_vals, dtype=np.float32)
    hd = {d:{"name":"","width":14 if d in[20,330,355] else(21 if d==200 else(7 if d in[100,300] else 5)),"peak":v} for d,v in hols.items()}
    
    with st.spinner("⏳ Mô phỏng 2×52 tuần..."):
        rw, sw = run_year(demand_arr, hd)
    
    rt = sum(w["total_cost"] for w in rw)
    st_t = sum(w["total_cost"] for w in sw)
    savings = rt - st_t
    saving_pct = savings / rt * 100 if rt > 0 else 0
    
    # === SUMMARY ===
    st.markdown("<div class='s'>📊 Kết quả cả năm</div>", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f"<div class='m'><div style='font-size:0.75rem;color:#888;'>Ngẫu nhiên (chi phí)</div><div class='r' style='font-size:1.8rem;'>{rt/1e9:.1f}B</div><div style='font-size:0.7rem;'>VND / năm</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='m'><div style='font-size:0.75rem;color:#888;'>Dự báo (chi phí)</div><div class='g' style='font-size:1.8rem;'>{st_t/1e9:.1f}B</div><div style='font-size:0.7rem;'>VND / năm</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='m'><div style='font-size:0.75rem;color:#888;'>Tiết kiệm</div><div class='g' style='font-size:1.8rem;'>{savings/1e9:.1f}B</div><div style='font-size:0.7rem;'>({saving_pct:.1f}%)</div></div>", unsafe_allow_html=True)
    
    c4.markdown(f"""
    <div class='m'>
        <div style='font-size:0.75rem;color:#888;'>Phí thiếu hụt</div>
        <div style='font-size:1rem;font-weight:700;'>{SHORTAGE_PENALTY_UNIT[0]/1e6:.0f}tr VND</div>
        <div style='font-size:0.7rem;color:#888;'>gấp 10× giá nhập → không thể chấp nhận thiếu</div>
    </div>
    """, unsafe_allow_html=True)
    
    # === COST STRUCTURE ===
    st.markdown("<div class='s'>🧩 Cơ cấu chi phí — Phương án Tối ưu</div>", unsafe_allow_html=True)
    pt = sum(w["procurement"] for w in sw)
    st_t_c = sum(w["storage"] for w in sw)
    sht = sum(w["shortage"] for w in sw)
    tot = pt + st_t_c + sht
    c1,c2,c3 = st.columns(3)
    for col,(val,color,label) in zip([c1,c2,c3],[(pt,"#1a73e8","🛒 Mua hàng"),(st_t_c,"#f39c12","🏪 Lưu kho (retail)"),(sht,"#e74c3c","⚠️ Thiếu hụt")]):
        p = val/tot*100 if tot > 0 else 0
        col.markdown(f"<div class='m' style='border-top:4px solid {color}'><div style='font-size:0.8rem;color:#888;'>{label}</div><div style='font-size:1.5rem;font-weight:700;color:{color};'>{p:.1f}%</div><div style='font-size:0.7rem;color:#888;'>{val/1e9:.1f}B VND</div></div>", unsafe_allow_html=True)
    
    # === MONTHLY TABLE ===
    st.markdown("<div class='s'>📅 So sánh theo tháng</div>", unsafe_allow_html=True)
    dpm = [31,28,31,30,31,30,31,31,30,31,30,31]
    mb = np.cumsum([0]+dpm)
    
    rm = {m:{"proc":0,"stor":0,"short":0,"total":0} for m in range(12)}
    sm = {m:{"proc":0,"stor":0,"short":0,"total":0} for m in range(12)}
    for w,info in enumerate(rw):
        m = next(i for i in range(12) if mb[i] <= w*7 < mb[i+1])
        rm[m]["total"] += info["total_cost"]; rm[m]["short"] += info["shortage"]
    for w,info in enumerate(sw):
        m = next(i for i in range(12) if mb[i] <= w*7 < mb[i+1])
        sm[m]["total"] += info["total_cost"]; sm[m]["stor"] += info["storage"]; sm[m]["short"] += info["shortage"]
    
    rows = []
    for m in range(12):
        sv = rm[m]["total"] - sm[m]["total"]
        svp = sv/max(rm[m]["total"],1)*100
        rows.append({"Tháng":MONTHS[m], "Ghi chú":HOLIDAY_TAG.get(m+1,""),
                     "Ngẫu nhiên (tỷ)":f"{rm[m]['total']/1e9:.2f}",
                     "Tối ưu (tỷ)":f"{sm[m]['total']/1e9:.2f}",
                     "Tiết kiệm (tỷ)":f"{sv/1e9:.2f}",
                     "%":f"{svp:.1f}%",
                     "Lưu kho (tỷ)":f"{sm[m]['stor']/1e9:.2f}",
                     "Thiếu (tỷ)":f"{sm[m]['short']/1e9:.2f}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    
    # === CHARTS ===
    st.markdown("<div class='s'>📊 Biểu đồ so sánh</div>", unsafe_allow_html=True)
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(1,2,figsize=(16,5))
    x = np.arange(12); w = 0.35
    rv = [rm[m]["total"]/1e9 for m in range(12)]
    sv2 = [sm[m]["total"]/1e9 for m in range(12)]
    ax[0].bar(x-w/2, rv, w, label="Ngẫu nhiên", color="#e74c3c", alpha=0.7)
    ax[0].bar(x+w/2, sv2, w, label="Tối ưu", color="#2ecc71", alpha=0.7)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{MONTHS[m]}"+("\n"+HOLIDAY_TAG.get(m+1,"")) for m in range(12)], fontsize=7)
    ax[0].set_ylabel("Tỷ VND"); ax[0].set_title("Chi phí theo tháng"); ax[0].legend(); ax[0].grid(True, alpha=0.2)
    ax[0].tick_params(axis="x", labelsize=7)
    
    cum_r = np.cumsum(rv); cum_s = np.cumsum(sv2)
    ax[1].fill_between(x, cum_s, cum_r, alpha=0.2, color="#e74c3c", label=f"Tiết kiệm: {savings/1e9:.1f}B")
    ax[1].plot(x, cum_r, "r-o", lw=2, ms=5, label="Ngẫu nhiên")
    ax[1].plot(x, cum_s, "g-o", lw=2, ms=5, label="Tối ưu")
    ax[1].set_xticks(x); ax[1].set_xticklabels(MONTHS); ax[1].set_ylabel("Tỷ VND")
    ax[1].set_title("Chi phí lũy kế"); ax[1].legend(); ax[1].grid(True, alpha=0.2)
    plt.tight_layout(); st.pyplot(fig)
    
    # === WEEKLY ORDER QUANTITY COMPARISON ===
    if show_detail:
        st.markdown("<div class='s'>📋 Số lượng nhập hàng theo tuần</div>", unsafe_allow_html=True)
        detail = []
        for w in range(min(len(sw), 52)):
            ri = rw[w] if w < len(rw) else None
            si = sw[w]
            row = {"Tuần": w+1, "Ngày": w*7+1}
            for i in range(5):
                row[f"DH {P[i]}"] = int(si.get("order_qty",[0]*5)[i]) if isinstance(si.get("order_qty",[]),(list,np.ndarray)) else 0
            row["CP Mua (tr)"] = f"{si['procurement']/1e6:.0f}"
            row["CP Kho (tr)"] = f"{si['storage']/1e6:.0f}"
            row["CP Thiếu (tr)"] = f"{si['shortage']/1e6:.0f}"
            if ri:
                row["ĐV thiếu (R)"] = ri.get("stockout_units",0)
            else:
                row["ĐV thiếu (R)"] = 0
            detail.append(row)
        st.dataframe(pd.DataFrame(detail), use_container_width=True, hide_index=True, height=450)
        
        # Download
        csv = pd.DataFrame([{
            "week": w+1,
            **{f"order_{P[i].lower()}": int(si["order_qty"][i]) if isinstance(si["order_qty"],(list,np.ndarray)) and i < len(si["order_qty"]) else 0 for i in range(5)},
            "procurement": si["procurement"], "storage": si["storage"], "shortage": si["shortage"], "total": si["total_cost"]
        } for w,si in enumerate(sw)]).to_csv(index=False)
        st.download_button("📥 Tải CSV (dữ liệu tối ưu)", csv, "apple_weekly_optimized.csv")

# ===== WELCOME =====
else:
    st.info("👈 Nhấn **Chạy mô phỏng 1 năm** để xem so sánh giữa Ngẫu nhiên và Chiến lược Dự báo")
    st.markdown(f"""
    <div class='wa'>
    <strong>⚠️ Lưu ý về chi phí:</strong> Phí thiếu hụt được đặt rất cao (gấp <strong>10 lần</strong> giá nhập).
    Một đơn vị iPhone thiếu = <strong>{SHORTAGE_PENALTY_UNIT[0]/1e6:.0f} triệu VND</strong> (giá nhập chỉ 25tr).
    → <strong>Không thể chấp nhận thiếu hàng.</strong> Agent buộc phải nhập đủ.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    ### Cách hoạt động
    | Chiến lược | Mô tả | Dự kiến |
    |---|---|---|
    | ❌ Ngẫu nhiên | Mỗi tuần order ngẫu nhiên 0→MAX_ORDER | Thiếu hàng nhiều → phí phạt cực lớn |
    | ✅ Dự báo | Forecast 7 ngày + 30% buffer, điều chỉnh theo tồn kho | Đủ hàng, tiết kiệm nhờ không bị phạt |

    Bài toán: Phí lưu kho retail cao → không được trữ quá nhiều.  
    Phí thiếu hụt cực cao → không được thiếu.  
    → Tìm lượng order tối ưu: vừa đủ, không thừa không thiếu.
    """)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;font-size:0.75rem;'>Apple Store Weekly Order Optimizer</div>", unsafe_allow_html=True)
