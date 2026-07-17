import os, sys, numpy as np, warnings
warnings.filterwarnings("ignore")
import streamlit as st, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import *
from env.weekly_retail_env import WeeklyRetailEnv, RETAIL_STORAGE_COST_DAY, SHORTAGE_PENALTY_UNIT, RETAIL_FOOTPRINT_M2, RETAIL_STORE_AREA_M2
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent

P = ["iPhone","iPad","MacBook","Watch","AirPods"]
MONTHS = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]
HOL_TAG = {1:"Tết",4:"Summer Sale",7:"Back to School",9:"Mid-Autumn",10:"Black Friday",11:"Christmas",12:"New Year"}
_BP = BUSINESS_CONFIG["holidays"]
HOLIDAY_PEAKS = {d: np.array(v["peak_per_product"], dtype=np.float32) for d, v in _BP.items()}
HOLIDAY_DAY_NAMES = {d: v["name"] for d, v in _BP.items()}
ALGO_COLORS = {"Ngẫu nhiên":"#e74c3c","Q-learning":"#2196F3","SARSA":"#9C27B0","SAC-AlphaLR":"#2ecc71"}

st.set_page_config(page_title="Quản lý nhập hàng Apple Store", layout="wide")
st.markdown("""
<style>
    *{font-family:'Segoe UI',sans-serif}
    .big{font-size:1.8rem;font-weight:700;margin:0}
    .sub{color:#666;margin:0 0 12px 0}
    .s{font-size:1.1rem;font-weight:600;margin:20px 0 10px 0;padding-bottom:4px;border-bottom:2px solid #eee}
    .m{background:white;border-radius:10px;padding:14px;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.06)}
    .wa{background:#fff3e0;color:#e65100;font-size:0.75rem;padding:8px 12px;border-radius:8px;margin:8px 0}
    .card{background:#f8f9fa;border-radius:10px;padding:12px;border:1px solid #e9ecef;text-align:center;margin-bottom:8px}
</style>
""", unsafe_allow_html=True)

st.markdown("<p class='big'>iPhone, iPad, MacBook, Watch, AirPods</p>", unsafe_allow_html=True)
st.markdown("<p class='sub'>Mô phỏng nhập hàng theo tuần · So sánh 4 thuật toán · Tối ưu chi phí lưu kho</p>", unsafe_allow_html=True)

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown("### Cấu hình")
    show_detail = st.checkbox("Hiện chi tiết 52 tuần", True)
    run = st.button("Chạy mô phỏng năm", use_container_width=True, type="primary")
    with st.expander("Nhu cầu ngày thường", expanded=False):
        d_vals = [st.number_input(P[i],1,200,[6,4,2,4,10][i],key=f"d_{i}") for i in range(5)]
    with st.expander("Hệ số ngày lễ", expanded=False):
        hols = {20:st.slider("Tết (20)",1.0,5.0,3.0,0.1,key="h1"),100:st.slider("Summer Sale (100)",1.0,5.0,1.5,0.1,key="h2"),200:st.slider("Back to School (200)",1.0,5.0,2.0,0.1,key="h3"),250:st.slider("Mid-Autumn (250)",1.0,5.0,1.3,0.1,key="h4"),300:st.slider("Black Friday (300)",1.0,5.0,2.5,0.1,key="h5"),330:st.slider("Christmas (330)",1.0,5.0,2.2,0.1,key="h6"),355:st.slider("New Year (355)",1.0,5.0,2.0,0.1,key="h7")}

# ===== POLICIES =====
def policy_random(env, s): return np.random.uniform(0, MAX_ORDER)
def run_one_year(pf, fn):
    e=fn(); ws=[]; s=e.reset(); done=False
    for _ in range(52):
        a=pf(e,s); ns,r,done,info=e.step(a)
        info["order_qty"]=np.asarray(info["order_qty"]).tolist(); ws.append(info); s=ns
        if done: break
    return ws
def run_agent(ag, fn, te=200):
    e=fn(); ag.train_episode(e,episodes=te)
    e2=fn(); s=e2.reset(); ws=[]
    for _ in range(52):
        a=ag.act(s,train=False); ns,r,done,info=e2.step(a)
        info["order_qty"]=np.asarray(info["order_qty"]).tolist(); ws.append(info); s=ns
        if done: break
    return ws
def run_sac(demand, holidays):
    try:
        from agent.sac_alphalr import SACAlphaLR; import torch
        sd,ad=26,5; ag=SACAlphaLR(sd,ad,MAX_ORDER,"cpu")
        if os.path.exists("outputs/actor.pth"):
            sdic=torch.load("outputs/actor.pth",map_location="cpu")
            fc1=sdic[list(sdic.keys())[1]]; mw=sdic[list(sdic.keys())[-3]]
            if fc1.shape[1]==sd and mw.shape[0]==ad:
                ag.actor.load_state_dict(sdic); ag.actor.eval()
                env=WeeklyRetailEnv(demand_generator=HolidayDemandGenerator(mean=demand,holidays=holidays))
                s=env.reset(); ws=[]
                for _ in range(52):
                    a=ag.select_action(s,deterministic=True); ns,r,done,info=env.step(a)
                    info["order_qty"]=np.asarray(info["order_qty"]).tolist(); ws.append(info); s=ns
                    if done: break
                return ws
    except: pass
    return None

# ===== RUN =====
if run:
    demand_arr=np.array(d_vals,dtype=np.float32)
    hd={}
    for d,sv in hols.items():
        dp=HOLIDAY_PEAKS.get(d,np.ones(5)); ps=sv/np.mean(dp); sc=np.maximum(dp*ps,1.0)
        hd[d]={"name":HOLIDAY_DAY_NAMES.get(d,""),"width":14 if d in[20,330,355] else(21 if d==200 else(7 if d in[100,300] else 5)),"peak_per_product":sc.tolist()}
    WEEK_HOLIDAYS={}
    for d,n in HOLIDAY_DAY_NAMES.items():
        w=d//7
        if w not in WEEK_HOLIDAYS: WEEK_HOLIDAYS[w]=[]
        WEEK_HOLIDAYS[w].append(n)

    with st.spinner("Đang chạy 4 thuật toán..."):
        def me(): return WeeklyRetailEnv(demand_generator=HolidayDemandGenerator(mean=demand_arr,holidays=hd))
        results={}
        results["Ngẫu nhiên"]=run_one_year(policy_random,me)
        results["Q-learning"]=run_agent(QLearningAgent(),me,te=200)
        results["SARSA"]=run_agent(SARSAAgent(),me,te=200)
        sac_res=run_sac(demand_arr,hd)
        if sac_res: results["SAC-AlphaLR"]=sac_res

    # ===== TỔNG QUAN =====
    st.markdown("<div class='s'>Tổng chi phí cả năm — 4 thuật toán</div>", unsafe_allow_html=True)
    totals={n:sum(w["total_cost"] for w in ws) for n,ws in results.items()}
    base=totals.get("Ngẫu nhiên",1)
    cols=st.columns(len(results))
    best_algo=min(totals,key=totals.get)
    for col,(n,tot) in zip(cols,sorted(totals.items(),key=lambda x:x[1])):
        ib=n==best_algo; sv_pct=(base-tot)/base*100; c=ALGO_COLORS.get(n,"#666")
        rev_ann=sum(w.get("revenue",0) for w in results[n])/1e9
        profit_ann=(rev_ann*1e9-tot)/1e9
        col.markdown(f"<div class='card' style='border-top:4px solid {c}'><div style='font-size:0.85rem;font-weight:600'>{n}</div><div style='font-size:1.5rem;font-weight:700;color:{c}'>{tot/1e9:.1f}B</div><div style='font-size:0.7rem;color:#888'>Chi phí | {'THẤP NHẤT' if ib else f'Tiết kiệm {sv_pct:.1f}%'}</div></div>",unsafe_allow_html=True)

    # ===== DOANH THU =====
    st.markdown("<div class='s'>Doanh thu và lợi nhuận ước tính</div>", unsafe_allow_html=True)
    rev_rows=[]
    for n,ws in results.items():
        rev=sum(w.get("revenue",0) for w in ws); tc=sum(w["total_cost"] for w in ws); lp=rev-tc
        rev_rows.append({"Thuật toán":n,"Doanh thu (tỷ)":f"{rev/1e9:.1f}","Chi phí (tỷ)":f"{tc/1e9:.1f}","Lợi nhuận (tỷ)":f"{lp/1e9:.1f}","Biên LN":f"{lp/rev*100:.1f}%" if rev>0 else ""})
    st.dataframe(pd.DataFrame(rev_rows),use_container_width=True,hide_index=True)

    # ===== CHI PHÍ LƯU KHO =====
    st.markdown("<div class='s'>Chi phí lưu kho — So sánh tiết kiệm</div>", unsafe_allow_html=True)
    import matplotlib.pyplot as plt
    algo_names=list(results.keys())
    stor_costs=[sum(w["storage"] for w in results[n])/1e9 for n in algo_names]
    rand_stor=stor_costs[0]
    savings=[rand_stor-s for s in stor_costs]
    colors=[ALGO_COLORS.get(n,"#888") for n in algo_names]
    fig,ax=plt.subplots(figsize=(10,4))
    bars=ax.bar(algo_names,stor_costs,color=colors,alpha=0.8,width=0.5)
    for bar,sc,sav in zip(bars,stor_costs,savings):
        y=bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2,y+0.05,f"{sc:.2f}B\n(Tiết kiệm {sav:.2f}B)",ha="center",va="bottom",fontsize=8)
    ax.set_ylabel("Tỷ VND"); ax.set_title("Chi phí lưu kho cả năm"); ax.grid(True,alpha=0.2); plt.tight_layout()
    st.pyplot(fig)

    # ===== CƠ CẤU CHI PHÍ =====
    st.markdown("<div class='s'>Cơ cấu chi phí — 4 thuật toán</div>", unsafe_allow_html=True)
    struct_rows=[]
    for n,ws in results.items():
        pt=sum(w["procurement"] for w in ws); st_c=sum(w["storage"] for w in ws); sht=sum(w["shortage"] for w in ws); t=pt+st_c+sht
        struct_rows.append({"Thuật toán":n,"Mua (tỷ)":f"{pt/1e9:.2f}","Kho (tỷ)":f"{st_c/1e9:.2f}","Thiếu (tỷ)":f"{sht/1e9:.2f}","Tổng (tỷ)":f"{t/1e9:.2f}","Mua %":f"{pt/t*100:.1f}%" if t>0 else "","Kho %":f"{st_c/t*100:.1f}%" if t>0 else "","Thiếu %":f"{sht/t*100:.1f}%" if t>0 else ""})
    st.dataframe(pd.DataFrame(struct_rows),use_container_width=True,hide_index=True)

    # ===== BIỂU ĐỒ THÁNG =====
    st.markdown("<div class='s'>Chi phí theo tháng</div>", unsafe_allow_html=True)
    dpm=[31,28,31,30,31,30,31,31,30,31,30,31]; mb=np.cumsum([0]+dpm)
    fig,ax=plt.subplots(figsize=(15,4.5)); x=np.arange(12); width=0.18
    for idx,(n,ws) in enumerate(results.items()):
        monthly=np.zeros(12)
        for w,info in enumerate(ws):
            m=next(i for i in range(12) if mb[i]<=w*7<mb[i+1]); monthly[m]+=info["total_cost"]
        offset=(idx-len(algo_names)/2+0.5)*width; ax.bar(x+offset,monthly/1e9,width,label=n,color=ALGO_COLORS.get(n,"#888"),alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"{MONTHS[m]}\n{HOL_TAG.get(m+1,'')}" for m in range(12)],fontsize=7)
    ax.set_ylabel("Tỷ VND"); ax.legend(fontsize=8); ax.grid(True,alpha=0.2); plt.tight_layout()
    st.pyplot(fig)

    # ===== CHI TIẾT TUẦN =====
    if show_detail:
        st.markdown("<div class='s'>Chi tiết 52 tuần (xem từng thuật toán)</div>", unsafe_allow_html=True)
        tabs=st.tabs(list(results.keys()))
        for ti,(n,ws) in enumerate(results.items()):
            with tabs[ti]:
                detail=[]
                for w,info in enumerate(ws):
                    oq=np.asarray(info.get("order_qty",[0]*5))
                    row={"Tuần":w+1,"Lễ":", ".join(WEEK_HOLIDAYS.get(w,[]))}
                    for i in range(5): row[P[i]]=int(oq[i]) if len(oq)>i else 0
                    ia=np.asarray(info.get("inventory_after",[0]*5)); tm=info.get("retail_m2_capacity",1)
                    for i in range(5):
                        pa=ia[i]*RETAIL_FOOTPRINT_M2[i]; row[f"{P[i]} %DS"]=f"{pa/tm*100:.0f}%"
                    row["DS (m²)"]=f"{info.get('retail_m2_after_order',0):.1f}"; row["DS %"]=f"{info.get('retail_m2_pct',0):.0f}%"
                    row["Mua (tr)"]=f"{info['procurement']/1e6:.0f}"; row["Kho (tr)"]=f"{info['storage']/1e6:.0f}"; row["Thiếu (tr)"]=f"{info['shortage']/1e6:.0f}"
                    row["ĐV thiếu"]=info.get("stockout_units",0); row["Bán được (tr)"]=f"{info.get('revenue',0)/1e6:.0f}"; row["Tổng (tr)"]=f"{info['total_cost']/1e6:.0f}"
                    detail.append(row)
                df=pd.DataFrame(detail)
                with st.expander("Giải thích bảng", expanded=False):
                    st.markdown("""
                    - **Mua (tr)**: Tiền mua hàng từ Apple Distributor (triệu VND)
                    - **Kho (tr)**: Chi phí lưu kho tuần đó (triệu VND)
                    - **Thiếu (tr)**: Phạt vì không có hàng bán (triệu VND)
                    - **Bán được (tr)**: Doanh thu bán hàng (triệu VND)
                    - **DS (m²)**: Diện tích kho đang dùng sau khi nhập
                    - **DS %**: % kho đã dùng / tổng {:.0f} m². Lý tưởng: 80-95%
                    - **iPhone % DS**: % tổng diện tích kho mà iPhone chiếm
                    """.format(RETAIL_STORE_AREA_M2))
                st.dataframe(df,use_container_width=True,hide_index=True,height=500)
                csv=pd.DataFrame([{"week":w+1,"holiday":", ".join(WEEK_HOLIDAYS.get(w,[])),**{f"order_{P[i].lower()}":int(np.asarray(info.get("order_qty",[0]*5))[i]) if i<len(np.asarray(info.get("order_qty",[0]*5))) else 0 for i in range(5)},"procurement":info["procurement"],"storage":info["storage"],"shortage":info["shortage"],"revenue":info.get("revenue",0),"total":info["total_cost"]} for w,info in enumerate(ws)]).to_csv(index=False)
                st.download_button(f"Tải CSV ({n})",csv,f"apple_{n.lower().replace(' ','_')}.csv")

    # ===== CHI TIẾT NGÀY LỄ =====
    st.markdown("---")
    st.markdown("**Hệ số ngày lễ theo từng sản phẩm:**")
    for d in sorted(hols.keys()):
        ps=HOLIDAY_PEAKS.get(d,np.ones(5)); pst=", ".join([f"{P[i]}={ps[i]:.1f}x" for i in range(5)])
        st.markdown(f"- Ngày {d}: {HOLIDAY_DAY_NAMES.get(d,'')} | {pst}")
else:
    st.info("Chọn thông số bên trái và nhấn **Chạy mô phỏng năm** để so sánh 4 thuật toán")
    initial_m2=sum(np.array([50,30,15,30,80])*RETAIL_FOOTPRINT_M2)
    st.markdown(f"<div class='wa'>Kho retail: <strong>{RETAIL_STORE_AREA_M2:.0f} m²</strong> | Hàng tồn ban đầu: <strong>{initial_m2:.1f} m² ({initial_m2/RETAIL_STORE_AREA_M2*100:.0f}%)</strong> | Mỗi tuần: quyết định nhập 5 sản phẩm</div>",unsafe_allow_html=True)
    st.markdown("""
    | Thuật toán | Loại | Huấn luyện |
    |---|---|---|
    | Ngẫu nhiên | Baseline | Không |
    | Q-learning | Tabular RL | 200 episodes |
    | SARSA | On-policy RL | 200 episodes |
    | SAC-AlphaLR | Deep RL | 200 episodes (pre-trained) |
    """)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;font-size:0.75rem'>Quản lý nhập hàng Apple Store — SAC-AlphaLR</div>",unsafe_allow_html=True)
