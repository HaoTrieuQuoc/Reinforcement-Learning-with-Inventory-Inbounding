"""Verify SAC outputs vary by week."""
import sys, os, numpy as np, torch
os.environ["PYTHONWARNINGS"] = "ignore"
sys.path.insert(0, ".")
from env.weekly_retail_env import WeeklyRetailEnv
from env.advanced_demand_generator import HolidayDemandGenerator
from agent.sac_alphalr import SACAlphaLR
from config import *

hd = {20: {"name":"Tet","width":14,"peak_per_product":[3.5,2.5,2.0,3.0,3.5]},
      200: {"name":"Back to School","width":21,"peak_per_product":[1.5,3.5,3.0,1.5,1.5]}}
dg = HolidayDemandGenerator(mean=np.array([15,8,4,7,20]), holidays=hd)

m = SACAlphaLR(26, 5, MAX_ORDER, "cpu")
m.actor.load_state_dict(torch.load("outputs/actor.pth", map_location="cpu"))

env = WeeklyRetailEnv(demand_generator=dg)
state = env.reset()

print(f"Week  iPhone  iPad  MacBk  Watch  AirPd  m2%   Holiday")
print("-" * 55)
orders = []
for w in range(52):
    a = m.select_action(state, deterministic=True)
    ns, r, done, info = env.step(a)
    orders.append(a)
    m2 = info.get("retail_m2_pct", 0)
    # Check if this week has a holiday
    day = w * 7
    holiday = ""
    if 6 <= day <= 34:
        holiday = "TET"
    if 179 <= day <= 221:
        holiday = "BACK2SCHOOL"
    if w < 6 or "TET" in holiday or "BACK2SCHOOL" in holiday:
        print(f"{w+1:3d}   {a[0]:6.0f}  {a[1]:5.0f}  {a[2]:5.0f}  {a[3]:5.0f}  {a[4]:5.0f}  {m2:3.0f}%  {holiday}")
    state = ns
    if done:
        break

orders_arr = np.array(orders)
var = np.var(orders_arr, axis=0)
print()
print(f"Variance (should be > 10 if actions vary):")
for i, p in enumerate(["iPhone", "iPad", "MacBook", "Watch", "AirPods"]):
    status = "OK" if var[i] > 10 else "LOW!"
    print(f"  {p}: var={var[i]:.0f}  {status}")
