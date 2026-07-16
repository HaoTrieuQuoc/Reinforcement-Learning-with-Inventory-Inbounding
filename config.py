# config.py

import numpy as np

PRODUCTS = [
    "iphone",
    "ipad",
    "macbook",
    "apple_watch",
    "airpods"
]

NUM_PRODUCTS = len(PRODUCTS)

# ===================================
# INVENTORY SETTINGS
# ===================================

INITIAL_INVENTORY = np.array([
    50,
    40,
    20,
    30,
    60
], dtype=np.float32)

MAX_CAPACITY = np.array([
    200,
    150,
    80,
    120,
    250
], dtype=np.float32)

MIN_INVENTORY = np.array([
    20,
    15,
    8,
    10,
    30
], dtype=np.float32)

# ===================================
# COST PARAMETERS (VND)
# ===================================

PURCHASE_COST = np.array([
    25000000,
    18000000,
    35000000,
    10000000,
    4000000
], dtype=np.float32)

PROCUREMENT_WEIGHT = np.array([
    1.0,
    0.9,
    0.95,
    0.85,
    0.8
], dtype=np.float32)

STORAGE_COST = np.array([
    5000,
    4000,
    8000,
    3000,
    1000
], dtype=np.float32)

TRANSPORT_COST = np.array([
    50000,
    40000,
    70000,
    25000,
    10000
], dtype=np.float32)

SHORTAGE_PENALTY = np.array([
    100000,
    80000,
    150000,
    50000,
    30000
], dtype=np.float32)

# ===================================
# BUDGET CONSTRAINTS
# ===================================

DAILY_BUDGET = 2_000_000_000

PER_PRODUCT_BUDGET = np.array([
    800_000_000,
    500_000_000,
    400_000_000,
    200_000_000,
    150_000_000
], dtype=np.float32)

# ===================================
# TRANSPORT CAPACITY
# ===================================

TRANSPORT_CAPACITY = 150

# ===================================
# REPLENISHMENT BOUNDS
# ===================================

MAX_ORDER = np.array([
    50,
    40,
    20,
    30,
    80
], dtype=np.float32)

MIN_ORDER = np.zeros(NUM_PRODUCTS, dtype=np.float32)

EPISODE_LENGTH = 365

REWARD_SCALE = 1e-8

# ===================================
# WAREHOUSE FOOTPRINT (AREA-BASED CAPACITY)
# ===================================

# m^2 occupied per unit of inventory. Estimates pending real measurements
# from the physical warehouse; revisit once actual product dimensions
# and shelving/packaging overhead are available.
FOOTPRINT_M2 = np.array([
    0.020,
    0.035,
    0.060,
    0.010,
    0.008
], dtype=np.float32)

# Total warehouse floor area (m^2) available for inventory storage.
# Deliberately tighter than the old unit-count WAREHOUSE_CAPACITY's
# implied footprint total (~45.4 m^2), forcing the agent to trade off
# space across products instead of treating capacity as unlimited.
WAREHOUSE_AREA_M2 = 40.0

# Per-product multiplier on (MIN_INVENTORY + demand-based buffer) used to
# size each product's "acceptable" warehouse stock level before the
# overstock penalty kicks in. Same value for all products today, but this
# is meant to be tuned per product/retail location by the business as
# real demand-variability data becomes available — do not collapse this
# back into a single scalar constant.
BUFFER_MULTIPLIER = np.array([
    1.5,
    1.5,
    1.5,
    1.5,
    1.5
], dtype=np.float32)

# Cost (VND) charged per unit of warehouse inventory held above its
# target buffer. Originally sized like WH_STORAGE_COST (see
# env/multi_echelon_env.py), but Phase 2's mandatory sanity-check rollout
# showed that scale contributes ~0.02% of total daily cost (invisible) —
# procurement_cost alone runs into the hundreds of millions/day and
# dwarfs even the existing storage-cost terms. First recalibrated to 0.5%
# of PURCHASE_COST per unit (double-digit % contribution under a hoarding
# rollout), but Phase 3's trained agent still exploited the gap: holding
# one excess unit "pays for itself" vs. reordering after
# purchase_cost / (0.005*purchase_cost) = 200 days, well inside the
# 365-day episode, so a long-horizon policy had no incentive to stop
# accumulating cheap-footprint/cheap-cost products (observed: AirPods
# hoarded to 978 units vs. a 210-unit target buffer). Recalibrated again
# to 2% of PURCHASE_COST per unit, cutting that payback period to 50
# days — re-verify against the trained policy (not just scripted
# rollouts) after retraining, since this is what actually exposed the
# gap the first time.
OVERSTOCK_WEIGHT = PURCHASE_COST * 0.02

# Static approximation of average daily demand per product, mirroring
# HolidayDemandGenerator.mean in env/advanced_demand_generator.py (the
# default demand generator). The generator's true running mean isn't
# otherwise exposed, so this is a fixed snapshot used only for sizing
# the warehouse target buffer, not for forecasting.
AVG_DAILY_DEMAND = np.array([
    5,
    3,
    1,
    2,
    6
], dtype=np.float32)

# Number of days of demand the warehouse itself should buffer against
# before replenishment arrives. Distinct from WH_TO_RETAIL_LEAD_TIME in
# env/multi_echelon_env.py (2 days, warehouse-to-retail transit only) —
# do not alias the two. This constant sizes warehouse-level stock, not
# transit time.
REPLENISHMENT_CYCLE_DAYS = 20
