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
    80,   # iPhone  — ~5 × daily demand
    50,   # iPad    — ~6 × daily demand
    25,   # MacBook — ~6 × daily demand
    40,   # Watch   — ~6 × daily demand
    120,  # AirPods — ~6 × daily demand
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
# m^2 per unit — includes shelf space, aisles, packaging. Calibrated for a
# medium Apple authorised reseller in Vietnam (e.g. FPT Shop flagship).
FOOTPRINT_M2 = np.array([
    0.15,   # iPhone  — small box, shelf-stacked
    0.20,   # iPad    — medium box
    0.35,   # MacBook — large box, low stacking
    0.08,   # Watch   — very small, can be bundled
    0.05,   # AirPods — tiny, high-density shelving
], dtype=np.float32)

# Total warehouse floor area (m^2) available for inventory.
# Derived from 20-day target buffers below – 300 m^2 leaves room for every
# product to hold ~20 days of stock at 1.5× safety multiplier while still
# forcing trade-offs (peak holiday demand can fill 80 %+ of the floor).
WAREHOUSE_AREA_M2 = 300.0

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

# Average daily demand per product on a normal (non-holiday) weekday.
# Used for sizing the warehouse target buffer. Should mirror the default
# values the HolidayDemandGenerator receives from BUSINESS_CONFIG.
AVG_DAILY_DEMAND = np.array([
    15,  # iPhone
    8,   # iPad
    4,   # MacBook
    7,   # Watch
    20,  # AirPods
], dtype=np.float32)

# Number of days of demand the warehouse itself should buffer against
# before replenishment arrives. Distinct from WH_TO_RETAIL_LEAD_TIME in
# env/multi_echelon_env.py (2 days, warehouse-to-retail transit only) —
# do not alias the two. This constant sizes warehouse-level stock, not
# transit time.
REPLENISHMENT_CYCLE_DAYS = 20

# ===================================
# BUSINESS CONFIG (editable by user)
# ===================================
# These values can be overridden at runtime through the UI.  They are
# duplicated inside HolidayDemandGenerator so the generator is
# self-contained; keep both copies in sync when changing defaults here.

BUSINESS_CONFIG = {
    "normal_daily_demand": [15, 8, 4, 7, 20],    # per product
    "holidays": {
        # day_of_year: {"name": …, "width": …, "peak": …}
        20:  {"name": "Tet Nguyen Dan",   "width": 14, "peak": 3.0},
        100: {"name": "Summer Sale",      "width": 7,  "peak": 1.8},
        200: {"name": "Back to School",   "width": 21, "peak": 2.0},
        250: {"name": "Mid-Autumn",       "width": 5,  "peak": 1.5},
        300: {"name": "Black Friday",     "width": 7,  "peak": 2.8},
        330: {"name": "Christmas",        "width": 14, "peak": 2.2},
        355: {"name": "New Year",         "width": 10, "peak": 2.0},
    },
}
