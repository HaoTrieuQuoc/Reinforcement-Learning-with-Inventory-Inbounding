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
    50,   # iPhone
    30,   # iPad
    15,   # MacBook
    30,   # Watch
    80,   # AirPods
], dtype=np.float32)

MAX_CAPACITY = np.array([
    80,   # iPhone
    60,   # iPad
    35,   # MacBook
    60,   # Watch
    150,  # AirPods
], dtype=np.float32)

MIN_INVENTORY = np.array([
    8,    # iPhone
    5,    # iPad
    3,    # MacBook
    5,    # Watch
    15,   # AirPods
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

# Cost (VND) charged per unit of unmet retail demand. WeeklyRetailEnv also
# loses the corresponding sale revenue, so this is an additional service-level
# surcharge rather than a second copy of the product's full value. Keep the
# rate separate from the derived vector so experiments can report the effective
# economics without reverse-engineering it.
#
# Originally a
# flat few hundred thousand VND/unit — roughly 1/250th of PURCHASE_COST
# (below, ~10-35M VND/unit). That ratio made "run the warehouse to zero
# and never reorder" the agent's rational optimum: eating the shortage
# penalty for hundreds of days in a row was cheaper than one restock, so
# the trained policy (verified via a full 365-day rollout) drained all 5
# products' warehouse stock within the first ~45 days and produced 63
# stockout days with zero reorders for the rest of the episode — the
# warehouse only ever emptied, never refilled, exactly the "chỉ đưa hàng
# ra, không nhập vào" behavior the dashboard surfaced. A stockout is worse
# than excess stock (lost sale vs. a holding cost), so this is priced
# above OVERSTOCK_WEIGHT's 2% of PURCHASE_COST, not below it: 10% per
# unit/day makes ~10 days of shortage cost as much as one restock,
# forcing the agent to reorder promptly instead of coasting on the
# penalty. Re-verify against a full rollout after retraining.
SHORTAGE_PENALTY_RATE = 0.10
SHORTAGE_PENALTY = (PURCHASE_COST * SHORTAGE_PENALTY_RATE).astype(np.float32)

# Annual inventory carrying-cost estimate for the weekly retail model. It
# includes capital tied up, space, handling, insurance, shrinkage, and
# obsolescence — not rent alone. A 20% lower-bound estimate is used from the
# commonly cited 20-30% annual carrying-cost range. Vietnam ready-built
# warehouse rents (~US$4.6-5.5/m²/month in 2025) are only a local sanity check;
# this is explicitly a model assumption, not a store lease or supplier invoice.
# Sources and observation periods are exposed by the dashboard economics
# metadata (plans/inventory-economics-observability/spec.md).
INVENTORY_CARRYING_RATE_ANNUAL = 0.20
RETAIL_STORAGE_COST_DAY = (
    PURCHASE_COST * INVENTORY_CARRYING_RATE_ANNUAL / 365.0
).astype(np.float32)

# Operating targets used by diagnostics, dashboard status and the explicit
# reward-shaping terms below. They do not change accounting profit or the fixed
# 25 m² hard constraint.
TARGET_FILL_RATE = 0.97
WARNING_FILL_RATE = 0.93
TARGET_MAX_END_INVENTORY_DAYS = 2.0

# Fixed-area retail replenishment schedule. The store still has exactly 25 m²;
# it receives the same policy decision at the start of the week and again after
# three selling days, reusing space freed by sales instead of increasing area.
# Keeping one 5-D action per decision preserves the SAC/Q-table architecture:
# each action component now means "units per scheduled delivery".
RETAIL_REPLENISHMENT_DAYS = (0, 3)

# Service-level reward shaping. The first 30 unmet units in a week retain only
# the ordinary economic shortage surcharge. Above that operational tolerance,
# an additional quadratic penalty targets tail weeks without pretending it is
# an accounting cost. At excess == target, the extra penalty equals `target`
# units charged at SERVICE_EXCESS_PENALTY_RATE × mean purchase cost; this gives
# the parameter a reproducible scale rather than an arbitrary raw VND weight.
WEEKLY_STOCKOUT_TARGET_UNITS = 30
SERVICE_EXCESS_PENALTY_RATE = 0.10

# Per-SKU companion to the aggregate 30-unit tail target. Without it, a policy
# can keep aggregate shortage acceptable by serving high-volume SKUs while one
# low-volume SKU collapses (observed MacBook fill 79.4%). Only shortage beyond
# the 93% warning fill-rate is shaped, with the same reproducible rate scale.
SERVICE_FILL_GAP_PENALTY_RATE = 0.10

# End-inventory balance term. It uses half the per-SKU service-gap rate so an
# equally normalized shortage remains twice as undesirable as excess stock,
# while still discouraging the SAC policy from buying its way to service by
# carrying more than TARGET_MAX_END_INVENTORY_DAYS at every week end.
INVENTORY_EXCESS_PENALTY_RATE = SERVICE_FILL_GAP_PENALTY_RATE * 0.5

# Residual SAC safety prior, calibrated from the fixed-area service frontier.
# Coverage 1.2 was the least-inventory candidate that passed aggregate/per-SKU
# service targets (97.45% fill, 1.40 ending inventory days across five seeds).
# After the Actor was frozen, a sweep on five fresh validation seeds selected
# 10% Actor control: it was the highest-profit candidate satisfying fill,
# per-SKU service, <=30 mean weekly shortage and <=2 ending-inventory-day gates.
# Full evidence is stored in outputs/service_residual_weight_ablation.json.
SERVICE_COVERAGE_FACTOR = 1.20
SAC_RESIDUAL_POLICY_WEIGHT = 0.10

# Selling price as a multiplier of PURCHASE_COST (a 25% retail markup, typical
# for consumer electronics distribution). Every step() previously debited
# order_cost (100% of PURCHASE_COST) with NO offsetting credit when that unit
# was later sold, while shortage_penalty was only 10% of PURCHASE_COST. That
# made "never order, eat the shortage penalty" the reward-optimal policy for
# every product: ordering 1 unit cost 1.0x normalized reward, a missed sale
# cost only 0.1x — a 10:1 ratio no amount of extra training could overturn,
# since it was the true optimum, not an exploration failure. Verified via a
# fixed-seed rollout showing 4/5 single-product agents converged to ~1
# unit/order regardless of demand or MAX_ORDER, even after doubling warm-up
# steps and episode count. Selling a unit must recover its own order_cost
# plus a margin, or ordering can never out-earn a shortage penalty.
MARGIN_MULTIPLIER = np.array([
    1.40,
    1.40,
    1.40,
    1.40,
    1.40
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
    50,   # iPhone  — ~8 × daily demand (6/day)
    35,   # iPad    — ~9 × daily demand (4/day)
    20,   # MacBook — ~10 × daily demand (2/day)
    35,   # Watch   — ~9 × daily demand (4/day)
    100,  # AirPods — ~10 × daily demand (10/day)
], dtype=np.float32)

MIN_ORDER = np.zeros(NUM_PRODUCTS, dtype=np.float32)

# Fraction a raw continuous order action must clear before env/single_product_env.py's
# step() rounds it up to a real unit, instead of down to 0. Default 0.5 (standard
# round-half-up) works fine for products whose optimal daily order sits well above 1
# unit. MacBook (MAX_ORDER=20, the smallest of the 5) doesn't: after splitting into
# per-product SAC agents (see env/single_product_env.py's module docstring), 4/5
# products learned real oscillating reorder behavior, but MacBook's deterministic
# policy converged to a raw order action that hovered at 0.15-0.49 across a full
# 365-day rollout, retrained with 2x the episodes and still never crossed 0.5. Root
# cause: rounding happens INSIDE step(), before reward is computed, so raw actions
# 0.1 and 0.49 both round to 0 and yield an IDENTICAL reward — the critic never sees
# any difference between them, so there's no gradient pushing the actor past the
# threshold once it lands in that dead zone. Lowering MacBook's threshold shrinks
# that dead zone (0 to 0.3 instead of 0 to 0.5) without touching the other 4
# products, whose policies already learned confidently above 0.5.
ORDER_ROUND_THRESHOLD = np.array([0.5, 0.5, 0.3, 0.5, 0.5], dtype=np.float32)

EPISODE_LENGTH = 365

REWARD_SCALE = 1e-8

# Scale applied to the PER-PRODUCT-NORMALIZED cost (see
# env/multi_echelon_env.py step()'s cost_per_product / PURCHASE_COST sum)
# used to compute the actual training reward. Distinct from REWARD_SCALE
# above, which only scales the raw-VND total_cost_value still reported in
# info["total_cost"] for the dashboard/eval — not used for the reward
# itself anymore. Once every cost term is divided by its own product's
# PURCHASE_COST, the resulting sum is already O(1-100) per day (e.g.
# order_cost_pp/PURCHASE_COST collapses to exactly order_to_wh, a raw
# unit count), not O(1e9), so no 1e-8-scale factor is needed — 1.0 keeps
# the reward in a range SAC's entropy tuning and Q-value targets handle
# comfortably without under- or over-scaling.
REWARD_SCALE_NORM = 1.0

# ===================================
# WAREHOUSE CAPACITY (CARTON-BASED)
# ===================================

# How many product units fit in one shipping/storage carton. Set directly
# from the business's real per-product case sizes (one carton = one fixed
# unit count per product), replacing the earlier footprint-derived estimate.
UNITS_PER_CARTON = np.array([
    20,  # iphone
    15,  # ipad
    10,  # macbook
    40,  # apple_watch
    30,  # airpods
], dtype=np.float32)

# Physical carton capacity of the warehouse as a whole (not per-rack — the
# dashboard's 3-rack visual grouping is a rendering choice, independent of
# this constant). Sized to roughly 1.8x the aggregate target buffer (see
# target_buffer in env/multi_echelon_env.py step()) — a real but generous
# backstop against extreme hoarding. Recomputed after UNITS_PER_CARTON was
# switched to real per-product case sizes above: those larger carton sizes
# drop the aggregate buffer from ~83 to ~28 cartons, so this constant was
# rescaled from 150 to ~50 to keep the same 1.8x ratio — leaving the old
# value at 150 would have loosened the hard cap to ~5.4x the buffer instead,
# letting the agent hoard far more before hitting the wall. The per-product
# OVERSTOCK_WEIGHT penalty (below) is the primary lever against hoarding;
# this constant is a hard wall, not the main disincentive. Retune again
# after the next post-migration rollout, same as OVERSTOCK_WEIGHT's own
# tuning history.
#
# Rescaled again after AVG_DAILY_DEMAND was tripled (5/3/1/2/6 -> 15/8/4/7/20)
# to match BUSINESS_CONFIG's real per-product daily demand. The aggregate
# target buffer grew from ~28 to ~80 cartons at the new demand, so 50 no
# longer keeps the 1.8x margin above it (it now sits BELOW the buffer,
# which would hard-cap ordering below what agents need) — rescaled to 144.
TOTAL_WAREHOUSE_CARTONS = 144.0

# Number of pallet racks the dashboard renders (multiple products share a
# rack's compartments — see dashboard/frontend/src/roomLayout.js). Purely
# a visualization constant; the env has no notion of per-rack capacity.
NUM_RACKS_VISUAL = 3

# Pallet slots displayed per rack (6 tiers x 3 slots) — matches the fixed
# pallet grid built in dashboard/frontend/src/main.js. Purely visual.
RACK_CAPACITY_CARTONS = 18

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
# env/multi_echelon_env.py), but an initial sanity-check rollout
# showed that scale contributes ~0.02% of total daily cost (invisible) —
# procurement_cost alone runs into the hundreds of millions/day and
# dwarfs even the existing storage-cost terms. First recalibrated to 0.5%
# of PURCHASE_COST per unit (double-digit % contribution under a hoarding
# rollout), but the trained agent still exploited the gap: holding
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

# Bonus (VND) awarded per unit of warehouse inventory when a product sits
# in the "well-filled" zone of its own target buffer (85%-100% utilization
# — see fill_efficiency_score in env/multi_echelon_env.py step(), which
# also scales this by 15% of target_buffer to keep the resulting bonus in
# the same order of magnitude as a typical overstock_penalty hit). Set to
# 30% of OVERSTOCK_WEIGHT so the bonus for filling up stays meaningfully
# smaller than the penalty for going over — an equal-or-larger bonus would
# make "hoard right up to the wall, eat the occasional overstock tick"
# profitable again, the same failure mode OVERSTOCK_WEIGHT's tuning
# history (above) already had to correct for. Deliberately keyed to each
# product's *own* target_buffer (same denominator OVERSTOCK_WEIGHT uses),
# not the aggregate TOTAL_WAREHOUSE_CARTONS — an aggregate-fill bonus
# would let the agent max out cheap-to-store products to look "full"
# while starving others, reopening that same exploit from a different
# angle.
FILL_EFFICIENCY_WEIGHT = OVERSTOCK_WEIGHT * 0.3

# Cost (VND) charged per unit warehouse inventory sits below MIN_INVENTORY.
# Symmetric counterpart to OVERSTOCK_WEIGHT — same per-unit rate, mirrored
# to the empty side of the target range instead of the full side. Added
# because a full-episode rollout showed the trained agent had no real
# incentive to keep the warehouse stocked at all: shortage_penalty only
# fires on an actual RETAIL stockout, and fill_efficiency_bonus tapers to
# zero right at 0 warehouse units, so for expensive products (iPhone,
# iPad) with a large enough initial retail buffer, draining the warehouse
# to 0 once and never reordering again was cost-free for the rest of the
# 365-day episode. This makes an empty warehouse cost something directly,
# independent of whether retail has happened to run out yet.
UNDERSTOCK_WEIGHT = OVERSTOCK_WEIGHT

# Average daily demand per product on a normal (non-holiday) weekday.
# Used for sizing the warehouse target buffer. Should mirror the default
# values the HolidayDemandGenerator receives from BUSINESS_CONFIG.
AVG_DAILY_DEMAND = np.array([
    6,   # iPhone  — flagship, hottest seller
    4,   # iPad    — popular for work/study
    2,   # MacBook — fewer but high value
    4,   # Watch   — steady accessory seller
    10,  # AirPods — most affordable, high volume
], dtype=np.float32)

# Number of days of demand the warehouse itself should buffer against
# before replenishment arrives. Distinct from WH_TO_RETAIL_LEAD_TIME in
# env/multi_echelon_env.py (2 days, warehouse-to-retail transit only) —
# do not alias the two. This constant sizes warehouse-level stock, not
# transit time.
REPLENISHMENT_CYCLE_DAYS = 20

# Per-product carton budget: each product's target-buffer share of
# TOTAL_WAREHOUSE_CARTONS. This is the ACTUAL hard cap env/multi_echelon_env.py
# enforces per product (not just an aggregate total) — a full-rollout check
# after the carton-size migration showed why an aggregate-only cap fails:
# the trained agent found it profitable to hoard AirPods (its cheapest
# PURCHASE_COST) up to the entire 50-carton aggregate ceiling by itself
# (reaching 1499 units, ~50 cartons), which silently zeroed out every other
# product's order every day for the rest of the episode — the aggregate cap
# in step() scales order_to_wh toward zero once ANY product's hoarding fills
# it, with no mechanism stopping one product from taking the whole budget.
# The other 4 products drained to 0 by day ~30 and produced 209 stockout
# days (a 76-day unbroken streak) despite SHORTAGE_PENALTY being correctly
# priced — the agent wasn't choosing to skip reordering, it was physically
# blocked from ever doing so. Giving each product its own slice of the
# budget (same split the dashboard already uses for its allocated_cartons
# display, so this makes it the actual enforced constraint instead of just
# a rendering number) closes that loophole: hoarding one product can no
# longer starve the others of warehouse space.
_TARGET_BUFFER_ALL = (
    MIN_INVENTORY + BUFFER_MULTIPLIER * AVG_DAILY_DEMAND * REPLENISHMENT_CYCLE_DAYS
)
_BUFFER_CARTONS_ALL = _TARGET_BUFFER_ALL / UNITS_PER_CARTON
PER_PRODUCT_CARTON_CAP = (
    TOTAL_WAREHOUSE_CARTONS * _BUFFER_CARTONS_ALL / np.sum(_BUFFER_CARTONS_ALL)
).astype(np.float32)

# ===================================
# BUSINESS CONFIG (editable by user)
# ===================================
# These values can be overridden at runtime through the UI.  They are
# duplicated inside HolidayDemandGenerator so the generator is
# self-contained; keep both copies in sync when changing defaults here.

BUSINESS_CONFIG = {
    "normal_daily_demand": [6, 4, 2, 4, 10],
    "holidays": {
        # Based on actual Viet Nam consumer behavior:
        # Tet: people buy new phones as gifts + self-upgrade. iPhone leads.
        20:  {"name": "Tet Nguyen Dan",   "width": 14, "peak_per_product": [3.5, 2.5, 2.0, 3.0, 3.5]},
        # Summer Sale: general discount season, moderate boost
        100: {"name": "Summer Sale",      "width": 7,  "peak_per_product": [1.5, 1.5, 1.3, 1.3, 1.5]},
        # Back to School: students need laptops/tablets
        200: {"name": "Back to School",   "width": 21, "peak_per_product": [1.3, 3.5, 3.0, 1.2, 1.3]},
        # Mid-Autumn: children festival, Watch + AirPods as gifts
        250: {"name": "Mid-Autumn",       "width": 5,  "peak_per_product": [1.2, 1.3, 1.0, 2.0, 1.5]},
        # Black Friday: big discounts, popular products sell out
        300: {"name": "Black Friday",     "width": 7,  "peak_per_product": [3.0, 2.5, 2.0, 2.0, 3.0]},
        # Christmas: gift giving, AirPods most popular gift item
        330: {"name": "Christmas",        "width": 14, "peak_per_product": [2.0, 2.0, 1.3, 2.5, 3.5]},
        # New Year: similar to Tet but smaller
        355: {"name": "New Year",         "width": 10, "peak_per_product": [2.0, 1.8, 1.5, 2.0, 2.5]},
    },
}
