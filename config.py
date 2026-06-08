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
