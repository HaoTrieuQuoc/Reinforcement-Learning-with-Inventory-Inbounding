import numpy as np


class SeasonalDemandGenerator:

    def __init__(self, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.base_mean = np.array([5, 3, 1, 2, 6], dtype=np.float32)
        self.base_std = np.array([2, 1, 1, 1, 3], dtype=np.float32)

        self.day_of_week_effects = {
            0: 0.85, 1: 0.90, 2: 0.95, 3: 1.00,
            4: 1.10, 5: 1.20, 6: 1.15
        }

        self.product_seasonality = np.array([
            1.0, 1.0, 1.0, 1.0, 1.0
        ], dtype=np.float32)

        self.event_dates = {
            15: [0.5, 0.3, 0.1, 0.2, 0.4],
            30: [0.3, 0.2, 0.1, 0.1, 0.3],
            60: [0.8, 0.4, 0.2, 0.3, 0.5],
            90: [0.4, 0.6, 0.5, 0.2, 0.3],
            120: [0.2, 0.1, 0.3, 0.1, 0.2],
            180: [0.3, 0.5, 0.6, 0.4, 0.3],
            270: [0.6, 0.3, 0.2, 0.5, 0.4],
            300: [0.4, 0.2, 0.1, 0.3, 0.5],
            330: [0.5, 0.3, 0.2, 0.2, 0.6],
            355: [0.7, 0.4, 0.3, 0.4, 0.5],
        }

        self.product_growth_rates = np.array([
            0.0003, 0.0002, 0.0001, 0.0004, 0.0005
        ], dtype=np.float32)

    def generate(self, day, day_of_week=None):
        if day_of_week is None:
            day_of_week = day % 7

        dow_factor = self.day_of_week_effects[day_of_week]

        seasonal_factor = 1.0 + 0.3 * np.sin(
            2 * np.pi * day / 365.0
        )

        trend_factor = 1.0 + self.product_growth_rates * day

        event_boost = np.zeros(5, dtype=np.float32)
        for event_day, boosts in self.event_dates.items():
            days_since = day - event_day
            if 0 <= days_since <= 14:
                decay = np.exp(-days_since / 5.0)
                event_boost += np.array(boosts) * decay

        mean = (
            self.base_mean
            * dow_factor
            * seasonal_factor
            * trend_factor
        ) + event_boost

        std = self.base_std * (1.0 + 0.2 * np.sin(2 * np.pi * day / 365.0))

        demand = np.random.normal(mean, std)
        demand = np.maximum(demand, 0)
        return demand.astype(np.int32)


class ProductLaunchDemandGenerator:

    def __init__(self, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self.base_mean = np.array([5, 3, 1, 2, 6], dtype=np.float32)
        self.base_std = np.array([2, 1, 1, 1, 3], dtype=np.float32)

        self.launch_events = {
            30: {
                "product_idx": 0,
                "peak_multiplier": 3.0,
                "ramp_up": 7,
                "ramp_down": 21,
                "base_boost": 2.0
            },
            150: {
                "product_idx": 2,
                "peak_multiplier": 2.5,
                "ramp_up": 10,
                "ramp_down": 30,
                "base_boost": 1.5
            },
            200: {
                "product_idx": 1,
                "peak_multiplier": 2.0,
                "ramp_up": 5,
                "ramp_down": 15,
                "base_boost": 1.0
            },
            250: {
                "product_idx": 3,
                "peak_multiplier": 2.2,
                "ramp_up": 5,
                "ramp_down": 14,
                "base_boost": 1.2
            },
            300: {
                "product_idx": 0,
                "peak_multiplier": 2.8,
                "ramp_up": 7,
                "ramp_down": 21,
                "base_boost": 2.0
            },
            340: {
                "product_idx": 4,
                "peak_multiplier": 3.5,
                "ramp_up": 3,
                "ramp_down": 10,
                "base_boost": 3.0
            }
        }

    def _get_launch_multiplier(self, day):
        multiplier = np.ones(5, dtype=np.float32)
        for launch_day, config in self.launch_events.items():
            dist = day - launch_day
            if config["ramp_up"] <= dist <= config["ramp_down"]:
                if dist <= 0:
                    phase = (dist + config["ramp_up"]) / config["ramp_up"]
                    phase = max(0, phase)
                    boost = 1.0 + (config["peak_multiplier"] - 1.0) * phase
                else:
                    phase = dist / config["ramp_down"]
                    boost = 1.0 + (config["peak_multiplier"] - 1.0) * (
                        1.0 - phase
                    )
                multiplier[config["product_idx"]] = max(
                    multiplier[config["product_idx"]],
                    boost
                )
        return multiplier

    def generate(self, day, day_of_week=None):
        if day_of_week is None:
            day_of_week = day % 7

        dow_mult = [0.85, 0.90, 0.95, 1.0, 1.10, 1.20, 1.15][day_of_week]

        seasonal = 1.0 + 0.2 * np.sin(2 * np.pi * (day - 80) / 365.0)

        launch_mult = self._get_launch_multiplier(day)

        mean = self.base_mean * dow_mult * seasonal * launch_mult
        amplified_std = self.base_std * launch_mult

        demand = np.random.normal(mean, amplified_std)
        demand = np.maximum(demand, 0)
        return demand.astype(np.int32)


class HolidayDemandGenerator:

    def __init__(self, mean=None, holidays=None, seed=None):
        """mean: np.array length 5 — daily demand per product.
            holidays: dict of {day_of_year: {"name": …, "width": …, "peak_per_product": [5 floats]}}
            Falls back to BUSINESS_CONFIG defaults from config.py.
        """
        if seed is not None:
            np.random.seed(seed)

        from config import BUSINESS_CONFIG as _bc
        cfg = _bc

        if mean is not None:
            self.mean = np.array(mean, dtype=np.float32)
        else:
            self.mean = np.array(cfg["normal_daily_demand"], dtype=np.float32)

        self.std = np.maximum(self.mean * 0.15, 1)

        if holidays is not None:
            self.holidays = holidays
        else:
            # Convert peak_per_product to np.array
            h = {}
            for d, v in cfg["holidays"].items():
                h[d] = dict(v)
                h[d]["peak_per_product"] = np.array(v["peak_per_product"], dtype=np.float32)
            self.holidays = h

    def _holiday_multiplier(self, day):
        mult = np.ones(5, dtype=np.float32)
        for hday, config in self.holidays.items():
            dist = abs(day - hday)
            if dist <= config["width"]:
                intensity = np.cos(np.pi * dist / config["width"]) + 1
                boost = 1.0 + (np.array(config["peak_per_product"], dtype=np.float32) - 1.0) * intensity / 2.0
                mult *= boost
        return mult

    def generate(self, day, day_of_week=None):
        if day_of_week is None:
            day_of_week = day % 7

        dow = [0.85, 0.90, 0.95, 1.0, 1.10, 1.20, 1.15][day_of_week]
        seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * day / 365.0)
        holiday = self._holiday_multiplier(day)

        mean = self.mean * dow * seasonal * holiday
        demand = np.random.normal(mean, self.std)
        demand = np.maximum(demand, 0)
        return demand.astype(np.int32)
