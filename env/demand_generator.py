# env/demand_generator.py

import numpy as np


class DemandGenerator:

    def __init__(self):

        self.mean = np.array([
            5,
            3,
            1,
            2,
            6
        ])

        self.std = np.array([
            2,
            1,
            1,
            1,
            3
        ])

    def generate(self):

        demand = np.random.normal(
            self.mean,
            self.std
        )

        demand = np.maximum(
            demand,
            0
        )

        return demand.astype(np.int32)