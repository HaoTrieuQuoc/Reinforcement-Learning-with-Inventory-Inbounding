# utils/cost_functions.py

import numpy as np


def procurement_cost(order_qty, purchase_cost, procurement_weight):

    return np.sum(
        procurement_weight
        * purchase_cost
        * order_qty
    )


def storage_cost(inventory, storage_cost_rate):

    return np.sum(
        inventory * storage_cost_rate
    )


def transportation_cost(order_qty, transport_cost):

    return np.sum(
        order_qty * transport_cost
    )


def shortage_cost(inventory, min_inventory, penalty_rate):

    shortage = np.maximum(
        min_inventory - inventory,
        0
    )

    return np.sum(
        shortage * penalty_rate
    )


def total_cost(
        inventory,
        order_qty,
        purchase_cost,
        procurement_weight,
        storage_cost_rate,
        transport_cost_rate,
        min_inventory,
        penalty_rate):

    procurement = procurement_cost(
        order_qty,
        purchase_cost,
        procurement_weight
    )

    storage = storage_cost(
        inventory,
        storage_cost_rate
    )

    transport = transportation_cost(
        order_qty,
        transport_cost_rate
    )

    shortage = shortage_cost(
        inventory,
        min_inventory,
        penalty_rate
    )

    total = (
        procurement
        + storage
        + transport
        + shortage
    )

    return {
        "procurement": procurement,
        "storage": storage,
        "transport": transport,
        "shortage": shortage,
        "total": total
    }
