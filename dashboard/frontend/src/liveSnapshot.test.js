import assert from 'node:assert/strict'
import test from 'node:test'

import { getLiveProductSnapshot } from './liveSnapshot.js'

const record = {
  inventory_after_order: [50, 40],
  inventory_after_midweek_order: [30, 25],
  inventory_after: [10, 5],
  inventory_footprint_after_order: [5, 8],
  inventory_footprint_after_midweek_order: [3, 5],
  inventory_footprint: [1, 1],
  order_qty_initial: [4, 2],
  order_qty_midweek: [3, 4],
  order_qty: [7, 6],
}

test('shared live selector always pairs after-order units and footprint', () => {
  assert.deepEqual(getLiveProductSnapshot(record, 0), {
    units: 50,
    footprintM2: 5,
    orderQty: 7,
    initialOrderQty: 4,
    midweekOrderQty: 3,
    midweekUnits: 30,
    midweekFootprintM2: 3,
  })
  assert.deepEqual(getLiveProductSnapshot(record, 1), {
    units: 40,
    footprintM2: 8,
    orderQty: 6,
    initialOrderQty: 2,
    midweekOrderQty: 4,
    midweekUnits: 25,
    midweekFootprintM2: 5,
  })
})
