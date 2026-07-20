import assert from 'node:assert/strict'
import test from 'node:test'

import { getServiceStatus } from './serviceStatus.js'

const targets = {
  target_fill_rate: 0.97,
  warning_fill_rate: 0.93,
  target_max_end_inventory_days: 2,
  weekly_stockout_target_units: 30,
}

test('one missed unit does not force a danger status when fill rate stays on target', () => {
  const status = getServiceStatus({
    fill_rate_total: 0.99,
    stockout_units: 1,
    inventory_days_pp: [1, 1.5, 0.5, 1, 1.2],
  }, targets)
  assert.equal(status.tone, 'ok')
  assert.match(status.message, /99\.0%/)
})

test('excess ending inventory becomes warning even when service is high', () => {
  const status = getServiceStatus({
    fill_rate_total: 0.99,
    stockout_units: 0,
    inventory_days_pp: [1, 1.5, 3.2, 1, 1.2],
  }, targets)
  assert.equal(status.tone, 'warning')
  assert.match(status.message, /tồn cuối tuần/)
})

test('service below warning threshold is danger', () => {
  const status = getServiceStatus({
    fill_rate_total: 0.89,
    stockout_units: 30,
    inventory_days_pp: [0, 0, 0, 0, 0],
  }, targets)
  assert.equal(status.tone, 'danger')
})

test('stockout above weekly target is warning even when fill rate is high', () => {
  const status = getServiceStatus({
    fill_rate_total: 0.98,
    stockout_units: 35,
    inventory_days_pp: [1, 1, 1, 1, 1],
  }, targets)
  assert.equal(status.tone, 'warning')
  assert.match(status.message, /vượt ngưỡng 30\/tuần/)
})
