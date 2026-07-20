import assert from 'node:assert/strict'
import test from 'node:test'

import {
  buildAssumptionRows,
  buildDetailColumns,
  buildDetailCsv,
  buildDetailRow,
  escapeHtml,
  periodLabel,
  safeExternalUrl,
} from './detailData.js'

const products = ['iPhone', 'iPad', 'MacBook', 'Apple Watch', 'AirPods']
const record = {
  week: 1,
  order_qty_initial: [1, 2, 3, 4, 5],
  order_qty_midweek: [5, 4, 3, 2, 1],
  order_qty: [6, 6, 6, 6, 6],
  inventory_after: [6, 7, 8, 9, 10],
  stockout_units_pp: [0, 1, 0, 2, 3],
  shortage_cost_pp: [0, 10, 0, 20, 30],
  demand_units_pp: [6, 8, 8, 11, 13],
  sold_units_pp: [6, 7, 8, 9, 10],
  fill_rate_pp: [1, 0.875, 1, 9 / 11, 10 / 13],
  fill_rate_total: 40 / 46,
  weekly_stockout_target_units: 30,
  reward_shaping_penalty: 70,
  inventory_days_pp: [1, 1.5, 2, 2.25, 1],
  procurement: 100,
  storage: 20,
  shortage: 60,
  revenue: 300,
  total_cost: 180,
  profit: 120,
}

test('detail columns and row align all per-product and weekly values', () => {
  const columns = buildDetailColumns(products)
  const row = buildDetailRow(record)
  assert.equal(columns.length, row.length)
  assert.equal(columns.filter((item) => item.group === 'Nhập đầu tuần').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Nhập giữa tuần').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Tổng nhập theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Tồn cuối tuần').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Thiếu theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Phí thiếu theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Nhu cầu theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Bán theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Fill rate theo sản phẩm').length, 5)
  assert.equal(columns.filter((item) => item.group === 'Ngày tồn cuối tuần').length, 5)
  assert.equal(row.at(-1), record.revenue - record.total_cost)
  assert.equal(columns.at(-1).label, 'Lợi nhuận / tuần')
})

test('CSV has BOM, escaped headers, aligned rows, and weekly profit', () => {
  const csv = buildDetailCsv(products, [record, { ...record, week: 2 }])
  const lines = csv.replace(/^\uFEFF/, '').split('\n')
  assert.equal(lines.length, 3)
  assert.equal(lines[0].split(',').length, lines[1].split(',').length)
  assert.match(lines[0], /ton_cuoi_tuan_iphone/)
  assert.match(lines[0], /nhap_dau_tuan_iphone/)
  assert.match(lines[0], /nhap_giua_tuan_airpods/)
  assert.match(lines[0], /phat_reward_shaping/)
  assert.match(lines[0], /thieu_airpods/)
  assert.match(lines[0], /fill_rate_macbook/)
  assert.match(lines[0], /ngay_ton_apple_watch/)
  assert.match(lines[0], /fill_rate_tuan/)
  assert.match(lines[0], /loi_nhuan_tuan/)
  assert.equal(lines[1].split(',').at(-1), '120')
})

test('period labels distinguish weekly, cumulative, and comparison totals', () => {
  assert.equal(periodLabel('weekly'), '/ tuần')
  assert.equal(periodLabel('cumulative'), 'lũy kế đến tuần hiện tại')
  assert.equal(periodLabel('comparison'), 'tổng 52 tuần')
})

test('assumption rows preserve source, status, units, and effective rates', () => {
  const rows = buildAssumptionRows({
    effective_rates: {
      shortage_penalty_rate: 0.1,
      annual_carrying_rate: 0.2,
      margin_bonus_weight: 0.0148,
    },
    units: { record_costs: 'VND/week' },
    products: ['iPhone'],
    purchase_cost_vnd_per_unit: [25],
    procurement_weight: [1],
    effective_procurement_cost_vnd_per_unit: [25],
    retail_price_vnd_per_unit: [35],
    gross_profit_vnd_per_unit: [10],
    gross_markup_on_cost: [0.4],
    gross_margin_on_revenue: [10 / 35],
    storage_cost_vnd_per_unit_day: [1],
    shortage_cost_vnd_per_unmet_unit: [2.5],
    sources: [{
      metric: 'purchase_cost',
      status: 'private_not_available',
      url: 'https://example.com',
      observation_period: '2026',
    }],
  })
  assert.equal(rows.rates.shortage_penalty_rate, 0.1)
  assert.equal(rows.units.record_costs, 'VND/week')
  assert.equal(rows.sources[0].status, 'private_not_available')
  assert.equal(rows.sources[0].url, 'https://example.com')
  assert.deepEqual(rows.products[0], {
    name: 'iPhone',
    nominalPurchaseCost: 25,
    procurementWeight: 1,
    effectiveProcurementCost: 25,
    retailPrice: 35,
    grossProfitPerUnit: 10,
    grossMarkupOnCost: 0.4,
    grossMarginOnRevenue: 10 / 35,
    storageCostDay: 1,
    shortageCost: 2.5,
  })
})

test('HTML and URL helpers reject injected markup and unsafe schemes', () => {
  assert.equal(escapeHtml('<img src=x onerror=1>'), '&lt;img src=x onerror=1&gt;')
  assert.equal(safeExternalUrl('javascript:alert(1)'), '#')
  assert.equal(safeExternalUrl('https://example.com/source'), 'https://example.com/source')
})
