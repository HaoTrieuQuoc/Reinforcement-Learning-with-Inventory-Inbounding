function slug(value) {
  return value.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replaceAll(' ', '_')
}

export function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;')
}

export function safeExternalUrl(value) {
  try {
    const url = new URL(value)
    return url.protocol === 'https:' ? url.toString() : '#'
  } catch {
    return '#'
  }
}

function productColumns(products, group, prefix, labelPrefix, format = 'number') {
  return products.map((product, index) => ({
    key: `${prefix}_${slug(product)}`,
    label: `${labelPrefix} ${product}`,
    group,
    productIndex: index,
    format,
  }))
}

export function buildDetailColumns(products) {
  return [
    { key: 'week', label: 'Tuần', group: 'Kỳ', format: 'number' },
    ...productColumns(products, 'Nhập đầu tuần', 'nhap_dau_tuan', 'Nhập đầu tuần'),
    ...productColumns(products, 'Nhập giữa tuần', 'nhap_giua_tuan', 'Nhập giữa tuần'),
    ...productColumns(products, 'Tổng nhập theo sản phẩm', 'tong_nhap', 'Tổng nhập'),
    ...productColumns(products, 'Tồn cuối tuần', 'ton_cuoi_tuan', 'Tồn cuối tuần'),
    ...productColumns(products, 'Nhu cầu theo sản phẩm', 'nhu_cau', 'Nhu cầu'),
    ...productColumns(products, 'Bán theo sản phẩm', 'ban', 'Bán'),
    ...productColumns(products, 'Thiếu theo sản phẩm', 'thieu', 'Thiếu'),
    ...productColumns(products, 'Phí thiếu theo sản phẩm', 'phi_thieu', 'Phí thiếu', 'vnd'),
    ...productColumns(products, 'Fill rate theo sản phẩm', 'fill_rate', 'Fill rate', 'percent'),
    ...productColumns(products, 'Ngày tồn cuối tuần', 'ngay_ton', 'Ngày tồn', 'decimal'),
    { key: 'fill_rate_tuan', label: 'Fill rate / tuần', group: 'Mức phục vụ tuần', format: 'percent' },
    { key: 'nguong_thieu_tuan', label: 'Ngưỡng thiếu / tuần', group: 'Mức phục vụ tuần', format: 'number' },
    { key: 'phat_reward_shaping', label: 'Phạt reward: thiếu + tồn', group: 'Reward shaping, không phải chi phí kế toán', format: 'vnd' },
    { key: 'nhap_hang_tuan', label: 'Nhập hàng / tuần', group: 'Tài chính tuần', format: 'vnd' },
    { key: 'luu_kho_tuan', label: 'Lưu kho / tuần', group: 'Tài chính tuần', format: 'vnd' },
    { key: 'thieu_hang_tuan', label: 'Thiếu hàng / tuần', group: 'Tài chính tuần', format: 'vnd' },
    { key: 'doanh_thu_tuan', label: 'Doanh thu / tuần', group: 'Tài chính tuần', format: 'vnd' },
    { key: 'tong_chi_phi_tuan', label: 'Tổng chi phí / tuần', group: 'Tài chính tuần', format: 'vnd' },
    { key: 'loi_nhuan_tuan', label: 'Lợi nhuận / tuần', group: 'Tài chính tuần', format: 'vnd' },
  ]
}

export function buildDetailRow(record) {
  const profit = record.profit ?? record.revenue - record.total_cost
  const initialOrder = record.order_qty_initial ?? record.order_qty
  const midweekOrder = record.order_qty_midweek ?? record.order_qty.map(() => 0)
  return [
    record.week,
    ...initialOrder.map(Math.round),
    ...midweekOrder.map(Math.round),
    ...record.order_qty.map(Math.round),
    ...record.inventory_after.map(Math.round),
    ...record.demand_units_pp.map(Math.round),
    ...record.sold_units_pp.map(Math.round),
    ...record.stockout_units_pp.map(Math.round),
    ...record.shortage_cost_pp,
    ...record.fill_rate_pp,
    ...record.inventory_days_pp,
    record.fill_rate_total,
    record.weekly_stockout_target_units ?? 30,
    record.reward_shaping_penalty ?? record.service_reward_penalty ?? 0,
    record.procurement,
    record.storage,
    record.shortage,
    record.revenue,
    record.total_cost,
    profit,
  ]
}

function csvCell(value) {
  const text = String(value ?? '')
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

export function buildDetailCsv(products, records) {
  const columns = buildDetailColumns(products)
  const lines = [columns.map((column) => csvCell(column.key)).join(',')]
  records.forEach((record) => lines.push(buildDetailRow(record).map(csvCell).join(',')))
  return `\uFEFF${lines.join('\n')}`
}

export function periodLabel(kind) {
  const labels = {
    weekly: '/ tuần',
    cumulative: 'lũy kế đến tuần hiện tại',
    comparison: 'tổng 52 tuần',
  }
  return labels[kind]
}

export function buildAssumptionRows(economics) {
  return {
    rates: { ...economics.effective_rates },
    units: { ...economics.units },
    sources: economics.sources.map((source) => ({ ...source })),
    products: economics.products.map((name, index) => ({
      name,
      nominalPurchaseCost: economics.purchase_cost_vnd_per_unit[index],
      procurementWeight: economics.procurement_weight[index],
      effectiveProcurementCost: economics.effective_procurement_cost_vnd_per_unit[index],
      retailPrice: economics.retail_price_vnd_per_unit[index],
      grossProfitPerUnit: economics.gross_profit_vnd_per_unit[index],
      grossMarkupOnCost: economics.gross_markup_on_cost[index],
      grossMarginOnRevenue: economics.gross_margin_on_revenue[index],
      storageCostDay: economics.storage_cost_vnd_per_unit_day[index],
      shortageCost: economics.shortage_cost_vnd_per_unmet_unit[index],
    })),
  }
}
