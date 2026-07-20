const DEFAULT_TARGETS = {
  target_fill_rate: 0.97,
  warning_fill_rate: 0.93,
  target_max_end_inventory_days: 2.0,
  weekly_stockout_target_units: 30,
}

export function getServiceStatus(record, targets = DEFAULT_TARGETS) {
  const effective = { ...DEFAULT_TARGETS, ...(targets ?? {}) }
  const fillRate = Number(record.fill_rate_total ?? 0)
  const inventoryDays = (record.inventory_days_pp ?? []).map(Number).filter(Number.isFinite)
  const maxInventoryDays = inventoryDays.length > 0 ? Math.max(...inventoryDays) : 0
  const fillLabel = `${(fillRate * 100).toFixed(1)}%`
  const stockoutUnits = Number(record.stockout_units ?? 0)

  if (fillRate < effective.warning_fill_rate) {
    return { tone: 'danger', message: `Fill rate ${fillLabel}, thấp hơn ngưỡng cảnh báo` }
  }
  if (fillRate < effective.target_fill_rate) {
    return { tone: 'warning', message: `Fill rate ${fillLabel}, chưa đạt mục tiêu ${(effective.target_fill_rate * 100).toFixed(0)}%` }
  }
  if (stockoutUnits > effective.weekly_stockout_target_units) {
    return {
      tone: 'warning',
      message: `Fill rate ${fillLabel}, nhưng thiếu ${stockoutUnits} sản phẩm vượt ngưỡng ${effective.weekly_stockout_target_units}/tuần`,
    }
  }
  if (maxInventoryDays > effective.target_max_end_inventory_days) {
    return {
      tone: 'warning',
      message: `Fill rate ${fillLabel}, nhưng tồn cuối tuần cao nhất ${maxInventoryDays.toFixed(1)} ngày`,
    }
  }
  return {
    tone: 'ok',
    message: `Fill rate ${fillLabel}; tồn cuối tuần nằm trong mục tiêu`,
  }
}
