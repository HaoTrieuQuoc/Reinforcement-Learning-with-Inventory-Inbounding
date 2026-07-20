export function getLiveProductSnapshot(record, productIndex) {
  const initialOrder = record.order_qty_initial ?? record.order_qty
  const midweekOrder = record.order_qty_midweek ?? record.order_qty.map(() => 0)
  return {
    units: record.inventory_after_order[productIndex],
    footprintM2: record.inventory_footprint_after_order[productIndex],
    orderQty: record.order_qty[productIndex],
    initialOrderQty: initialOrder[productIndex],
    midweekOrderQty: midweekOrder[productIndex],
    midweekUnits: (record.inventory_after_midweek_order ?? record.inventory_after_order)[productIndex],
    midweekFootprintM2: (
      record.inventory_footprint_after_midweek_order
      ?? record.inventory_footprint_after_order
    )[productIndex],
  }
}
