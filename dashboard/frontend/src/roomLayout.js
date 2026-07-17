// Splits the warehouse "room" floor into one equal-width tile per rack
// group (2-3 racks, each holding multiple products' pallet lanes) instead
// of one tile per product. Rack footprint no longer encodes capacity — the
// carton-based model (config.RACK_CAPACITY_CARTONS) makes every rack the
// same physical size, matching a real automated pallet room where fill
// differences show up as pallet count per lane, not shelf width.
export const ROOM_WIDTH = 12
export const ROOM_DEPTH = 4
const RACK_GAP = 0.3

export function computeRackLayout(rackGroups) {
  const count = rackGroups.length
  const rackWidth = (ROOM_WIDTH - RACK_GAP * (count - 1)) / count
  let cursor = -ROOM_WIDTH / 2

  return rackGroups.map((group) => {
    const x = cursor + rackWidth / 2
    cursor += rackWidth + RACK_GAP
    return {
      x,
      width: rackWidth,
      depth: ROOM_DEPTH * 0.8,
      label: group.label,
      productIndices: group.product_indices,
    }
  })
}
