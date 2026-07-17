// Splits the store's retail floor into one tile per product, sized by that
// product's SHARE of the floor it currently occupies (footprintM2[i] out of
// storeAreaM2) — not an equal split. Tiles resize week to week as inventory
// shifts, which is the point: the floor should visibly show which products
// are eating the most retail space right now. Any remaining unused floor
// area renders as a trailing neutral "free space" tile so fill level (and
// how close the store is to its configured m² cap) is legible at a glance.
export const ROOM_WIDTH = 12
export const ROOM_DEPTH = 4
const TILE_GAP = 0.08

export function computeFloorTiles(footprintM2, storeAreaM2) {
  const usedM2 = footprintM2.reduce((sum, m2) => sum + m2, 0)
  const freeM2 = Math.max(storeAreaM2 - usedM2, 0)
  const totalM2 = usedM2 + freeM2 || 1

  const gapTotal = TILE_GAP * footprintM2.length
  const usableWidth = ROOM_WIDTH - gapTotal
  const m2ToWidth = usableWidth / totalM2

  let cursor = -ROOM_WIDTH / 2
  const tiles = footprintM2.map((m2, productIndex) => {
    const width = Math.max(m2 * m2ToWidth, 0.05)
    const x = cursor + width / 2
    cursor += width + TILE_GAP
    return { x, width, depth: ROOM_DEPTH * 0.8, productIndex }
  })

  const freeWidth = freeM2 * m2ToWidth
  const freeTile =
    freeWidth > 0
      ? { x: cursor + freeWidth / 2, width: freeWidth, depth: ROOM_DEPTH * 0.8 }
      : null

  return { tiles, freeTile }
}
