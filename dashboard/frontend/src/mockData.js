// Placeholder per-product data standing in for real day records (wired to
// the live WebSocket stream in Phase 3). Fill values are in [0, 1], where 1
// means the rack is at its full target buffer capacity.
export const PRODUCTS = [
  { label: 'iPhone', color: 0x4fc3f7, fill: 0.8 },
  { label: 'iPad', color: 0x81c784, fill: 0.55 },
  { label: 'MacBook', color: 0xffb74d, fill: 0.3 },
  { label: 'Apple Watch', color: 0xba68c8, fill: 0.95 },
  { label: 'AirPods', color: 0xe57373, fill: 0.15 },
]
