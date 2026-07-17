// Client-side display colors, one per product, matched by array index to
// the backend's PRODUCT_LABELS order (dashboard/backend/rollout.py):
// iPhone, iPad, MacBook, Apple Watch, AirPods. The backend has no notion of
// display color, so this stays a frontend-only concern.
export const PRODUCT_COLORS = [0x4f8df7, 0x2db89c, 0xe6a23c, 0x8b72d9, 0xe5637a]

export const OVERSTOCK_COLOR = 0xff5252

export function toHexColor(color) {
  return color.toString(16).padStart(6, '0')
}
