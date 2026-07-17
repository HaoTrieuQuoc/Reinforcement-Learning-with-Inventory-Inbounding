// Single source of truth for "what week is currently displayed." The scene,
// side panels, and scrub bar all read the current index from here rather
// than tracking it independently, preventing the panels and 3D view from
// displaying different weeks. Speed/play/pause only ever mutate local state; none of them
// send a request to the backend (FR-05).
// 52 weeks at 60ms/step finished in ~3s — too fast to watch a weekly
// restock cycle play out. ~370ms/step gives ~19s for a full run at 1x,
// comparable to how the old 365-day-at-60ms (~22s) rollout felt.
const BASE_STEP_MS = 370

export class Playback {
  constructor(buffer) {
    this.buffer = buffer
    this.currentIndex = -1
    this.playing = true
    this.speedMultiplier = 1
    this.accumulatedMs = 0
  }

  tick(deltaMs) {
    if (!this.playing) return
    this.accumulatedMs += deltaMs * this.speedMultiplier
    while (this.accumulatedMs >= BASE_STEP_MS && this.currentIndex < this.buffer.length - 1) {
      this.currentIndex += 1
      this.accumulatedMs -= BASE_STEP_MS
    }
  }

  // Used when switching algorithms: the buffer is cleared and refilled
  // from a new WebSocket connection, so playback must forget the old
  // rollout's position instead of clamping into the (now-empty) buffer.
  reset() {
    this.currentIndex = -1
    this.accumulatedMs = 0
  }

  seek(index) {
    const maxIndex = Math.max(this.buffer.length - 1, 0)
    this.currentIndex = Math.min(Math.max(index, 0), maxIndex)
    this.accumulatedMs = 0
  }

  play() {
    this.playing = true
  }

  pause() {
    this.playing = false
  }

  setSpeed(multiplier) {
    this.speedMultiplier = multiplier
  }

  getCurrentRecord() {
    if (this.currentIndex < 0) return null
    return this.buffer.get(this.currentIndex)
  }
}
