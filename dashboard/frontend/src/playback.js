// Single source of truth for "what day is currently displayed." The scene,
// side panels, and scrub bar all read the current index from here rather
// than tracking it independently — that's what plan.md Phase 4's Risk
// mitigation ("route both from one single shared current-day value") means
// in code. Speed/play/pause only ever mutate local state; none of them
// send a request to the backend (FR-05).
const BASE_STEP_MS = 60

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
