// Ordered, append-only buffer of per-week records received over the
// WebSocket. The 3D scene reads from this buffer at its own pace (see
// main.js's animate loop) — it never renders directly off an incoming
// message, which is what keeps rendering pace decoupled from the backend's
// send pace (FR-05).
export class RecordBuffer {
  constructor() {
    this.records = []
  }

  push(record) {
    const lastWeek = this.records.length > 0 ? this.records[this.records.length - 1].week : 0
    // Cheap, framework-free desync check: the backend streams weeks
    // strictly in order with no gaps,
    // so any violation here means a dropped/out-of-order frame upstream.
    console.assert(
      record.week === lastWeek + 1,
      `RecordBuffer: expected week ${lastWeek + 1}, got ${record.week} (gap or out-of-order frame)`,
    )
    this.records.push(record)
  }

  clear() {
    this.records = []
  }

  get(index) {
    return this.records[index]
  }

  get length() {
    return this.records.length
  }
}
