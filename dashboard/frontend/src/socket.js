// Thin WebSocket wrapper: dispatches the one-time metadata frame and each
// subsequent day-record to separate callbacks. Connection-loss handling is
// intentionally minimal (plan.md Phase 3, Step 6) — a manual page refresh
// reconnecting to the backend's cached rollout is the scoped recovery path,
// not automatic reconnect-with-backoff.
export function connectSimulation({ url, onMetadata, onRecord, onClose, onError }) {
  const ws = new WebSocket(url)

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data)
    if (data.type === 'metadata') {
      onMetadata(data)
    } else {
      onRecord(data)
    }
  }

  ws.onclose = () => onClose?.()
  ws.onerror = (event) => onError?.(event)

  return ws
}
