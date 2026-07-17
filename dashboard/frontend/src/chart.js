// Mini overview chart: weekly cost as a line (scaled to the max cost seen so
// far) plus red ticks on weeks with a stockout, so a viewer can see the cost
// *trend* and where stockouts cluster — not just the single current-week
// number the side panel already shows. The x-axis always spans the full
// rollout length (totalWeeks) so the current-week marker's position is
// meaningful even before the buffer has filled up.
export function drawChart(ctx, width, height, records, currentIndex, totalWeeks) {
  ctx.clearRect(0, 0, width, height)
  if (records.length === 0 || !totalWeeks) return

  const maxCost = records.reduce((max, record) => Math.max(max, record.total_cost), 1)
  const xFor = (week) => (week / totalWeeks) * width
  const yFor = (cost) => height - (cost / maxCost) * (height - 4) - 2

  ctx.strokeStyle = '#4fc3f7'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  records.forEach((record, index) => {
    const x = xFor(record.week)
    const y = yFor(record.total_cost)
    if (index === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  })
  ctx.stroke()

  ctx.fillStyle = '#ff6b6b'
  records.forEach((record) => {
    if (!record.stockout_units) return
    const x = xFor(record.week)
    ctx.fillRect(x - 0.5, 0, 1, height)
  })

  if (currentIndex >= 0 && currentIndex < records.length) {
    const x = xFor(records[currentIndex].week)
    ctx.strokeStyle = '#ffb74d'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, height)
    ctx.stroke()
  }
}
