// Mini overview chart: daily cost as a line (scaled to the max cost seen so
// far) plus red ticks on days with a stockout, so a viewer can see the cost
// *trend* and where stockouts cluster — not just the single current-day
// number the side panel already shows. The x-axis always spans the full
// rollout length (totalDays) so the current-day marker's position is
// meaningful even before the buffer has filled up.
export function drawChart(ctx, width, height, records, currentIndex, totalDays) {
  ctx.clearRect(0, 0, width, height)
  if (records.length === 0 || !totalDays) return

  const maxCost = records.reduce((max, record) => Math.max(max, record.daily_cost), 1)
  const xFor = (day) => (day / totalDays) * width
  const yFor = (cost) => height - (cost / maxCost) * (height - 4) - 2

  ctx.strokeStyle = '#4fc3f7'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  records.forEach((record, index) => {
    const x = xFor(record.day)
    const y = yFor(record.daily_cost)
    if (index === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  })
  ctx.stroke()

  ctx.fillStyle = '#ff6b6b'
  records.forEach((record) => {
    if (!record.stockout) return
    const x = xFor(record.day)
    ctx.fillRect(x - 0.5, 0, 1, height)
  })

  if (currentIndex >= 0 && currentIndex < records.length) {
    const x = xFor(records[currentIndex].day)
    ctx.strokeStyle = '#ffb74d'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, height)
    ctx.stroke()
  }
}
