const ALGORITHM_COLORS = ['#ef6a7b', '#4f8df7', '#9b7aea', '#2db89c']
const COST_COLORS = ['#4f8df7', '#2db89c', '#f59e0b']
const MONTH_LABELS = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12']
const MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

function formatVnd(value) {
  return new Intl.NumberFormat('vi-VN', {
    style: 'currency',
    currency: 'VND',
    notation: 'compact',
    maximumFractionDigits: 1,
  }).format(value)
}

function formatBillions(value) {
  return `${(value / 1e9).toLocaleString('vi-VN', { maximumFractionDigits: 1 })} tỷ`
}

function monthlyCosts(records) {
  const boundaries = [0]
  MONTH_DAYS.forEach((days) => boundaries.push(boundaries.at(-1) + days))
  const values = new Array(12).fill(0)
  records.forEach((record, index) => {
    const day = index * 7
    const month = Math.min(boundaries.findIndex((end, i) => i > 0 && day < end) - 1, 11)
    values[Math.max(month, 0)] += record.total_cost
  })
  return values
}

export class AnalysisDashboard {
  constructor({ canvas, summary, table, scenario, title, caption }) {
    this.canvas = canvas
    this.summary = summary
    this.table = table
    this.scenario = scenario
    this.title = title
    this.caption = caption
    this.data = null
    this.activeView = 'cost'
  }

  setData(data) {
    this.data = data
    this.render(this.activeView)
  }

  render(view) {
    this.activeView = view
    if (!this.data) return
    this.canvas.hidden = false
    this.table.hidden = true
    this.scenario.hidden = true

    const renderers = {
      cost: () => this.renderAnnualCost(),
      financial: () => this.renderFinancial(),
      storage: () => this.renderStorage(),
      structure: () => this.renderCostStructure(),
      monthly: () => this.renderMonthly(),
      details: () => this.renderDetails(),
      scenario: () => this.renderScenario(),
    }
    renderers[view]?.()
  }

  algorithms() {
    return this.data.algorithms.map((algorithm, index) => ({
      ...algorithm,
      color: ALGORITHM_COLORS[index],
      ...this.data.results[algorithm.key],
    }))
  }

  setHeading(title, caption) {
    this.title.textContent = title
    this.caption.textContent = caption
  }

  renderSummaryCards(items) {
    this.summary.innerHTML = items
      .map(({ label, value, note = '', tone = '' }) => `
        <div class="analysis-kpi ${tone}">
          <span>${label}</span>
          <strong>${value}</strong>
          <small>${note}</small>
        </div>`)
      .join('')
  }

  prepareCanvas() {
    const width = Math.max(this.canvas.clientWidth, 760)
    const height = Math.max(this.canvas.clientHeight, 330)
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    this.canvas.width = width * ratio
    this.canvas.height = height * ratio
    const ctx = this.canvas.getContext('2d')
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.clearRect(0, 0, width, height)
    return { ctx, width, height }
  }

  drawGroupedBars(categories, series, valueFormatter = formatBillions) {
    const { ctx, width, height } = this.prepareCanvas()
    const margin = { top: 40, right: 24, bottom: 58, left: 58 }
    const chartWidth = width - margin.left - margin.right
    const chartHeight = height - margin.top - margin.bottom
    const values = series.flatMap((item) => item.values)
    const minValue = Math.min(0, ...values)
    const maxValue = Math.max(1, ...values)
    const span = maxValue - minValue
    const yFor = (value) => margin.top + ((maxValue - value) / span) * chartHeight
    const zeroY = yFor(0)

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
    ctx.fillStyle = '#8798ae'
    ctx.font = '11px system-ui'
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = minValue + (span * tick) / 4
      const y = yFor(value)
      ctx.beginPath()
      ctx.moveTo(margin.left, y)
      ctx.lineTo(width - margin.right, y)
      ctx.stroke()
      ctx.fillText(valueFormatter(value), 4, y + 4)
    }

    const groupWidth = chartWidth / categories.length
    const availableWidth = groupWidth * 0.72
    const barWidth = Math.min(42, availableWidth / series.length)
    categories.forEach((category, categoryIndex) => {
      const startX = margin.left + categoryIndex * groupWidth + (groupWidth - barWidth * series.length) / 2
      series.forEach((item, seriesIndex) => {
        const value = item.values[categoryIndex]
        const y = yFor(value)
        const barHeight = Math.abs(zeroY - y)
        ctx.fillStyle = item.color
        ctx.beginPath()
        ctx.roundRect(startX + seriesIndex * barWidth + 2, Math.min(y, zeroY), barWidth - 4, Math.max(barHeight, 2), 5)
        ctx.fill()
      })
      ctx.fillStyle = '#c7d2e1'
      ctx.textAlign = 'center'
      ctx.fillText(category, margin.left + categoryIndex * groupWidth + groupWidth / 2, height - 25)
    })
    ctx.textAlign = 'left'
    this.drawLegend(ctx, series, margin.left, 16)
  }

  drawLegend(ctx, series, x, y) {
    let cursor = x
    ctx.font = '11px system-ui'
    series.forEach((item) => {
      ctx.fillStyle = item.color
      ctx.fillRect(cursor, y, 10, 10)
      ctx.fillStyle = '#aebdd0'
      ctx.fillText(item.label, cursor + 16, y + 9)
      cursor += ctx.measureText(item.label).width + 42
    })
  }

  renderAnnualCost() {
    const algorithms = this.algorithms()
    const best = algorithms.reduce((current, item) => item.totals.total_cost < current.totals.total_cost ? item : current)
    const baseline = algorithms[0].totals.total_cost
    this.setHeading('Tổng chi phí cả năm', 'So sánh trực tiếp bốn chính sách trên cùng một kịch bản nhu cầu.')
    this.renderSummaryCards([
      { label: 'Thuật toán chi phí thấp nhất', value: best.label, note: formatVnd(best.totals.total_cost), tone: 'success' },
      { label: 'Tiết kiệm so với ngẫu nhiên', value: `${((baseline - best.totals.total_cost) / baseline * 100).toFixed(1)}%`, note: formatVnd(baseline - best.totals.total_cost) },
      { label: 'Số tuần đánh giá', value: '52 tuần', note: 'Cùng seed và môi trường' },
    ])
    this.drawGroupedBars(
      algorithms.map((item) => item.label),
      [{ label: 'Tổng chi phí', color: '#5b8def', values: algorithms.map((item) => item.totals.total_cost) }],
    )
  }

  renderFinancial() {
    const algorithms = this.algorithms()
    const bestProfit = algorithms.reduce((current, item) => item.totals.profit > current.totals.profit ? item : current)
    this.setHeading('Doanh thu và lợi nhuận', 'Đối chiếu doanh thu bán hàng, tổng chi phí và lợi nhuận ước tính.')
    this.renderSummaryCards([
      { label: 'Lợi nhuận cao nhất', value: bestProfit.label, note: formatVnd(bestProfit.totals.profit), tone: bestProfit.totals.profit >= 0 ? 'success' : 'danger' },
      { label: 'Doanh thu tương ứng', value: formatVnd(bestProfit.totals.revenue), note: 'Tổng 52 tuần' },
    ])
    this.drawGroupedBars(
      algorithms.map((item) => item.label),
      [
        { label: 'Doanh thu', color: '#2db89c', values: algorithms.map((item) => item.totals.revenue) },
        { label: 'Chi phí', color: '#5b8def', values: algorithms.map((item) => item.totals.total_cost) },
        { label: 'Lợi nhuận', color: '#e6a23c', values: algorithms.map((item) => item.totals.profit) },
      ],
    )
  }

  renderStorage() {
    const algorithms = this.algorithms()
    const baseline = algorithms[0].totals.storage
    const best = algorithms.reduce((current, item) => item.totals.storage < current.totals.storage ? item : current)
    this.setHeading('Chi phí lưu kho', 'Thể hiện khả năng tránh tồn dư hàng hóa trong diện tích retail đắt đỏ.')
    this.renderSummaryCards([
      { label: 'Chi phí lưu kho thấp nhất', value: best.label, note: formatVnd(best.totals.storage), tone: 'success' },
      { label: 'Tiết kiệm so với ngẫu nhiên', value: formatVnd(baseline - best.totals.storage), note: `${((baseline - best.totals.storage) / Math.max(baseline, 1) * 100).toFixed(1)}%` },
    ])
    this.drawGroupedBars(
      algorithms.map((item) => item.label),
      [{ label: 'Chi phí lưu kho', color: '#2db89c', values: algorithms.map((item) => item.totals.storage) }],
    )
  }

  renderCostStructure() {
    const algorithms = this.algorithms()
    this.setHeading('Cơ cấu chi phí', 'Phân rã tổng chi phí thành nhập hàng, lưu kho và thiếu hàng.')
    this.renderSummaryCards([
      { label: 'Thành phần', value: '3 nhóm', note: 'Nhập hàng · lưu kho · thiếu hàng' },
      { label: 'Mục tiêu agent', value: 'Cân bằng chi phí', note: 'Dưới giới hạn diện tích 25 m²' },
    ])
    this.drawGroupedBars(
      algorithms.map((item) => item.label),
      [
        { label: 'Nhập hàng', color: COST_COLORS[0], values: algorithms.map((item) => item.totals.procurement) },
        { label: 'Lưu kho', color: COST_COLORS[1], values: algorithms.map((item) => item.totals.storage) },
        { label: 'Thiếu hàng', color: COST_COLORS[2], values: algorithms.map((item) => item.totals.shortage) },
      ],
    )
  }

  renderMonthly() {
    const algorithms = this.algorithms()
    this.setHeading('Chi phí theo tháng', 'Theo dõi biến động chi phí và tác động của các giai đoạn nhu cầu cao điểm.')
    this.renderSummaryCards([
      { label: 'Chu kỳ', value: '12 tháng', note: 'Tổng hợp từ 52 quyết định tuần' },
      { label: 'Đường so sánh', value: '4 thuật toán', note: 'Cùng một kịch bản nhu cầu' },
    ])
    this.drawLines(
      MONTH_LABELS,
      algorithms.map((item) => ({ label: item.label, color: item.color, values: monthlyCosts(item.records) })),
    )
  }

  drawLines(labels, series) {
    const { ctx, width, height } = this.prepareCanvas()
    const margin = { top: 42, right: 26, bottom: 42, left: 60 }
    const chartWidth = width - margin.left - margin.right
    const chartHeight = height - margin.top - margin.bottom
    const maxValue = Math.max(1, ...series.flatMap((item) => item.values))
    const xFor = (index) => margin.left + (index / (labels.length - 1)) * chartWidth
    const yFor = (value) => margin.top + (1 - value / maxValue) * chartHeight

    ctx.font = '11px system-ui'
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = (maxValue * tick) / 4
      const y = yFor(value)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
      ctx.beginPath(); ctx.moveTo(margin.left, y); ctx.lineTo(width - margin.right, y); ctx.stroke()
      ctx.fillStyle = '#8798ae'; ctx.fillText(formatBillions(value), 4, y + 4)
    }
    labels.forEach((label, index) => {
      ctx.fillStyle = '#aebdd0'; ctx.textAlign = 'center'; ctx.fillText(label, xFor(index), height - 16)
    })
    series.forEach((item) => {
      ctx.strokeStyle = item.color; ctx.lineWidth = 2.4; ctx.beginPath()
      item.values.forEach((value, index) => index === 0 ? ctx.moveTo(xFor(index), yFor(value)) : ctx.lineTo(xFor(index), yFor(value)))
      ctx.stroke()
      item.values.forEach((value, index) => { ctx.fillStyle = item.color; ctx.beginPath(); ctx.arc(xFor(index), yFor(value), 2.8, 0, Math.PI * 2); ctx.fill() })
    })
    ctx.textAlign = 'left'
    this.drawLegend(ctx, series, margin.left, 16)
  }

  renderDetails() {
    this.canvas.hidden = true
    this.table.hidden = false
    this.setHeading('Chi tiết 52 tuần', 'Chọn thuật toán để xem quyết định nhập, chi phí, doanh thu và tải dữ liệu CSV.')
    this.renderSummaryCards([])
    this.renderDetailTable(this.data.algorithms[0].key)
  }

  renderDetailTable(activeKey) {
    const result = this.data.results[activeKey]
    const products = this.data.product_labels
    this.table.innerHTML = `
      <div class="analysis-table-toolbar">
        <label>Thuật toán
          <select id="detailAlgorithm">${this.data.algorithms.map((item) => `<option value="${item.key}" ${item.key === activeKey ? 'selected' : ''}>${item.label}</option>`).join('')}</select>
        </label>
        <button id="downloadCsv">Tải dữ liệu CSV</button>
      </div>
      <div class="analysis-table-scroll">
        <table>
          <thead><tr><th>Tuần</th>${products.map((name) => `<th>Nhập ${name}</th>`).join('')}<th>Nhập hàng</th><th>Lưu kho</th><th>Thiếu hàng</th><th>Doanh thu</th><th>Tổng chi phí</th></tr></thead>
          <tbody>${result.records.map((record) => `<tr><td>${record.week}</td>${record.order_qty.map((value) => `<td>${Math.round(value)}</td>`).join('')}<td>${formatVnd(record.procurement)}</td><td>${formatVnd(record.storage)}</td><td>${formatVnd(record.shortage)}</td><td>${formatVnd(record.revenue)}</td><td>${formatVnd(record.total_cost)}</td></tr>`).join('')}</tbody>
        </table>
      </div>`
    this.table.querySelector('#detailAlgorithm').addEventListener('change', (event) => this.renderDetailTable(event.target.value))
    this.table.querySelector('#downloadCsv').addEventListener('click', () => this.downloadCsv(activeKey))
  }

  downloadCsv(key) {
    const result = this.data.results[key]
    const productHeaders = this.data.product_labels.map((name) => `nhap_${name.toLowerCase().replaceAll(' ', '_')}`)
    const headers = ['tuan', ...productHeaders, 'nhap_hang', 'luu_kho', 'thieu_hang', 'doanh_thu', 'tong_chi_phi']
    const rows = result.records.map((record) => [record.week, ...record.order_qty.map(Math.round), record.procurement, record.storage, record.shortage, record.revenue, record.total_cost])
    const csv = [headers, ...rows].map((row) => row.join(',')).join('\n')
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    link.download = `apple_store_${key}.csv`
    link.click()
    URL.revokeObjectURL(link.href)
  }

  renderScenario() {
    this.canvas.hidden = true
    this.scenario.hidden = false
    this.setHeading('Kịch bản nhu cầu', 'Các tham số đã dùng để chạy đồng nhất cả bốn thuật toán.')
    this.renderSummaryCards([
      { label: 'Cường độ ngày lễ', value: `${this.data.scenario.holiday_scale.toLocaleString('vi-VN')}×`, note: 'So với cấu hình gốc' },
      { label: 'Số sự kiện', value: `${this.data.scenario.holidays.length} sự kiện`, note: 'Trong một năm mô phỏng' },
    ])
    this.scenario.innerHTML = `
      <div class="scenario-demand">${this.data.product_labels.map((name, index) => `<div><span>${name}</span><strong>${this.data.scenario.normal_daily_demand[index]} sp/ngày</strong></div>`).join('')}</div>
      <div class="analysis-table-scroll scenario-table"><table><thead><tr><th>Ngày</th><th>Sự kiện</th>${this.data.product_labels.map((name) => `<th>${name}</th>`).join('')}</tr></thead><tbody>${this.data.scenario.holidays.map((holiday) => `<tr><td>${holiday.day}</td><td>${holiday.name}</td>${holiday.peak_per_product.map((value) => `<td>${value.toFixed(1)}×</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
  }
}
