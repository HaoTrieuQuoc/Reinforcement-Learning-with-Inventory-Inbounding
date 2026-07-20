import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { CSS2DRenderer, CSS2DObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js'
import { PRODUCT_COLORS, toHexColor } from './productColors.js'
import { RecordBuffer } from './buffer.js'
import { connectSimulation } from './socket.js'
import { Playback } from './playback.js'
import { drawChart } from './chart.js'
import { AnalysisDashboard } from './analysis.js'
import { getLiveProductSnapshot } from './liveSnapshot.js'
import { escapeHtml } from './detailData.js'
import { getServiceStatus } from './serviceStatus.js'

const BACKEND_PORT = import.meta.env.VITE_BACKEND_PORT || '8010'
const WS_PROTOCOL = window.location.protocol === 'https:' ? 'wss' : 'ws'
const WS_HOST = import.meta.env.VITE_BACKEND_HOST || window.location.hostname || 'localhost'
const WS_BASE_URL =
  import.meta.env.VITE_WS_BASE_URL || `${WS_PROTOCOL}://${WS_HOST}:${BACKEND_PORT}/ws/simulation`
const HTTP_PROTOCOL = window.location.protocol === 'https:' ? 'https' : 'http'
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || `${HTTP_PROTOCOL}://${WS_HOST}:${BACKEND_PORT}`
const DEFAULT_ALGO = 'sac'
const RECONNECT_DELAY_MS = 1000
const DEFAULT_SERVICE_TARGETS = {
  target_fill_rate: 0.97,
  warning_fill_rate: 0.93,
  target_max_end_inventory_days: 2.0,
  weekly_stockout_target_units: 30,
}

const RACK_WIDTH = 10.8
const RACK_HEIGHT = 5.1
const RACK_DEPTH = 2.1
const BAY_COUNT = 5
const SHELF_COUNT = 3
const BOXES_PER_SHELF = 4
const MAX_VISUAL_BOXES = SHELF_COUNT * BOXES_PER_SHELF

const container = document.querySelector('#app')
const statusBarEl = document.querySelector('#statusBar')
const legendEl = document.querySelector('#legend')
const algoSelectEl = document.querySelector('#algoSelect')
const applyConfigEl = document.querySelector('#applyConfig')
const configHintEl = document.querySelector('#configHint')
const holidayScaleEl = document.querySelector('#holidayScale')
const holidayScaleValueEl = document.querySelector('#holidayScaleValue')
const holidayScaleExampleEl = document.querySelector('#holidayScaleExample')
const demandInputs = Array.from({ length: 5 }, (_, index) => document.querySelector(`#demand${index}`))
const playPauseEl = document.querySelector('#playPause')
const speedEl = document.querySelector('#speed')
const scrubEl = document.querySelector('#scrub')
const holidayMarksEl = document.querySelector('#holidayMarks')
const weekInputEl = document.querySelector('#weekInput')
const weekGoEl = document.querySelector('#weekGo')
const autoOrbitEl = document.querySelector('#autoOrbit')
const weekLabelEl = document.querySelector('#weekLabel')
const holidayNoteEl = document.querySelector('#holidayNote')
const tooltipEl = document.querySelector('#tooltip')
const weeklyCostEl = document.querySelector('#weeklyCost')
const cumulativeCostEl = document.querySelector('#cumulativeCost')
const stockoutEl = document.querySelector('#stockout')
const storeUsageEl = document.querySelector('#storeUsage')
const procurementEl = document.querySelector('#procurement')
const storageEl = document.querySelector('#storage')
const shortageEl = document.querySelector('#shortage')
const revenueEl = document.querySelector('#revenue')
const profitEl = document.querySelector('#profit')
const productPanelEl = document.querySelector('#productPanel')
const chartCanvas = document.querySelector('#chart')
const chartCtx = chartCanvas.getContext('2d')
const analysisToggleEl = document.querySelector('#analysisToggle')
const analysisBackdropEl = document.querySelector('#analysisBackdrop')
const analysisCloseEl = document.querySelector('#analysisClose')
const analysisLoadingEl = document.querySelector('#analysisLoading')
const analysisResultEl = document.querySelector('#analysisResult')
const analysisTabs = [...document.querySelectorAll('.analysis-tab')]
const analysis = new AnalysisDashboard({
  canvas: document.querySelector('#analysisCanvas'),
  summary: document.querySelector('#analysisSummary'),
  table: document.querySelector('#analysisTable'),
  scenario: document.querySelector('#analysisScenario'),
  title: document.querySelector('#analysisTitle'),
  caption: document.querySelector('#analysisCaption'),
})

const scene = new THREE.Scene()
scene.background = new THREE.Color(0x07111f)
scene.fog = new THREE.Fog(0x07111f, 15, 31)

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 100)
camera.position.set(7.8, 6.4, 13.5)

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
renderer.setSize(window.innerWidth, window.innerHeight)
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFShadowMap
renderer.outputColorSpace = THREE.SRGBColorSpace
renderer.toneMapping = THREE.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.05
container.appendChild(renderer.domElement)

const labelRenderer = new CSS2DRenderer()
labelRenderer.setSize(window.innerWidth, window.innerHeight)
labelRenderer.domElement.style.position = 'absolute'
labelRenderer.domElement.style.inset = '0'
labelRenderer.domElement.style.pointerEvents = 'none'
container.appendChild(labelRenderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)
controls.target.set(0, 2.45, 0)
controls.enableDamping = true
controls.dampingFactor = 0.055
controls.minDistance = 9
controls.maxDistance = 21
controls.maxPolarAngle = Math.PI * 0.48
controls.autoRotateSpeed = 0.65

scene.add(new THREE.HemisphereLight(0xb9dcff, 0x172033, 1.35))
const keyLight = new THREE.DirectionalLight(0xffffff, 2.4)
keyLight.position.set(5, 11, 8)
keyLight.castShadow = true
keyLight.shadow.mapSize.set(2048, 2048)
scene.add(keyLight)
const rimLight = new THREE.SpotLight(0x38bdf8, 32, 28, Math.PI / 5, 0.65)
rimLight.position.set(-7, 8, 6)
rimLight.target.position.set(0, 2, 0)
scene.add(rimLight, rimLight.target)

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(30, 24),
  new THREE.MeshStandardMaterial({ color: 0x0b1625, roughness: 0.82, metalness: 0.12 }),
)
floor.rotation.x = -Math.PI / 2
floor.receiveShadow = true
scene.add(floor)

const floorGrid = new THREE.GridHelper(24, 24, 0x1f4561, 0x12263a)
floorGrid.position.y = 0.006
scene.add(floorGrid)

const backWall = new THREE.Mesh(
  new THREE.PlaneGeometry(25, 11),
  new THREE.MeshStandardMaterial({ color: 0x0a1422, roughness: 0.92 }),
)
backWall.position.set(0, 5.5, -4.2)
backWall.receiveShadow = true
scene.add(backWall)

const rackGroup = new THREE.Group()
scene.add(rackGroup)
const rackMaterial = new THREE.MeshStandardMaterial({ color: 0x71849a, metalness: 0.68, roughness: 0.3 })
const shelfMaterial = new THREE.MeshStandardMaterial({ color: 0x304963, metalness: 0.52, roughness: 0.4 })

function addRackBeam(width, height, depth, x, y, z, material = rackMaterial) {
  const beam = new THREE.Mesh(new THREE.BoxGeometry(width, height, depth), material)
  beam.position.set(x, y, z)
  beam.castShadow = true
  beam.receiveShadow = true
  rackGroup.add(beam)
}

function buildRackFrame() {
  const bayWidth = RACK_WIDTH / BAY_COUNT
  for (let bay = 0; bay <= BAY_COUNT; bay += 1) {
    const x = -RACK_WIDTH / 2 + bay * bayWidth
    addRackBeam(0.1, RACK_HEIGHT, 0.12, x, RACK_HEIGHT / 2, -RACK_DEPTH / 2)
    addRackBeam(0.1, RACK_HEIGHT, 0.12, x, RACK_HEIGHT / 2, RACK_DEPTH / 2)
  }
  for (let shelf = 0; shelf <= SHELF_COUNT; shelf += 1) {
    const y = 0.15 + shelf * 1.55
    addRackBeam(RACK_WIDTH + 0.2, 0.12, RACK_DEPTH + 0.18, 0, y, 0, shelfMaterial)
  }
  addRackBeam(RACK_WIDTH + 0.35, 0.16, 0.16, 0, RACK_HEIGHT, -RACK_DEPTH / 2)
  addRackBeam(RACK_WIDTH + 0.35, 0.16, 0.16, 0, RACK_HEIGHT, RACK_DEPTH / 2)
}

buildRackFrame()

const buffer = new RecordBuffer()
const playback = new Playback(buffer)
let productLabels = []
let allocatedM2 = []
let retailFootprintM2 = []
let retailStoreAreaM2 = 25
let totalWeeks = 52
let holidays = []
let serviceTargets = { ...DEFAULT_SERVICE_TARGETS }
let activeSocket = null
let reconnectTimer = null
let rackBays = []
let hoverMeshes = []
let lastRecordForTooltip = null
let lastRenderedIndex = -1
let analysisCacheKey = null
let analysisWasPlaying = false

function createProductBox(productIndex, home) {
  const color = PRODUCT_COLORS[productIndex]
  const dimensions = [
    [0.7, 0.34, 0.62],
    [0.72, 0.42, 0.72],
    [0.8, 0.48, 0.76],
    [0.58, 0.42, 0.55],
    [0.58, 0.34, 0.48],
  ][productIndex]
  const material = new THREE.MeshStandardMaterial({
    color,
    metalness: 0.12,
    roughness: 0.38,
    emissive: new THREE.Color(color).multiplyScalar(0.06),
  })
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...dimensions), material)
  mesh.castShadow = true
  mesh.receiveShadow = true
  mesh.userData.productIndex = productIndex
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(mesh.geometry),
    new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.18 }),
  )
  const group = new THREE.Group()
  group.add(mesh, edges)
  group.position.copy(home)
  group.scale.setScalar(0.001)
  rackGroup.add(group)
  hoverMeshes.push(mesh)
  return {
    group,
    mesh,
    home: home.clone(),
    target: home.clone(),
    targetVisible: 0,
    currentScale: 0.001,
  }
}

function buildProductBays(labels) {
  const bayWidth = RACK_WIDTH / BAY_COUNT
  rackBays = labels.map((label, productIndex) => {
    const centerX = -RACK_WIDTH / 2 + bayWidth * (productIndex + 0.5)
    const boxes = []
    for (let index = 0; index < MAX_VISUAL_BOXES; index += 1) {
      const shelf = Math.floor(index / BOXES_PER_SHELF)
      const slot = index % BOXES_PER_SHELF
      const xOffset = slot % 2 === 0 ? -0.46 : 0.46
      const zOffset = slot < 2 ? -0.42 : 0.42
      const home = new THREE.Vector3(centerX + xOffset, 0.52 + shelf * 1.55, zOffset)
      boxes.push(createProductBox(productIndex, home))
    }

    const titleDiv = document.createElement('div')
    titleDiv.className = 'label3d'
    titleDiv.textContent = label
    const titleLabel = new CSS2DObject(titleDiv)
    titleLabel.position.set(centerX, RACK_HEIGHT + 0.35, 0)
    rackGroup.add(titleLabel)

    const detailDiv = document.createElement('div')
    detailDiv.className = 'dimLabel3d'
    detailDiv.textContent = 'Đang chờ dữ liệu'
    const detailLabel = new CSS2DObject(detailDiv)
    detailLabel.position.set(centerX, -0.18, RACK_DEPTH / 2 + 0.05)
    rackGroup.add(detailLabel)
    return { productIndex, boxes, detailLabel, visualCount: 0 }
  })
}

function setRackInventory(record) {
  rackBays.forEach((bay, productIndex) => {
    const snapshot = getLiveProductSnapshot(record, productIndex)
    const occupied = snapshot.footprintM2
    const allocated = Math.max(allocatedM2[productIndex], 0.01)
    const ratio = occupied / allocated
    const desiredCount = Math.min(
      MAX_VISUAL_BOXES,
      Math.max(0, Math.round(ratio * MAX_VISUAL_BOXES)),
    )

    bay.boxes.forEach((box, index) => {
      const shouldBeVisible = index < desiredCount
      if (shouldBeVisible && box.targetVisible === 0) {
        box.group.position.set(box.home.x, box.home.y + 0.25, 4.1 + productIndex * 0.08)
        box.currentScale = 0.16
        box.group.scale.setScalar(box.currentScale)
      }
      box.targetVisible = shouldBeVisible ? 1 : 0
      box.target.copy(box.home)
      if (!shouldBeVisible) box.target.z = 4.2
    })

    bay.visualCount = desiredCount
    const units = Math.round(snapshot.units)
    const order = Math.round(snapshot.orderQty)
    bay.detailLabel.element.textContent = `Nhập +${order}  ·  Tồn ${units}  ·  ${occupied.toFixed(1)} m²`
  })
}

function updateBoxAnimations(deltaMs) {
  const deltaSeconds = Math.min(deltaMs / 1000, 0.05)
  const moveFactor = 1 - Math.exp(-deltaSeconds * 5.8)
  const scaleFactor = 1 - Math.exp(-deltaSeconds * 7.5)

  rackBays.forEach((bay) => {
    bay.boxes.forEach((box) => {
      box.group.position.lerp(box.target, moveFactor)
      box.currentScale = THREE.MathUtils.lerp(box.currentScale, box.targetVisible, scaleFactor)
      box.group.scale.setScalar(Math.max(box.currentScale, 0.001))
      box.group.rotation.y = THREE.MathUtils.lerp(box.group.rotation.y, 0, moveFactor)
      box.group.visible = box.targetVisible > 0 || box.currentScale > 0.025
      if (!box.targetVisible && box.currentScale < 0.03) {
        box.group.position.copy(box.home)
      }
    })
  })
}

function renderLegend(labels) {
  legendEl.innerHTML = labels
    .map((label, index) => {
      const color = `#${toHexColor(PRODUCT_COLORS[index])}`
      return `<div class="legend-row"><span class="legend-name"><span class="swatch" style="background:${color};color:${color}"></span>${escapeHtml(label)}</span><span>Khoang ${index + 1}</span></div>`
    })
    .join('')
}

function readScenario() {
  const demand = demandInputs.map((input) => Number(input.value))
  if (demand.some((value) => !Number.isFinite(value) || value < 1 || value > 200)) {
    throw new Error('Nhu cầu mỗi sản phẩm phải nằm trong khoảng 1–200.')
  }
  return {
    demand,
    holidayScale: Number(holidayScaleEl.value),
  }
}

function buildWsUrl(algo, scenario) {
  const url = new URL(WS_BASE_URL)
  url.searchParams.set('algo', algo)
  url.searchParams.set('demand', scenario.demand.join(','))
  url.searchParams.set('holiday_scale', String(scenario.holidayScale))
  return url.toString()
}

function scenarioKey(scenario) {
  return `${scenario.demand.join(',')}|${scenario.holidayScale}`
}

async function loadComparison(scenario) {
  const key = scenarioKey(scenario)
  if (analysis.data && analysisCacheKey === key) {
    analysis.render(analysis.activeView)
    return
  }

  analysisLoadingEl.hidden = false
  analysisResultEl.hidden = true
  analysisLoadingEl.innerHTML = '<div><div class="loading-ring"></div><strong>Đang chạy so sánh bốn thuật toán</strong><br><span>Q-learning và SARSA cần huấn luyện theo kịch bản hiện tại, vui lòng chờ.</span></div>'
  const url = new URL('/api/comparison', API_BASE_URL)
  url.searchParams.set('demand', scenario.demand.join(','))
  url.searchParams.set('holiday_scale', String(scenario.holidayScale))
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Không thể tải dữ liệu phân tích (${response.status}).`)
  analysisLoadingEl.hidden = true
  analysisResultEl.hidden = false
  analysis.setData(await response.json())
  analysisCacheKey = key
}

async function openAnalysis() {
  let scenario
  try {
    scenario = readScenario()
  } catch (error) {
    setStatus(error.message, 'danger')
    return
  }
  analysisWasPlaying = playback.playing
  playback.pause()
  playPauseEl.textContent = 'Tiếp tục'
  analysisBackdropEl.hidden = false
  try {
    await loadComparison(scenario)
  } catch (error) {
    analysisLoadingEl.innerHTML = `<div><strong>Không tải được dữ liệu phân tích</strong><br><span>${error.message}</span></div>`
  }
}

function closeAnalysis() {
  analysisBackdropEl.hidden = true
  if (analysisWasPlaying) {
    playback.play()
    playPauseEl.textContent = 'Tạm dừng'
  }
}

function setStatus(message, type = '') {
  statusBarEl.textContent = message
  statusBarEl.className = type
}

function connect(algo, scenario) {
  if (reconnectTimer) window.clearTimeout(reconnectTimer)
  reconnectTimer = null
  if (activeSocket) {
    activeSocket.onclose = null
    activeSocket.close()
  }

  buffer.clear()
  playback.reset()
  playback.play()
  playPauseEl.textContent = 'Tạm dừng'
  lastRenderedIndex = -1
  applyConfigEl.disabled = true
  configHintEl.textContent = algo === 'sac'
    ? 'Đang chạy SAC với kịch bản mới...'
    : 'Đang huấn luyện agent theo kịch bản mới, vui lòng chờ...'
  setStatus('Đang chuẩn bị mô phỏng...', '')

  let socket = null
  let streamComplete = false
  socket = connectSimulation({
    url: buildWsUrl(algo, scenario),
    onMetadata: (metadata) => {
      totalWeeks = metadata.total_weeks
      allocatedM2 = metadata.allocated_m2
      retailFootprintM2 = metadata.retail_footprint_m2
      retailStoreAreaM2 = metadata.retail_store_area_m2
      productLabels = metadata.product_labels
      holidays = metadata.holidays ?? []
      serviceTargets = { ...DEFAULT_SERVICE_TARGETS, ...(metadata.service ?? {}) }

      if (rackBays.length === 0) buildProductBays(productLabels)
      renderLegend(productLabels)
      if (algoSelectEl.options.length === 0) {
        algoSelectEl.innerHTML = metadata.algorithms
          .map((item) => `<option value="${escapeHtml(item.key)}">${escapeHtml(item.label)}</option>`)
          .join('')
      }
      algoSelectEl.value = metadata.algo
      scrubEl.max = String(totalWeeks - 1)
      weekInputEl.max = String(totalWeeks)
      holidayMarksEl.innerHTML = holidays
        .map((holiday) => `<option value="${holiday.week}" label="${holiday.name}"></option>`)
        .join('')
      applyConfigEl.disabled = false
      configHintEl.textContent = 'Đã áp dụng cấu hình. Dùng thanh thời gian để xem quyết định của agent.'
      setStatus('Đang nhận dữ liệu mô phỏng...', 'ok')
    },
    onRecord: (record) => {
      buffer.push(record)
      streamComplete = buffer.length >= totalWeeks
    },
    onClose: () => {
      if (activeSocket !== socket || streamComplete) return
      setStatus('Mất kết nối backend, đang thử lại...', 'warning')
      reconnectTimer = window.setTimeout(() => connect(algo, scenario), RECONNECT_DELAY_MS)
    },
    onError: () => setStatus('Không thể kết nối backend mô phỏng.', 'danger'),
  })
  activeSocket = socket
}

// Reference peak used only for the on-slider example text: iPhone's biggest
// configured spike (Tet Nguyen Dan) from config.BUSINESS_CONFIG["holidays"][20].
// peak_per_product[0]. iPhone's peak varies by holiday (1.3x-3.5x); this picks
// the largest so the example reads as "worst case". See also
// dashboard/backend/rollout.py's build_holidays(), which applies the same
// formula server-side for the actual simulation.
const HOLIDAY_EXAMPLE_BASE_PEAK = 3.5

function renderHolidayScale() {
  const scale = Number(holidayScaleEl.value)
  holidayScaleValueEl.textContent = `${scale.toLocaleString('vi-VN')}×`
  const scaledPeak = 1 + (HOLIDAY_EXAMPLE_BASE_PEAK - 1) * scale
  holidayScaleExampleEl.textContent =
    `Ví dụ: iPhone dịp lễ x${HOLIDAY_EXAMPLE_BASE_PEAK.toLocaleString('vi-VN')} → x${scaledPeak.toLocaleString('vi-VN', { maximumFractionDigits: 1 })} nhu cầu so với ngày thường`
}

holidayScaleEl.addEventListener('input', renderHolidayScale)
renderHolidayScale()

applyConfigEl.addEventListener('click', () => {
  try {
    connect(algoSelectEl.value || DEFAULT_ALGO, readScenario())
  } catch (error) {
    configHintEl.textContent = error.message
    setStatus(error.message, 'danger')
  }
})

analysisToggleEl.addEventListener('click', openAnalysis)
analysisCloseEl.addEventListener('click', closeAnalysis)
analysisBackdropEl.addEventListener('click', (event) => {
  if (event.target === analysisBackdropEl) closeAnalysis()
})
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !analysisBackdropEl.hidden) closeAnalysis()
})
analysisTabs.forEach((tab) => {
  tab.addEventListener('click', () => {
    analysisTabs.forEach((item) => item.classList.toggle('active', item === tab))
    analysis.render(tab.dataset.view)
  })
})

algoSelectEl.addEventListener('change', () => {
  try {
    connect(algoSelectEl.value, readScenario())
  } catch (error) {
    setStatus(error.message, 'danger')
  }
})

playPauseEl.addEventListener('click', () => {
  if (playback.playing) {
    playback.pause()
    playPauseEl.textContent = 'Tiếp tục'
  } else {
    playback.play()
    playPauseEl.textContent = 'Tạm dừng'
  }
})

speedEl.addEventListener('change', () => playback.setSpeed(Number(speedEl.value)))
scrubEl.addEventListener('input', () => {
  playback.pause()
  playPauseEl.textContent = 'Tiếp tục'
  playback.seek(Number(scrubEl.value))
})

function jumpToWeek() {
  const week = Number(weekInputEl.value)
  if (!Number.isInteger(week) || week < 1 || week > totalWeeks) return
  playback.pause()
  playPauseEl.textContent = 'Tiếp tục'
  playback.seek(week - 1)
}

weekGoEl.addEventListener('click', jumpToWeek)
weekInputEl.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') jumpToWeek()
})
autoOrbitEl.addEventListener('click', () => {
  controls.autoRotate = !controls.autoRotate
  autoOrbitEl.textContent = `Xoay tự động: ${controls.autoRotate ? 'bật' : 'tắt'}`
})

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
renderer.domElement.addEventListener('mousemove', (event) => {
  if (!lastRecordForTooltip || rackBays.length === 0) {
    tooltipEl.style.display = 'none'
    return
  }
  pointer.x = (event.clientX / window.innerWidth) * 2 - 1
  pointer.y = -(event.clientY / window.innerHeight) * 2 + 1
  raycaster.setFromCamera(pointer, camera)
  const hit = raycaster.intersectObjects(hoverMeshes, false)[0]
  if (!hit || !hit.object.parent.visible) {
    tooltipEl.style.display = 'none'
    return
  }
  const index = hit.object.userData.productIndex
  const snapshot = getLiveProductSnapshot(lastRecordForTooltip, index)
  const units = Math.round(snapshot.units)
  const occupied = snapshot.footprintM2
  const allocated = allocatedM2[index]
  tooltipEl.innerHTML = `<strong>${escapeHtml(productLabels[index])}</strong><br>Nhập đầu tuần: ${Math.round(snapshot.initialOrderQty)} sản phẩm<br>Nhập giữa tuần: ${Math.round(snapshot.midweekOrderQty)} sản phẩm<br>Tồn sau nhập đầu tuần: ${units} sản phẩm<br>Tồn sau nhập giữa tuần: ${Math.round(snapshot.midweekUnits)} sản phẩm<br>Diện tích đầu/giữa tuần: ${occupied.toFixed(1)} / ${snapshot.midweekFootprintM2.toFixed(1)} m²`
  tooltipEl.style.display = 'block'
  tooltipEl.style.left = `${event.clientX + 14}px`
  tooltipEl.style.top = `${event.clientY + 14}px`
})
renderer.domElement.addEventListener('mouseleave', () => { tooltipEl.style.display = 'none' })

function renderProductPanel(record) {
  productPanelEl.innerHTML = productLabels
    .map((label, index) => {
      const color = `#${toHexColor(PRODUCT_COLORS[index])}`
      const snapshot = getLiveProductSnapshot(record, index)
      const order = Math.round(snapshot.orderQty)
      const initialOrder = Math.round(snapshot.initialOrderQty)
      const midweekOrder = Math.round(snapshot.midweekOrderQty)
      const inventory = Math.round(snapshot.units)
      const area = snapshot.footprintM2.toFixed(1)
      const fillRate = Number(record.fill_rate_pp?.[index] ?? 0) * 100
      const inventoryDays = Number(record.inventory_days_pp?.[index] ?? 0)
      return `<div class="row"><span class="legend-name"><span class="swatch" style="background:${color};color:${color}"></span>${escapeHtml(label)}</span><span>+${initialOrder} đầu tuần +${midweekOrder} giữa tuần = ${order} · ${inventory} sp sau đợt đầu · ${area} m² · ${fillRate.toFixed(1)}% đáp ứng · ${inventoryDays.toFixed(1)} ngày tồn</span></div>`
    })
    .join('')
}

function currentHoliday(week) {
  const zeroBasedWeek = week - 1
  return holidays.find((holiday) => Math.abs(zeroBasedWeek - holiday.week) <= holiday.width_weeks)
}

function updateStatus(record) {
  const peakM2 = record.retail_m2_peak_after_replenishment ?? record.retail_m2_after_order
  const overCapacity = peakM2 >= record.retail_m2_capacity * 0.98
  const service = getServiceStatus(record, serviceTargets)
  if (service.tone !== 'ok') {
    setStatus(`Tuần ${record.week}: ${service.message}`, service.tone)
  } else if (overCapacity) {
    setStatus(`Tuần ${record.week}: diện tích kho gần đầy, agent phải giới hạn đơn nhập`, 'warning')
  } else {
    setStatus(`Tuần ${record.week}: ${service.message}; kho cố định ${retailStoreAreaM2.toFixed(0)} m²`, 'ok')
  }
}

function updateCurrentWeek(record, index) {
  setRackInventory(record)
  lastRecordForTooltip = record
  scrubEl.value = String(index)
  weekLabelEl.textContent = `Tuần ${record.week} / ${totalWeeks}`
  weeklyCostEl.textContent = formatVnd(record.total_cost)
  cumulativeCostEl.textContent = formatVnd(record.cumulative_cost)
  stockoutEl.textContent = record.stockout_units > 0 ? `${record.stockout_units} sản phẩm` : 'Không'
  const midweekM2 = record.retail_m2_after_midweek_order ?? record.retail_m2_after_order
  storeUsageEl.textContent = `Đầu ${record.retail_m2_after_order.toFixed(1)} · giữa ${midweekM2.toFixed(1)} / ${record.retail_m2_capacity.toFixed(1)} m²`
  procurementEl.textContent = formatVnd(record.procurement)
  storageEl.textContent = formatVnd(record.storage)
  shortageEl.textContent = formatVnd(record.shortage)

  const visibleRecords = buffer.records.slice(0, index + 1)
  const cumulativeRevenue = visibleRecords.reduce((sum, item) => sum + item.revenue, 0)
  const profit = cumulativeRevenue - record.cumulative_cost
  revenueEl.textContent = formatVnd(cumulativeRevenue)
  profitEl.textContent = formatVnd(profit)
  profitEl.className = profit >= 0 ? 'positive' : 'negative'
  renderProductPanel(record)
  updateStatus(record)

  const holiday = currentHoliday(record.week)
  holidayNoteEl.textContent = holiday
    ? `Cao điểm ${holiday.name}: nhu cầu tăng, cần theo dõi nguy cơ thiếu hàng.`
    : 'Tuần thường: nhu cầu chịu ảnh hưởng mùa vụ và ngày trong tuần.'
}

function formatVnd(value) {
  return new Intl.NumberFormat('vi-VN', {
    style: 'currency',
    currency: 'VND',
    notation: 'compact',
    maximumFractionDigits: 1,
  }).format(value)
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight
  camera.updateProjectionMatrix()
  renderer.setSize(window.innerWidth, window.innerHeight)
  labelRenderer.setSize(window.innerWidth, window.innerHeight)
  if (!analysisBackdropEl.hidden && analysis.data) analysis.render(analysis.activeView)
})

let lastFrameTime = null
function animate(now) {
  requestAnimationFrame(animate)
  const deltaMs = lastFrameTime === null ? 0 : now - lastFrameTime
  lastFrameTime = now
  controls.update()
  if (deltaMs > 0) {
    playback.tick(deltaMs)
    updateBoxAnimations(deltaMs)
  }

  if (rackBays.length > 0 && playback.currentIndex !== lastRenderedIndex) {
    const record = playback.getCurrentRecord()
    if (record) {
      updateCurrentWeek(record, playback.currentIndex)
      drawChart(chartCtx, chartCanvas.width, chartCanvas.height, buffer.records, playback.currentIndex, totalWeeks)
      lastRenderedIndex = playback.currentIndex
    }
  }
  renderer.render(scene, camera)
  labelRenderer.render(scene, camera)
}

connect(DEFAULT_ALGO, readScenario())
requestAnimationFrame(animate)
