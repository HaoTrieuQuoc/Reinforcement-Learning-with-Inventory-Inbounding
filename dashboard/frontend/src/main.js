import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { CSS2DRenderer, CSS2DObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js'
import { PRODUCT_COLORS, OVERSTOCK_COLOR } from './productColors.js'
import { RecordBuffer } from './buffer.js'
import { connectSimulation } from './socket.js'
import { Playback } from './playback.js'
import { computeRackLayout, ROOM_WIDTH, ROOM_DEPTH } from './roomLayout.js'
import { drawChart } from './chart.js'

// Every rack is a fixed 6-tier automated pallet rack (steel frame + shelf
// beams) with the SAME footprint (equal kệ, per the carton-based capacity
// model — see config.RACK_CAPACITY_CARTONS). A rack can hold more than one
// product: its width is split into equal vertical "lanes", one per product
// in that rack's group, each lane getting its own pallet columns. Pallets
// slide in/out from a shared loading dock as inventory changes day to day.
const TIERS = 6
const RACK_TOTAL_COLUMNS = 6
const RACK_MAX_HEIGHT = 4
const TIER_HEIGHT = RACK_MAX_HEIGHT / TIERS
const WALL_HEIGHT = 3

// Pallets beyond 100% of a product's allocated_cartons share stack in a
// visible overflow column above the rack's top tier (capped at
// OVERFLOW_CAP units, reached at OVERFLOW_RATIO_CAP i.e. +50% over budget)
// — the overstock equivalent of "breaking out of the shelf", now as literal
// precariously stacked pallets.
const OVERFLOW_CAP = 6
const OVERFLOW_RATIO_CAP = 0.5

const PALLET_ENTER_RATE_PER_SEC = 3.5
const PALLET_LEAVE_DURATION_SEC = 0.5

const BACKEND_PORT = import.meta.env.VITE_BACKEND_PORT || '8000'
const WS_URL = `ws://localhost:${BACKEND_PORT}/ws/simulation`

const container = document.querySelector('#app')
const legendEl = document.querySelector('#legend')
legendEl.textContent = 'Connecting to simulation...'

const scene = new THREE.Scene()
scene.background = new THREE.Color(0x101418)
scene.fog = new THREE.Fog(0x101418, 14, 32)

const camera = new THREE.PerspectiveCamera(
  50,
  window.innerWidth / window.innerHeight,
  0.1,
  100,
)
camera.position.set(8, 8, 14)

const renderer = new THREE.WebGLRenderer({ antialias: true })
renderer.setSize(window.innerWidth, window.innerHeight)
renderer.setPixelRatio(window.devicePixelRatio)
container.appendChild(renderer.domElement)

// CSS2DRenderer draws HTML labels (product names, pallet counts) that stay
// pinned to 3D positions but render as crisp text instead of a texture.
const labelRenderer = new CSS2DRenderer()
labelRenderer.setSize(window.innerWidth, window.innerHeight)
labelRenderer.domElement.style.position = 'absolute'
labelRenderer.domElement.style.top = '0'
labelRenderer.domElement.style.left = '0'
labelRenderer.domElement.style.pointerEvents = 'none'
container.appendChild(labelRenderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)
controls.target.set(0, RACK_MAX_HEIGHT / 4, 0)
controls.enableDamping = true
controls.autoRotateSpeed = 1.2

scene.add(new THREE.AmbientLight(0xffffff, 0.6))
const directional = new THREE.DirectionalLight(0xffffff, 0.8)
directional.position.set(5, 10, 5)
scene.add(directional)

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(24, 24),
  new THREE.MeshStandardMaterial({ color: 0x22282f }),
)
floor.rotation.x = -Math.PI / 2
scene.add(floor)

const floorGrid = new THREE.GridHelper(ROOM_WIDTH, 12, 0x3a4653, 0x2a323b)
floorGrid.position.y = 0.005
scene.add(floorGrid)

// Two half-height walls (back + one side) give the room a sense of physical
// enclosure without blocking the camera's view of the racks from the front.
const wallMaterial = new THREE.MeshStandardMaterial({
  color: 0x1b2128,
  transparent: true,
  opacity: 0.85,
  side: THREE.DoubleSide,
})
const backWall = new THREE.Mesh(new THREE.PlaneGeometry(ROOM_WIDTH, WALL_HEIGHT), wallMaterial)
backWall.position.set(0, WALL_HEIGHT / 2, -ROOM_DEPTH / 2)
scene.add(backWall)

const sideWall = new THREE.Mesh(new THREE.PlaneGeometry(ROOM_DEPTH, WALL_HEIGHT), wallMaterial)
sideWall.position.set(-ROOM_WIDTH / 2, WALL_HEIGHT / 2, 0)
sideWall.rotation.y = Math.PI / 2
scene.add(sideWall)

const roomOutline = new THREE.LineLoop(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-ROOM_WIDTH / 2, 0.01, -ROOM_DEPTH / 2),
    new THREE.Vector3(ROOM_WIDTH / 2, 0.01, -ROOM_DEPTH / 2),
    new THREE.Vector3(ROOM_WIDTH / 2, 0.01, ROOM_DEPTH / 2),
    new THREE.Vector3(-ROOM_WIDTH / 2, 0.01, ROOM_DEPTH / 2),
  ]),
  new THREE.LineBasicMaterial({ color: 0x4a5a68 }),
)
scene.add(roomOutline)

const tileDividerGroup = new THREE.Group()
scene.add(tileDividerGroup)

// Shared loading dock in front of the room — every entering pallet starts
// here and slides to its shelf slot, giving "inventory arriving" a single,
// legible origin point instead of popping in mid-air.
const DOCK_Z = ROOM_DEPTH / 2 + 2.5
const dockPlatform = new THREE.Mesh(
  new THREE.BoxGeometry(ROOM_WIDTH * 0.9, 0.15, 1.2),
  new THREE.MeshStandardMaterial({ color: 0x333c44 }),
)
dockPlatform.position.set(0, 0.075, DOCK_Z)
scene.add(dockPlatform)

const dockLabelDiv = document.createElement('div')
dockLabelDiv.className = 'label3d'
dockLabelDiv.textContent = 'Loading Dock'
const dockLabel = new CSS2DObject(dockLabelDiv)
dockLabel.position.set(0, 0.5, DOCK_Z + 0.8)
scene.add(dockLabel)

function disposeGroup(group) {
  group.traverse((child) => {
    if (child.geometry) child.geometry.dispose()
    if (child.material) child.material.dispose()
  })
}

// One steel frame per rack group (built from rack_groups metadata), sized
// to an equal rack footprint. Every rack carries all NUM_PRODUCTS products
// side by side (a real rack holds a mix of goods, not one SKU), so each
// product's total inventory is split evenly across its lanes — one lane
// per rack. `productRacks` is a flat list of ALL those lanes (rackCount x
// productCount), each tagged with its own `productIndex` so per-lane
// pallet counts and per-product totals (tooltip, side panel) can both be
// read back out. Built once metadata (rack_groups) arrives.
let racks = []
let productRacks = []

function buildRackFrame(x, width, depth) {
  const group = new THREE.Group()
  const frameMaterial = new THREE.MeshStandardMaterial({ color: 0x55606c })
  const postSize = 0.06
  const halfW = (width * 0.85) / 2
  const halfD = (depth * 0.85) / 2

  ;[[-halfW, -halfD], [halfW, -halfD], [halfW, halfD], [-halfW, halfD]].forEach(([dx, dz]) => {
    const post = new THREE.Mesh(
      new THREE.BoxGeometry(postSize, RACK_MAX_HEIGHT, postSize),
      frameMaterial,
    )
    post.position.set(x + dx, RACK_MAX_HEIGHT / 2, dz)
    group.add(post)
  })

  for (let tier = 0; tier <= TIERS; tier += 1) {
    const beam = new THREE.Mesh(
      new THREE.BoxGeometry(width * 0.85, 0.03, depth * 0.85),
      frameMaterial,
    )
    beam.position.set(x, tier * TIER_HEIGHT, 0)
    group.add(beam)
  }

  scene.add(group)
  return group
}

// laneIndex/laneCount splits the rack's width into equal vertical lanes,
// one per product sharing the rack; columnsPerLane splits RACK_TOTAL_COLUMNS
// evenly so every rack (regardless of how many products it holds) uses the
// same total column budget across its lanes.
function computeSlotPositions(x, width, depth, laneIndex, laneCount) {
  const usableWidth = width * 0.85
  const usableDepth = depth * 0.85
  const laneWidth = usableWidth / laneCount
  const laneX = x - usableWidth / 2 + laneWidth * (laneIndex + 0.5)
  const columnsPerLane = Math.max(1, Math.round(RACK_TOTAL_COLUMNS / laneCount))
  const palletWidth = (laneWidth / columnsPerLane) * 0.75
  const palletDepth = usableDepth * 0.7
  const palletHeight = TIER_HEIGHT * 0.55

  const positions = []
  for (let tier = 0; tier < TIERS; tier += 1) {
    const y = tier * TIER_HEIGHT + palletHeight / 2 + 0.05
    for (let col = 0; col < columnsPerLane; col += 1) {
      const slotX = laneX - laneWidth / 2 + (laneWidth * (col + 0.5)) / columnsPerLane
      positions.push({ x: slotX, y, z: 0, w: palletWidth, d: palletDepth, h: palletHeight })
    }
  }
  return positions
}

function computeOverflowPositions(laneX, laneWidth) {
  const baseY = RACK_MAX_HEIGHT + 0.25
  const positions = []
  for (let i = 0; i < OVERFLOW_CAP; i += 1) {
    positions.push({ x: laneX, y: baseY + i * 0.3, z: 0, w: laneWidth * 0.5, d: 0.5, h: 0.22 })
  }
  return positions
}

// Cartons stacked per pallet in a 2x2 grid, not one undivided block — a real
// pallet carries several separate boxes, and rendering it as a single slab
// hid that from the user (they only ever saw "goods", not carton counts).
// Sharing one material across the 4 cartons keeps enter/leave opacity tweens
// (see updatePallets) working exactly as before, just applied to 4 meshes.
const CARTON_GRID = 2

function createPalletMesh(color, slot) {
  const group = new THREE.Group()

  const skidMaterial = new THREE.MeshStandardMaterial({
    color: 0x6b4a2b,
    transparent: true,
    opacity: 1,
  })
  const skid = new THREE.Mesh(new THREE.BoxGeometry(slot.w, slot.h * 0.25, slot.d), skidMaterial)
  skid.position.y = -slot.h * 0.375
  group.add(skid)

  const boxMaterial = new THREE.MeshStandardMaterial({ color, transparent: true, opacity: 1 })
  const cellW = (slot.w * 0.85) / CARTON_GRID
  const cellD = (slot.d * 0.85) / CARTON_GRID
  const cartonH = slot.h * 0.75
  const boxMeshes = []

  for (let i = 0; i < CARTON_GRID; i += 1) {
    for (let j = 0; j < CARTON_GRID; j += 1) {
      const carton = new THREE.Mesh(
        new THREE.BoxGeometry(cellW * 0.82, cartonH, cellD * 0.82),
        boxMaterial,
      )
      carton.position.set(
        (i - (CARTON_GRID - 1) / 2) * cellW,
        slot.h * 0.125,
        (j - (CARTON_GRID - 1) / 2) * cellD,
      )
      group.add(carton)
      boxMeshes.push(carton)
    }
  }

  return { group, skidMaterial, boxMaterial, boxMeshes }
}

function buildRoom(rackGroups, productLabelsList) {
  const rackTiles = computeRackLayout(rackGroups)

  tileDividerGroup.clear()
  rackTiles.slice(0, -1).forEach((tile) => {
    const dividerX = tile.x + tile.width / 2 + 0.15
    const divider = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(dividerX, 0.01, -ROOM_DEPTH / 2),
        new THREE.Vector3(dividerX, 0.01, ROOM_DEPTH / 2),
      ]),
      new THREE.LineBasicMaterial({ color: 0x3a4653 }),
    )
    tileDividerGroup.add(divider)
  })

  racks.forEach((rack) => {
    scene.remove(rack.frameGroup)
    disposeGroup(rack.frameGroup)
  })
  productRacks.forEach((lane) => {
    scene.remove(lane.nameLabel)
    scene.remove(lane.dimLabel)
    ;[...lane.pallets, ...lane.overflowPallets].forEach((pallet) => {
      scene.remove(pallet.group)
      disposeGroup(pallet.group)
    })
  })

  productRacks = []

  // No rack-group label here — a generic "Rack A" tag never actually said
  // which product was inside, since every rack holds all products. The
  // per-lane colored name label below (one per product) is what carries
  // that information, so a redundant rack-level tag was dropped.
  racks = rackTiles.map(({ x, width, depth, productIndices }) => {
    const frameGroup = buildRackFrame(x, width, depth)

    const laneCount = productIndices.length
    const usableWidth = width * 0.85
    // Every rack lists the same productIndices (all products), so a
    // product's total stock is shared across exactly `rackTiles.length`
    // lanes — one per rack. Each lane displays and fills to 1/racksSharing
    // of that product's real total (see syncRackPallets below), so the
    // sum across lanes always reconstructs the true inventory count.
    const racksSharing = rackTiles.length

    productIndices.forEach((productIndex, laneIndex) => {
      const laneWidth = usableWidth / laneCount
      const laneX = x - usableWidth / 2 + laneWidth * (laneIndex + 0.5)
      const columnsPerLane = Math.max(1, Math.round(RACK_TOTAL_COLUMNS / laneCount))
      const baseSlots = TIERS * columnsPerLane
      const colorHex = PRODUCT_COLORS[productIndex].toString(16).padStart(6, '0')

      // A colored swatch on the name label ties it back to the legend and
      // to that product's pallet color, since a shared rack otherwise gives
      // no visual cue for "this lane is iPhone, that one is iPad".
      const nameDiv = document.createElement('div')
      nameDiv.className = 'label3d'
      nameDiv.innerHTML = `<span style="display:inline-block;width:9px;height:9px;margin-right:5px;border-radius:2px;background:#${colorHex};vertical-align:middle"></span>${productLabelsList[productIndex]}`
      const nameLabel = new CSS2DObject(nameDiv)
      nameLabel.position.set(laneX, RACK_MAX_HEIGHT + 0.3, 0)
      scene.add(nameLabel)

      const dimDiv = document.createElement('div')
      dimDiv.className = 'dimLabel3d'
      dimDiv.textContent = `0 units · 0/${baseSlots} pallets`
      const dimLabel = new CSS2DObject(dimDiv)
      dimLabel.position.set(laneX, 0.05, depth / 2 + 0.35)
      scene.add(dimLabel)

      // Vertical divider between lanes sharing one rack (not drawn before
      // the first lane, or between separate racks — that's tileDividerGroup
      // above): without this, two products' pallet columns visually blend
      // into one undivided block.
      if (laneIndex > 0) {
        const dividerX = laneX - laneWidth / 2
        const laneDivider = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(dividerX, 0.01, -depth / 2),
            new THREE.Vector3(dividerX, 0.01, depth / 2),
          ]),
          new THREE.LineBasicMaterial({ color: 0x2a323b }),
        )
        tileDividerGroup.add(laneDivider)
      }

      productRacks.push({
        productIndex,
        racksSharing,
        x: laneX,
        baseSlots,
        nameLabel,
        dimLabel,
        slotPositions: computeSlotPositions(x, width, depth, laneIndex, laneCount),
        overflowPositions: computeOverflowPositions(laneX, laneWidth),
        pallets: [],
        overflowPallets: [],
      })
    })

    return { x, width, depth, frameGroup }
  })
}

// Grows or shrinks `list` toward `desiredCount` pallets: new pallets spawn
// at the loading dock and slide (tween) to their slot; removed pallets fade
// out in place rather than disappearing instantly.
function adjustPalletCount(rack, list, positions, desiredCount, color) {
  const settledCount = list.filter((pallet) => pallet.state !== 'leaving').length

  if (desiredCount > settledCount) {
    for (let i = settledCount; i < desiredCount; i += 1) {
      const slot = positions[i]
      if (!slot) break
      const { group, skidMaterial, boxMaterial, boxMeshes } = createPalletMesh(color, slot)
      group.position.set(rack.x, 0.15, DOCK_Z)
      scene.add(group)
      list.push({
        group,
        skidMaterial,
        boxMaterial,
        boxMeshes,
        state: 'entering',
        life: 1,
        targetPosition: new THREE.Vector3(slot.x, slot.y, slot.z),
      })
    }
  } else if (desiredCount < settledCount) {
    let toRemove = settledCount - desiredCount
    for (let i = list.length - 1; i >= 0 && toRemove > 0; i -= 1) {
      if (list[i].state === 'leaving') continue
      list[i].state = 'leaving'
      list[i].life = 1
      toRemove -= 1
    }
  }
}

// Every lane shows this product's SHARE of its total (record values divided
// by racksSharing, the number of racks that carry this product) — not the
// full total. Summed across a product's lanes, the displayed units always
// add back up to record.warehouse_inventory[index], same as the real stock
// just physically split across racks.
function syncRackPallets(lane, record) {
  const index = lane.productIndex
  const share = lane.racksSharing
  const cartonsOccupied = record.wh_cartons_occupied_per_product[index] / share
  const ratio = cartonsOccupied / (allocatedCartons[index] / share)
  const withinRatio = Math.min(ratio, 1)
  const desiredWithin = Math.round(withinRatio * lane.baseSlots)
  const overflowRatio = Math.min(Math.max(ratio - 1, 0), OVERFLOW_RATIO_CAP)
  const desiredOverflow = Math.round((overflowRatio / OVERFLOW_RATIO_CAP) * OVERFLOW_CAP)

  adjustPalletCount(lane, lane.pallets, lane.slotPositions, desiredWithin, PRODUCT_COLORS[index])
  adjustPalletCount(lane, lane.overflowPallets, lane.overflowPositions, desiredOverflow, OVERSTOCK_COLOR)

  const units = Math.round(record.warehouse_inventory[index] / share)
  const palletsText =
    desiredOverflow > 0
      ? `${desiredWithin}/${lane.baseSlots} pallets · +${desiredOverflow} overflow`
      : `${desiredWithin}/${lane.baseSlots} pallets`
  lane.dimLabel.element.textContent = `${units} units · ${palletsText}`
}

function updatePallets(deltaMs) {
  const dt = deltaMs / 1000
  const lerpAmount = Math.min(dt * PALLET_ENTER_RATE_PER_SEC, 1)

  productRacks.forEach((lane) => {
    ;[...lane.pallets, ...lane.overflowPallets].forEach((pallet) => {
      if (pallet.state === 'entering') {
        pallet.group.position.lerp(pallet.targetPosition, lerpAmount)
        if (pallet.group.position.distanceTo(pallet.targetPosition) < 0.03) {
          pallet.group.position.copy(pallet.targetPosition)
          pallet.state = 'idle'
        }
      } else if (pallet.state === 'leaving') {
        pallet.life -= dt / PALLET_LEAVE_DURATION_SEC
        const opacity = Math.max(pallet.life, 0)
        pallet.boxMaterial.opacity = opacity
        pallet.skidMaterial.opacity = opacity
        pallet.group.position.y -= dt * 0.4
      }
    })

    lane.pallets = lane.pallets.filter((pallet) => {
      if (pallet.state === 'leaving' && pallet.life <= 0) {
        scene.remove(pallet.group)
        disposeGroup(pallet.group)
        return false
      }
      return true
    })
    lane.overflowPallets = lane.overflowPallets.filter((pallet) => {
      if (pallet.state === 'leaving' && pallet.life <= 0) {
        scene.remove(pallet.group)
        disposeGroup(pallet.group)
        return false
      }
      return true
    })
  })
}

function renderLegend(productLabels) {
  legendEl.innerHTML = productLabels
    .map((label, index) => {
      const hex = PRODUCT_COLORS[index].toString(16).padStart(6, '0')
      return `<div><span class="swatch" style="background:#${hex}"></span>${label}</div>`
    })
    .join('')
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight
  camera.updateProjectionMatrix()
  renderer.setSize(window.innerWidth, window.innerHeight)
  labelRenderer.setSize(window.innerWidth, window.innerHeight)
})

// --- WebSocket wiring -------------------------------------------------

const buffer = new RecordBuffer()
const playback = new Playback(buffer)
let productLabels = []
let allocatedCartons = null
let totalDays = null
let holidays = []

connectSimulation({
  url: WS_URL,
  onMetadata: (metadata) => {
    totalDays = metadata.total_days
    allocatedCartons = metadata.allocated_cartons
    productLabels = metadata.product_labels
    holidays = metadata.holidays ?? []

    renderLegend(productLabels)
    buildRoom(metadata.rack_groups, productLabels)

    scrubEl.max = String(totalDays - 1)
    dayInputEl.max = String(totalDays)

    holidayMarksEl.innerHTML = holidays
      .map((holiday) => `<option value="${holiday.day - 1}" label="${holiday.name}"></option>`)
      .join('')
  },
  onRecord: (record) => {
    buffer.push(record)
  },
  onClose: () => {
    console.warn(
      'Simulation stream closed. Reload the page to reconnect and replay the same cached rollout from the start.',
    )
  },
  onError: (event) => {
    console.error('WebSocket error — the simulation stream may be interrupted:', event)
  },
})

// --- Controls + panels, all reading from `playback` -------------------

const playPauseEl = document.querySelector('#playPause')
const speedEl = document.querySelector('#speed')
const scrubEl = document.querySelector('#scrub')
const holidayMarksEl = document.querySelector('#holidayMarks')
const dayInputEl = document.querySelector('#dayInput')
const dayGoEl = document.querySelector('#dayGo')
const autoOrbitEl = document.querySelector('#autoOrbit')
const dayLabelEl = document.querySelector('#dayLabel')
const holidayLabelEl = document.querySelector('#holidayLabel')
const holidayNoteEl = document.querySelector('#holidayNote')
const bannerEl = document.querySelector('#banner')
const tooltipEl = document.querySelector('#tooltip')
const dailyCostEl = document.querySelector('#dailyCost')
const cumulativeCostEl = document.querySelector('#cumulativeCost')
const stockoutEl = document.querySelector('#stockout')
const productPanelEl = document.querySelector('#productPanel')
const chartCanvas = document.querySelector('#chart')
const chartCtx = chartCanvas.getContext('2d')

playPauseEl.addEventListener('click', () => {
  if (playback.playing) {
    playback.pause()
    playPauseEl.textContent = 'Play'
  } else {
    playback.play()
    playPauseEl.textContent = 'Pause'
  }
})

speedEl.addEventListener('change', () => {
  // Local-only: changes how fast `playback` advances through the buffer.
  // Never triggers a new backend request (FR-05).
  playback.setSpeed(parseFloat(speedEl.value))
})

scrubEl.addEventListener('input', () => {
  playback.pause()
  playPauseEl.textContent = 'Play'
  playback.seek(parseInt(scrubEl.value, 10))
})

function jumpToDay() {
  const day = parseInt(dayInputEl.value, 10)
  if (!Number.isFinite(day) || day < 1) return
  playback.pause()
  playPauseEl.textContent = 'Play'
  playback.seek(day - 1)
}

dayGoEl.addEventListener('click', jumpToDay)
dayInputEl.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') jumpToDay()
})

autoOrbitEl.addEventListener('click', () => {
  controls.autoRotate = !controls.autoRotate
  autoOrbitEl.textContent = `Auto-rotate: ${controls.autoRotate ? 'on' : 'off'}`
})

// --- Hover tooltip, raycast against pallet box meshes -------------------

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
let lastRecordForTooltip = null

renderer.domElement.addEventListener('mousemove', (event) => {
  pointer.x = (event.clientX / window.innerWidth) * 2 - 1
  pointer.y = -(event.clientY / window.innerHeight) * 2 + 1

  if (productRacks.length === 0 || !lastRecordForTooltip) {
    tooltipEl.style.display = 'none'
    return
  }

  raycaster.setFromCamera(pointer, camera)
  const boxMeshes = []
  productRacks.forEach((lane) => {
    ;[...lane.pallets, ...lane.overflowPallets].forEach((pallet) => {
      pallet.boxMeshes.forEach((mesh) => {
        mesh.userData.productIndex = lane.productIndex
        boxMeshes.push(mesh)
      })
    })
  })

  const hits = raycaster.intersectObjects(boxMeshes)
  if (hits.length === 0) {
    tooltipEl.style.display = 'none'
    return
  }

  const index = hits[0].object.userData.productIndex
  const units = Math.round(lastRecordForTooltip.warehouse_inventory[index])
  const occupied = lastRecordForTooltip.wh_cartons_occupied_per_product[index]
  const allocated = allocatedCartons[index]
  const fillPct = ((occupied / allocated) * 100).toFixed(0)
  const overstock = lastRecordForTooltip.overstock_units_per_product[index] > 0

  tooltipEl.innerHTML = `
    <strong>${productLabels[index]}</strong><br/>
    ${units} units<br/>
    ${occupied.toFixed(1)} / ${allocated.toFixed(1)} kiện (${fillPct}%)<br/>
    ${overstock ? '<span style="color:#ff6b6b">Overstock</span>' : 'Within budget'}
  `
  tooltipEl.style.display = 'block'
  tooltipEl.style.left = `${event.clientX + 14}px`
  tooltipEl.style.top = `${event.clientY + 14}px`
})

function applyRecord(record) {
  productRacks.forEach((lane) => {
    syncRackPallets(lane, record)
  })
}

function renderProductPanel(record) {
  productPanelEl.innerHTML = productLabels
    .map((label, index) => {
      const colorHex = PRODUCT_COLORS[index].toString(16).padStart(6, '0')
      const units = Math.round(record.warehouse_inventory[index])
      const occupied = record.wh_cartons_occupied_per_product[index].toFixed(1)
      const allocated = allocatedCartons[index].toFixed(1)
      return `<div class="row"><span><span class="swatch" style="background:#${colorHex}"></span>${label}</span><span>${units} units · ${occupied}/${allocated} kiện</span></div>`
    })
    .join('')
}

function currentHoliday(day) {
  return holidays.find((holiday) => Math.abs(day - holiday.day) <= holiday.width)
}

function updateBanner(record) {
  const overstockProducts = productLabels.filter(
    (_, index) => record.overstock_units_per_product[index] > 0,
  )

  if (record.stockout) {
    bannerEl.textContent = '⚠ Stockout today — demand exceeded available warehouse inventory'
    bannerEl.classList.add('stockout')
    bannerEl.style.display = 'block'
  } else if (overstockProducts.length > 0) {
    bannerEl.textContent = `⚠ Overstock: ${overstockProducts.join(', ')} exceeding allocated floor space`
    bannerEl.classList.remove('stockout')
    bannerEl.style.display = 'block'
  } else {
    bannerEl.style.display = 'none'
  }
}

// The one place the scene, scrub bar, and panels all read the same
// resolved record for the current index — per Phase 4's Risk mitigation,
// nothing here reads a second, independently-tracked "current day".
function updateCurrentDay(record, index) {
  console.assert(
    record.day === index + 1,
    `Shared current-day desync: buffer index ${index} does not match record.day ${record.day}`,
  )

  applyRecord(record)
  lastRecordForTooltip = record

  scrubEl.value = String(index)
  dayLabelEl.textContent = `Day ${record.day} / ${totalDays ?? '-'}`
  dailyCostEl.textContent = record.daily_cost.toFixed(2)
  cumulativeCostEl.textContent = record.cumulative_cost.toFixed(2)
  stockoutEl.textContent = record.stockout ? 'yes' : 'no'
  renderProductPanel(record)
  updateBanner(record)

  const holiday = currentHoliday(record.day)
  if (holiday) {
    holidayLabelEl.textContent = holiday.name
    holidayNoteEl.textContent =
      `Peak period: ${holiday.name} (day ${holiday.day - holiday.width}–${holiday.day + holiday.width}) — ` +
      'demand is elevated, watch for stockout risk.'
  } else {
    holidayLabelEl.textContent = ''
    holidayNoteEl.textContent = ''
  }
}

// --- Playback loop, decoupled from network arrival pace ---------------

let lastFrameTime = null

function animate(now) {
  requestAnimationFrame(animate)
  controls.update()

  const deltaMs = lastFrameTime !== null ? now - lastFrameTime : 0
  lastFrameTime = now

  if (deltaMs > 0) {
    playback.tick(deltaMs)
    updatePallets(deltaMs)
  }

  if (productRacks.length > 0) {
    const record = playback.getCurrentRecord()
    if (record) {
      updateCurrentDay(record, playback.currentIndex)
    }
    drawChart(chartCtx, chartCanvas.width, chartCanvas.height, buffer.records, playback.currentIndex, totalDays)
  }

  renderer.render(scene, camera)
  labelRenderer.render(scene, camera)
}

requestAnimationFrame(animate)
