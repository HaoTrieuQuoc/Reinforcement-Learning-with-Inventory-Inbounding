import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { PRODUCTS } from './mockData.js'

const RACK_MAX_HEIGHT = 4
const RACK_WIDTH = 1.2
const RACK_DEPTH = 1.2
const RACK_SPACING = 2.5

const container = document.querySelector('#app')

const scene = new THREE.Scene()
scene.background = new THREE.Color(0x101418)

const camera = new THREE.PerspectiveCamera(
  50,
  window.innerWidth / window.innerHeight,
  0.1,
  100,
)
camera.position.set(6, 6, 10)

const renderer = new THREE.WebGLRenderer({ antialias: true })
renderer.setSize(window.innerWidth, window.innerHeight)
renderer.setPixelRatio(window.devicePixelRatio)
container.appendChild(renderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)
controls.target.set(0, RACK_MAX_HEIGHT / 4, 0)
controls.enableDamping = true

scene.add(new THREE.AmbientLight(0xffffff, 0.6))
const directional = new THREE.DirectionalLight(0xffffff, 0.8)
directional.position.set(5, 10, 5)
scene.add(directional)

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(20, 20),
  new THREE.MeshStandardMaterial({ color: 0x22282f }),
)
floor.rotation.x = -Math.PI / 2
scene.add(floor)

const totalWidth = (PRODUCTS.length - 1) * RACK_SPACING
const rackMeshes = PRODUCTS.map((product, index) => {
  const x = index * RACK_SPACING - totalWidth / 2

  const envelope = new THREE.Mesh(
    new THREE.BoxGeometry(RACK_WIDTH, RACK_MAX_HEIGHT, RACK_DEPTH),
    new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.25 }),
  )
  envelope.position.set(x, RACK_MAX_HEIGHT / 2, 0)
  scene.add(envelope)

  const fill = new THREE.Mesh(
    new THREE.BoxGeometry(RACK_WIDTH * 0.9, 1, RACK_DEPTH * 0.9),
    new THREE.MeshStandardMaterial({ color: product.color }),
  )
  fill.position.x = x
  scene.add(fill)

  return { fill, x }
})

function applyFillHeight({ fill, x }, fillFraction) {
  const height = Math.max(fillFraction, 0.02) * RACK_MAX_HEIGHT
  fill.scale.y = height
  fill.position.y = height / 2
  fill.position.x = x
}

PRODUCTS.forEach((product, index) => applyFillHeight(rackMeshes[index], product.fill))

const legend = document.querySelector('#legend')
legend.innerHTML = PRODUCTS.map(
  (product) =>
    `<div><span class="swatch" style="background:#${product.color.toString(16).padStart(6, '0')}"></span>${product.label}</div>`,
).join('')

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight
  camera.updateProjectionMatrix()
  renderer.setSize(window.innerWidth, window.innerHeight)
})

function animate() {
  requestAnimationFrame(animate)
  controls.update()
  renderer.render(scene, camera)
}

animate()
