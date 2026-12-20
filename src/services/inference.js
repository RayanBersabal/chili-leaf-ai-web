import { loadLiteRt, loadAndCompile, Tensor } from '@litertjs/core'
import { APP, CLASS_INFO } from '../config/model'

const { inputSize: SIZE, numClasses: NUM_CLASSES } = APP

let labels = null
let manifest = null
let thresholds = {}
let active = null
let initializationPromise = null
let loadChain = Promise.resolve()

async function fetchJson(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Gagal memuat ${url}: HTTP ${response.status}`)
  return response.json()
}

export function initializeInference() {
  if (!initializationPromise) {
    initializationPromise = (async () => {
      await loadLiteRt(APP.wasmUrl)

      const loadedLabels = await fetchJson(APP.labelsUrl)
      if (!Array.isArray(loadedLabels) || loadedLabels.length !== NUM_CLASSES) {
        throw new Error('Expected exactly six class labels')
      }
      if (loadedLabels.some((l) => typeof l !== 'string' || l.startsWith('label_indeks_'))) {
        throw new Error('Class labels are invalid or placeholders')
      }

      const loadedManifest = await fetchJson(APP.manifestUrl)
      if (!Array.isArray(loadedManifest.models) || !loadedManifest.models.length) {
        throw new Error('Manifest model kosong')
      }
      // Threshold per varian dari pilih_threshold.py (data VALIDASI). Berkas opsional:
      // bila tidak ada, threshold tidak aktif dan UI menampilkannya.
      try {
        const t = await fetchJson(APP.thresholdUrl)
        for (const [variant, v] of Object.entries(t.models ?? {})) thresholds[variant] = v.threshold
      } catch {
        thresholds = {}
      }
      labels = loadedLabels
      manifest = loadedManifest.models
      return { labels, models: manifest }
    })().catch((error) => {
      initializationPromise = null
      throw error
    })
  }
  return initializationPromise
}

export function loadModel(id) {
  const run = loadChain.then(async () => {
    await initializeInference()
    if (active?.entry.id === id) return active.entry
    const entry = manifest.find((m) => m.id === id)
    if (!entry) throw new Error(`Model tidak dikenal: ${id}`)

    if (active) {
      active.compiled.delete()
      active = null
    }
    const compiled = await loadAndCompile(APP.modelsBase + entry.file, { accelerator: 'wasm' })
    active = { entry, compiled }
    return entry
  })
  loadChain = run.catch(() => {})
  return run
}

// Same sampling as tf.image.resize(method='bilinear') without antialiasing
// (half-pixel centers), which is what training and every reported evaluation used.
// Canvas drawImage() downscaling filters differently and shifts the probabilities.
function resizeBilinearHalfPixel(rgba, srcW, srcH) {
  const out = new Float32Array(SIZE * SIZE * 3)
  const scaleY = srcH / SIZE
  const scaleX = srcW / SIZE

  const x0s = new Int32Array(SIZE)
  const x1s = new Int32Array(SIZE)
  const xl = new Float32Array(SIZE)
  for (let x = 0; x < SIZE; x++) {
    const inX = (x + 0.5) * scaleX - 0.5
    const f = Math.floor(inX)
    x0s[x] = Math.max(f, 0)
    x1s[x] = Math.min(f + 1, srcW - 1)
    xl[x] = inX - f
  }

  let o = 0
  for (let y = 0; y < SIZE; y++) {
    const inY = (y + 0.5) * scaleY - 0.5
    const fy = Math.floor(inY)
    const y0 = Math.max(fy, 0)
    const y1 = Math.min(fy + 1, srcH - 1)
    const ly = inY - fy
    const row0 = y0 * srcW
    const row1 = y1 * srcW

    for (let x = 0; x < SIZE; x++) {
      const a = (row0 + x0s[x]) * 4
      const b = (row0 + x1s[x]) * 4
      const c = (row1 + x0s[x]) * 4
      const d = (row1 + x1s[x]) * 4
      const lx = xl[x]
      for (let ch = 0; ch < 3; ch++) {
        const top = rgba[a + ch] + (rgba[b + ch] - rgba[a + ch]) * lx
        const bottom = rgba[c + ch] + (rgba[d + ch] - rgba[c + ch]) * lx
        out[o++] = top + (bottom - top) * ly
      }
    }
  }
  return out
}

async function preprocessImage(file) {
  if (!(file instanceof Blob)) throw new TypeError('Expected an image file')

  const bitmap = await createImageBitmap(file)
  try {
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Canvas 2D is unavailable')

    context.drawImage(bitmap, 0, 0)
    const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height)

    // Input stays RGB float32 in 0..255; normalization is inside the TFLite model.
    return resizeBilinearHalfPixel(data, bitmap.width, bitmap.height)
  } finally {
    bitmap.close()
  }
}

export function className(label) {
  return CLASS_INFO[label]?.id ?? label.replaceAll('_', ' ')
}

// Pembulatan ke bilangan bulat terdekat, seri ke genap (sama dengan numpy.round dan Math.rint).
function rintHalfEven(v) {
  const f = Math.floor(v)
  const d = v - f
  if (d > 0.5) return f + 1
  if (d < 0.5) return f
  return f % 2 === 0 ? f : f + 1
}

// Kuantisasi dengan aritmetika float32 seperti di PC (NumPy float32) dan Android (Kotlin Float):
// q = rint((x / 127,5 - 1) / scale + zeroPoint), lalu clip [-128, 127].
// Math.fround membulatkan setiap langkah ke float32 sehingga byte masukan sama di ketiga platform.
function quantizeInput(data, { scale, zeroPoint }) {
  const s = Math.fround(scale)
  const zp = Math.fround(zeroPoint)
  const c = Math.fround(127.5)
  const out = new Int8Array(data.length)
  for (let i = 0; i < data.length; i++) {
    const n = Math.fround(Math.fround(data[i] / c) - 1)
    const q = rintHalfEven(Math.fround(Math.fround(n / s) + zp))
    out[i] = q < -128 ? -128 : q > 127 ? 127 : q
  }
  return out
}

function dequantizeOutput(raw, { scale, zeroPoint }) {
  return Array.from(raw, (v) => (v - zeroPoint) * scale)
}

export async function predictImage(file, id) {
  const entry = await loadModel(id)
  const compiled = active.compiled
  const isInt8 = entry.input.dtype === 'int8'

  const t0 = performance.now()
  const resized = await preprocessImage(file)
  const preprocessMs = performance.now() - t0

  const inputData = isInt8 ? quantizeInput(resized, entry.input) : resized
  const inputTensor = new Tensor(inputData, [1, SIZE, SIZE, 3])
  let outputs = []

  try {
    const t1 = performance.now()
    outputs = await compiled.run([inputTensor])
    if (!outputs.length) throw new Error('Model returned no output tensors')

    const rawOutput = await outputs[0].data()
    const probabilities =
      entry.output.dtype === 'int8'
        ? dequantizeOutput(rawOutput, entry.output)
        : Array.from(rawOutput)
    const inferenceMs = performance.now() - t1

    if (probabilities.length !== NUM_CLASSES || probabilities.some((v) => !Number.isFinite(v))) {
      throw new Error('Unexpected model output')
    }
    const sum = probabilities.reduce((s, v) => s + v, 0)
    const tolerance = isInt8 ? 0.05 : 0.01
    if (Math.abs(sum - 1) > tolerance || probabilities.some((v) => v < -0.001 || v > 1.001)) {
      throw new Error('Output is not a valid six-class probability vector')
    }

    const classes = probabilities
      .map((confidence, index) => ({
        index,
        label: labels[index],
        name: className(labels[index]),
        tone: CLASS_INFO[labels[index]]?.tone ?? 'disease',
        confidence,
      }))
      .sort((a, b) => b.confidence - a.confidence)

    // Threshold hanya untuk QAT INT8, karena dipilih dari keluaran model QAT.
    const threshold = entry.precision === 'qat_int8' ? thresholds[entry.variant] ?? null : null
    return {
      threshold,
      confident: threshold === null || classes[0].confidence >= threshold,
      prediction: classes[0],
      classes,
      probabilities,
      preprocessMs,
      inferenceMs,
      model: `${entry.variantName} ${entry.precisionName}`,
      modelId: entry.id,
    }
  } finally {
    inputTensor.delete()
    for (const output of outputs) output.delete()
  }
}

// ---------------- Uji TEST 810 citra (berkas dari android_kode_skripsi.py test-android) ----------------
// Masukan: test_manifest.json + test_inputs.bin (RGB float32 little-endian 224x224, hasil tf.image.resize).
// Waktu yang dicatat sama cakupannya dengan Android: kuantisasi masukan -> run -> baca & dekuantisasi keluaran.
const median = (a) => {
  const s = [...a].sort((x, y) => x - y)
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2
}

export async function runTestSet(manifestFile, binFile, modelIds, onProgress = () => {}) {
  await initializeInference()
  const meta = JSON.parse(await manifestFile.text())
  if (meta.format !== 'rgb_float32_le_224_v1') throw new Error('Format test_manifest.json tidak dikenal')
  const samples = meta.samples
  const B = meta.bytes_per_image
  if (samples.length !== 810 || B !== SIZE * SIZE * 3 * 4) throw new Error('Isi test_manifest.json tidak sesuai')
  if (binFile.size !== samples.length * B) throw new Error(`Ukuran test_inputs.bin salah: ${binFile.size} byte`)

  const ua = navigator.userAgent.replaceAll('"', "'")
  const header = ['model_id', 'sha256', 'true_label', 'predicted_label', 'correct', 'confidence',
    'quant_ms', 'invoke_ms', 'total_ms', ...labels.map((l) => `prob_${l}`), 'user_agent']
  const rows = [header.join(',')]
  const summary = []

  for (const id of modelIds) {
    const entry = await loadModel(id)
    const compiled = active.compiled
    const isInt8 = entry.input.dtype === 'int8'
    const readImage = async (j) => new Float32Array(await binFile.slice(j * B, (j + 1) * B).arrayBuffer())

    const once = async (rgb) => {
      const t0 = performance.now()
      const input = isInt8 ? quantizeInput(rgb, entry.input) : rgb
      const t1 = performance.now()
      const tensor = new Tensor(input, [1, SIZE, SIZE, 3])
      let outs = []
      try {
        outs = await compiled.run([tensor])
        const raw = await outs[0].data()
        const probs = entry.output.dtype === 'int8' ? dequantizeOutput(raw, entry.output) : Array.from(raw)
        const t2 = performance.now()
        return { probs, quantMs: t1 - t0, invokeMs: t2 - t1, totalMs: t2 - t0 }
      } finally {
        tensor.delete()
        for (const o of outs) o.delete()
      }
    }

    const first = await readImage(0)
    for (let w = 0; w < 3; w++) await once(first) // pemanasan, tidak dicatat

    let correct = 0
    const totals = [], invokes = [], quants = []
    for (let j = 0; j < samples.length; j++) {
      const r = await once(j === 0 ? first : await readImage(j))
      const best = r.probs.indexOf(Math.max(...r.probs))
      const ok = labels[best] === samples[j].label
      if (ok) correct++
      totals.push(r.totalMs); invokes.push(r.invokeMs); quants.push(r.quantMs)
      rows.push([id, samples[j].sha256, samples[j].label, labels[best], ok ? 1 : 0, r.probs[best].toFixed(8),
        r.quantMs.toFixed(3), r.invokeMs.toFixed(3), r.totalMs.toFixed(3), ...r.probs.map((v) => v.toFixed(8)),
        `"${ua}"`].join(','))
      if ((j + 1) % 25 === 0 || j === samples.length - 1) onProgress(`${id}: ${j + 1}/810, benar ${correct}`)
    }
    summary.push(`${id}: ${correct}/810 benar, median kuantisasi ${median(quants).toFixed(3)} ms, ` +
      `median inferensi ${median(invokes).toFixed(3)} ms, median total ${median(totals).toFixed(3)} ms`)
    onProgress(summary.join('\n'))
  }
  return { csv: rows.join('\n') + '\n', summary }
}
