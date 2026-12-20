<script setup>
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { initializeInference, loadModel, predictImage, runTestSet } from './services/inference'
import { APP, CLASS_INFO } from './config/model'

const ACCEPT = 'image/png,image/jpeg,image/webp'

const status = ref('loading')
const models = ref([])
const variantId = ref('')
const precisionId = ref('')
let currentFile = null
const busy = ref(false)
const dragging = ref(false)
const result = ref(null)
const error = ref('')
const previewUrl = ref('')

const ready = computed(() => status.value === 'ready')
// Threshold per varian (threshold.json, dipilih pada data validation) hanya untuk QAT INT8.
const lowConfidence = computed(() => result.value && !result.value.confident)

const modelId = computed(() => `${variantId.value}_${precisionId.value}`)
const variants = computed(() => {
  const seen = new Map()
  for (const m of models.value) if (!seen.has(m.variant)) seen.set(m.variant, m.variantName)
  return [...seen].map(([id, name]) => ({ id, name }))
})
const precisions = computed(() => {
  const seen = new Map()
  for (const m of models.value) if (!seen.has(m.precision)) seen.set(m.precision, m.precisionName)
  return [...seen].map(([id, name]) => ({ id, name }))
})
const activeEntry = computed(() => models.value.find((m) => m.id === modelId.value))
const sizeLabel = computed(() =>
  activeEntry.value ? `${(activeEntry.value.bytes / 1048576).toFixed(2)} MiB` : ''
)

async function activate() {
  status.value = 'loading'
  error.value = ''
  try {
    await loadModel(modelId.value)
    status.value = 'ready'
  } catch (err) {
    status.value = 'failed'
    error.value = err.message
  }
}

onMounted(async () => {
  try {
    const init = await initializeInference()
    models.value = init.models
    const start = init.models.find((m) => m.id === APP.defaultModelId) ?? init.models[0]
    variantId.value = start.variant
    precisionId.value = start.precision
    await activate()
    if (status.value === 'ready') await rerunCurrent()
  } catch (err) {
    status.value = 'failed'
    error.value = err.message
  }
})

async function choose(kind, value) {
  if (busy.value || status.value === 'loading') return
  const nextVariant = kind === 'variant' ? value : variantId.value
  const nextPrecision = kind === 'precision' ? value : precisionId.value
  if (!models.value.some((m) => m.id === `${nextVariant}_${nextPrecision}`)) return
  variantId.value = nextVariant
  precisionId.value = nextPrecision
  await activate()
  if (status.value === 'ready') await rerunCurrent()
}

async function rerunCurrent() {
  if (currentFile) await analyze(currentFile, true)
}

onBeforeUnmount(() => revokePreview())

function revokePreview() {
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = ''
}

async function analyze(file, keepPreview = false) {
  if (!file || busy.value || !ready.value) return
  if (!ACCEPT.split(',').includes(file.type)) {
    error.value = 'Format gambar tidak didukung. Gunakan JPEG, PNG, atau WebP.'
    return
  }

  error.value = ''
  result.value = null
  if (!keepPreview) {
    revokePreview()
    previewUrl.value = URL.createObjectURL(file)
  }
  currentFile = file
  busy.value = true

  try {
    result.value = await predictImage(file, modelId.value)
  } catch (err) {
    error.value = err.message
  } finally {
    busy.value = false
  }
}

function onPick(event) {
  analyze(event.target.files?.[0])
  event.target.value = ''
}

function onDrop(event) {
  dragging.value = false
  analyze(event.dataTransfer?.files?.[0])
}

const pct = (v) => `${(v * 100).toFixed(1)}%`

// ---- Uji TEST 810 citra (test_manifest.json + test_inputs.bin dari folder test_android)
const testFiles = ref([])
const testScope = ref('active')
const testLog = ref('')
const testUrl = ref('')
const testRunning = ref(false)
function onTestPick(event) {
  testFiles.value = [...(event.target.files ?? [])]
}
async function runTest() {
  const manifestFile = testFiles.value.find((f) => f.name === 'test_manifest.json')
  const binFile = testFiles.value.find((f) => f.name === 'test_inputs.bin')
  if (!manifestFile || !binFile) {
    testLog.value = 'Pilih dua berkas sekaligus: test_manifest.json dan test_inputs.bin'
    return
  }
  const ids = testScope.value === 'all' ? models.value.map((m) => m.id) : [modelId.value]
  testRunning.value = true
  busy.value = true
  if (testUrl.value) URL.revokeObjectURL(testUrl.value)
  testUrl.value = ''
  try {
    const { csv } = await runTestSet(manifestFile, binFile, ids, (msg) => (testLog.value = msg))
    testUrl.value = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
  } catch (err) {
    testLog.value = 'TEST gagal: ' + err.message
  } finally {
    await loadModel(modelId.value).catch(() => {})
    testRunning.value = false
    busy.value = false
  }
}
</script>

<template>
  <main class="page">
    <header class="head">
      <img class="logo" src="/favicon.svg" alt="" />
      <div>
        <h1>Chili Leaf AI</h1>
        <p class="sub">Klasifikasi kondisi daun cabai di perangkat ini</p>
      </div>
      <span class="chip" :class="status" data-testid="status">
        <template v-if="status === 'loading'">Memuat model…</template>
        <template v-else-if="status === 'ready'">Model siap</template>
        <template v-else>Model gagal dimuat</template>
      </span>
    </header>

    <section class="picker" aria-label="Pilihan model">
      <div class="seg" role="radiogroup" aria-label="Varian model">
        <button
          v-for="v in variants"
          :key="v.id"
          type="button"
          role="radio"
          :aria-checked="v.id === variantId"
          :class="{ on: v.id === variantId }"
          :disabled="busy || status === 'loading'"
          :data-testid="`variant-${v.id}`"
          @click="choose('variant', v.id)"
        >
          {{ v.name.replace('MobileNetV3-Small ', '').replace(' (pembanding)', '') }}
        </button>
      </div>
      <div class="seg" role="radiogroup" aria-label="Presisi model">
        <button
          v-for="p in precisions"
          :key="p.id"
          type="button"
          role="radio"
          :aria-checked="p.id === precisionId"
          :class="{ on: p.id === precisionId }"
          :disabled="busy || status === 'loading'"
          :data-testid="`precision-${p.id}`"
          @click="choose('precision', p.id)"
        >
          {{ p.name }}
        </button>
      </div>
      <p v-if="activeEntry" class="size">{{ activeEntry.variantName }} · {{ activeEntry.precisionName }} · {{ sizeLabel }}</p>
    </section>

    <div class="workspace">
    <section
      class="drop"
      :class="{ over: dragging, disabled: !ready || busy }"
      @dragover.prevent="dragging = true"
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDrop"
    >
      <div class="photo">
      <img v-if="previewUrl" :src="previewUrl" alt="Pratinjau daun" class="preview" />
      <div class="hint" v-else>
        <svg width="52" height="52" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M5 15V9a4 4 0 0 1 4-4h6m18 0h6a4 4 0 0 1 4 4v6m0 18v6a4 4 0 0 1-4 4h-6m-18 0H9a4 4 0 0 1-4-4v-6"/>
          <path d="M16 32C8 17 27 16 35 12Q37 38 16 32L28 21M16 32l-4 4"/>
        </svg>
        <strong>Tarik foto daun ke sini</strong>
        <span>JPG, PNG, atau WebP</span>
      </div>
      </div>

      <div class="actions">
        <label class="btn" :class="{ off: !ready || busy }">
          <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="1.5"/><path d="M3 17l5-4 4 3 4-5 5 5"/></svg>
          Pilih foto
          <input
            type="file"
            :accept="ACCEPT"
            :disabled="!ready || busy"
            data-testid="file"
            @change="onPick"
          />
        </label>
        <label class="btn ghost" :class="{ off: !ready || busy }">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7h4l2-3h6l2 3h4a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1Z"/><circle cx="12" cy="13" r="4"/></svg>
          Kamera
          <input
            type="file"
            :accept="ACCEPT"
            capture="environment"
            :disabled="!ready || busy"
            @change="onPick"
          />
        </label>
      </div>
    </section>

    <section class="result" aria-live="polite" :data-testid="result && ready ? 'result' : 'placeholder'">
      <div class="top" :class="result && ready ? result.prediction.tone : ''">
        <span class="label">Hasil klasifikasi</span>
        <p v-if="error" class="error" role="alert" data-testid="error">{{ error }}</p>
        <h2 v-else-if="busy">Menganalisis foto…</h2>
        <h2 v-else-if="!ready">Memuat model…</h2>
        <template v-else-if="result">
          <div class="summary"><h2>{{ lowConfidence ? 'Tidak yakin' : result.prediction.name }}</h2><strong>{{ pct(result.prediction.confidence) }}</strong></div>
          <p v-if="lowConfidence" class="warn">Skor di bawah threshold {{ pct(result.threshold) }}. Dugaan terdekat: {{ result.prediction.name }}. Ambil foto ulang dengan satu daun, fokus, dan cahaya cukup.</p>
        </template>
        <h2 v-else class="empty">Menunggu foto daun</h2>
      </div>
      <ul class="bars">
        <li v-for="item in (result && ready ? result.classes : Object.values(CLASS_INFO).map(c => ({name:c.id})))" :key="item.name">
          <span class="name">{{ item.name }}</span>
          <span class="track">
            <span v-if="result && ready" class="fill" :class="item.tone" :style="{ width: pct(item.confidence) }" />
          </span>
          <span class="val">{{ result && ready ? pct(item.confidence) : '—' }}</span>
        </li>
      </ul>
      <div class="meta">
        <span>Praproses <b>{{ result && ready ? result.preprocessMs.toFixed(0) + ' ms' : '—' }}</b></span>
        <span>Inferensi <b>{{ result && ready ? result.inferenceMs.toFixed(1) + ' ms' : '—' }}</b></span>
        <span v-if="result && ready && result.threshold !== null">Threshold <b>{{ pct(result.threshold) }}</b></span>
      </div>
    </section>
    </div>

    <details class="result test">
      <summary class="label">Uji TEST (810 citra)</summary>
      <p class="size">Pilih <b>test_manifest.json</b> dan <b>test_inputs.bin</b> sekaligus dari folder test_android.</p>
      <input type="file" multiple accept=".json,.bin" :disabled="testRunning" @change="onTestPick" />
      <select v-model="testScope" :disabled="testRunning">
        <option value="active">Model aktif saja</option>
        <option value="all">Semua model</option>
      </select>
      <button type="button" class="btn" :disabled="testRunning || !ready" @click="runTest">Jalankan TEST</button>
      <pre v-if="testLog" class="size">{{ testLog }}</pre>
      <a v-if="testUrl" :href="testUrl" download="chileaf_web_test.csv" class="btn">Unduh CSV</a>
    </details>

    <footer class="foot">
      <span>Foto diproses secara lokal di perangkat ini.</span>
      <span>Prediksi model tidak menggantikan diagnosis ahli.</span>
    </footer>
  </main>
</template>
