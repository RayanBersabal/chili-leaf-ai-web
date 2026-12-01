<script setup>
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { initializeInference, loadModel, predictImage } from './services/inference'
import { APP, LOW_CONFIDENCE } from './config/model'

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
const lowConfidence = computed(
  () => result.value && result.value.prediction.confidence < LOW_CONFIDENCE
)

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
</script>

<template>
  <main class="page">
    <header class="head">
      <div>
        <h1>Chili Leaf AI</h1>
        <p class="sub">Deteksi penyakit daun cabai langsung di browser</p>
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

    <section
      class="drop"
      :class="{ over: dragging, disabled: !ready || busy }"
      @dragover.prevent="dragging = true"
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDrop"
    >
      <img v-if="previewUrl" :src="previewUrl" alt="Pratinjau daun" class="preview" />
      <p v-else class="hint">Tarik foto daun ke sini, atau pilih dari tombol di bawah.</p>

      <div class="actions">
        <label class="btn" :class="{ off: !ready || busy }">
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
          Ambil dengan kamera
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

    <p v-if="busy" class="note" role="status">Menganalisis gambar…</p>
    <p v-if="error" class="error" role="alert" data-testid="error">{{ error }}</p>

    <section v-if="result" class="result" data-testid="result">
      <div class="top" :class="result.prediction.tone">
        <span class="label">Prediksi</span>
        <h2>{{ result.prediction.name }}</h2>
        <p class="conf">Keyakinan {{ pct(result.prediction.confidence) }}</p>
        <p v-if="lowConfidence" class="warn">
          Keyakinan rendah. Coba foto yang lebih dekat, terang, dan fokus pada satu daun.
        </p>
      </div>

      <ul class="bars">
        <li v-for="item in result.classes" :key="item.index">
          <span class="name">{{ item.name }}</span>
          <span class="track">
            <span class="fill" :class="item.tone" :style="{ width: pct(item.confidence) }" />
          </span>
          <span class="val">{{ pct(item.confidence) }}</span>
        </li>
      </ul>

      <p class="meta">
        {{ result.model }} · praproses {{ result.preprocessMs.toFixed(0) }} ms ·
        inferensi {{ result.inferenceMs.toFixed(1) }} ms
      </p>
    </section>

    <footer class="foot">
      <p>
        Hasil adalah prediksi model, bukan diagnosis. Gambar diproses di perangkat ini dan tidak
        diunggah ke server.
      </p>
      <p>
        Accuracy pada foto lapangan di luar data latih jauh lebih rendah daripada pada data uji
        internal, jadi hasilnya perlu dicek ulang.
      </p>
    </footer>
  </main>
</template>
