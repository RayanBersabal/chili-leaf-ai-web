# Chili Leaf AI (web)

Klasifikasi penyakit daun cabai di browser dengan Vue 3, Vite, dan LiteRT.js. Gambar diproses di perangkat, tanpa unggah ke server.

## Menjalankan

    npm ci
    npm run dev

## Model (6 berkas di `public/models/`)

| Varian | FP32 | QAT INT8 |
|---|---|---|
| Standard | `standard_fp32.tflite` | `standard_qat_int8.tflite` |
| Minimalistic | `minimalistic_fp32.tflite` | `minimalistic_qat_int8.tflite` |
| MobileNetV2 (pembanding) | `mobilenetv2_fp32.tflite` | `mobilenetv2_qat_int8.tflite` |

`manifest.json` memuat ukuran, SHA-256, berkas sumber, serta tipe dan scale/zero-point input dan output tiap model. Dibuat ulang dengan:

    python tools/build_manifest.py public/models

- Semua model memakai input statis `[1,224,224,3]` (LiteRT.js CompiledModel tidak mendukung batch dinamis). Model dengan batch dinamis diubah dengan `tools/make_static_batch_tflite.py in.tflite out.tflite`, yang memeriksa keluarannya identik.
- Model FP32 dikonversi dari `best_fp32.keras` dengan `tools/convert_keras_to_tflite.py`.
- FP32 menerima RGB float32 0..255 (normalisasi ada di dalam model). INT8 menerima RGB yang dinormalkan ke [-1,1] lalu dikuantisasi dengan scale dan zero-point dari manifest, dan keluarannya didekuantisasi.

## Praproses

Gambar di-resize ke 224x224 dengan bilinear half-pixel tanpa antialias (sama dengan `tf.image.resize` saat pelatihan).
