export const APP = {
  manifestUrl: '/models/manifest.json',
  modelsBase: '/models/',
  labelsUrl: '/models/labels.json',
  wasmUrl: '/wasm/',
  defaultModelId: 'standard_qat_int8',
  thresholdUrl: '/models/threshold.json',
  inputSize: 224,
  numClasses: 6,
}

export const CLASS_INFO = {
  Bacterial_Spot: { id: 'Bercak Bakteri', tone: 'disease' },
  Cercospora_Leaf_Spot: { id: 'Bercak Daun Cercospora', tone: 'disease' },
  Curl_Virus: { id: 'Virus Keriting', tone: 'disease' },
  Healthy_Leaf: { id: 'Daun Sehat', tone: 'healthy' },
  Nutrition_Deficiency: { id: 'Kekurangan Nutrisi', tone: 'nutrition' },
  Powdery_Mildew: { id: 'Embun Tepung', tone: 'disease' },
}

export const LOW_CONFIDENCE = 0.6
