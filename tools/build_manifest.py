import hashlib, json, sys
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter

root = Path(sys.argv[1] if len(sys.argv) > 1 else "public/models")
VARIANTS = [("standard", "MobileNetV3-Small Standard"),
            ("minimalistic", "MobileNetV3-Small Minimalistic"),
            ("mobilenetv2", "MobileNetV2 (pembanding)")]
PRECISIONS = [("fp32", "FP32"), ("qat_int8", "QAT INT8")]

sources = json.loads((Path(__file__).parent / "sources.json").read_text()) if (Path(__file__).parent / "sources.json").exists() else {}
models = []
for vid, vname in VARIANTS:
    for pid, pname in PRECISIONS:
        path = root / f"{vid}_{pid}.tflite"
        it = Interpreter(model_path=str(path))
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        # shape reports 1 even for a dynamic batch; shape_signature shows the -1 that LiteRT.js rejects.
        if list(i["shape_signature"]) != [1, 224, 224, 3] or list(o["shape_signature"]) != [1, 6]:
            raise SystemExit(f"{path.name}: input {list(i['shape_signature'])}, output {list(o['shape_signature'])}; "
                             "run tools/make_static_batch_tflite.py first")
        data = path.read_bytes()
        models.append({
            "id": f"{vid}_{pid}",
            "variant": vid,
            "variantName": vname,
            "precision": pid,
            "precisionName": pname,
            "file": path.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "source": sources.get(path.name),
            "input": {"dtype": str(i["dtype"].__name__), "scale": float(i["quantization"][0]), "zeroPoint": int(i["quantization"][1])},
            "output": {"dtype": str(o["dtype"].__name__), "scale": float(o["quantization"][0]), "zeroPoint": int(o["quantization"][1])},
        })
(root / "manifest.json").write_text(json.dumps({"models": models}, indent=2), encoding="utf-8")
print(json.dumps(models, indent=1)[:1500])
