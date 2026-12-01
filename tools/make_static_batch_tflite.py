#!/usr/bin/env python3
"""Make a TFLite model's batch dimension static (batch = 1) for LiteRT.js.

LiteRT.js 2.6 compares the input tensor shape with the model signature exactly,
so a model exported with shape_signature [-1,224,224,3] cannot be run with a
[1,224,224,3] tensor. This clears shape_signature on all tensors, then checks
that outputs are identical to the original on random inputs.

Usage: python make_static_batch_tflite.py in.tflite out.tflite
"""
import sys
import numpy as np

try:
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite import Interpreter
except ImportError:
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.interpreter import Interpreter
import flatbuffers


def patch(data: bytes):
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(data), 0))
    changed = 0
    for sg in model.subgraphs:
        for t in sg.tensors:
            if t.shapeSignature is not None and any(int(d) < 0 for d in t.shapeSignature):
                t.shapeSignature = None
                changed += 1
    b = flatbuffers.Builder(len(data) + 1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output()), changed


def run(blob: bytes, x):
    it = Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(i["index"], x.astype(i["dtype"]))
    it.invoke()
    return it.get_tensor(o["index"]).copy(), i


def main(src, dst):
    original = open(src, "rb").read()
    patched, changed = patch(original)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        _, i = run(original, np.zeros((1, 224, 224, 3), np.float32))
        x = (rng.uniform(0, 255, (1, 224, 224, 3)) if i["dtype"] == np.float32
             else rng.integers(-128, 128, (1, 224, 224, 3)))
        a, _ = run(original, x)
        b, _ = run(patched, x)
        worst = max(worst, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
    if worst != 0.0:
        raise SystemExit(f"Patched model output differs (max abs diff {worst}); not written")
    open(dst, "wb").write(patched)
    print(f"tensors with dynamic dim cleared: {changed}; max abs output diff: {worst}; wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
