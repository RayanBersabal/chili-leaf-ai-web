"""Convert tf_keras 2.14 `.keras` files to a TFLite FP32 model with a fixed batch of 1.

Keras 3 / newer tf_keras cannot read the nested-model weight layout of these files,
so the architecture is rebuilt from config.json and weights are filled from the h5 file
by layer class and creation order. Every tensor shape is checked.

Usage: TF_USE_LEGACY_KERAS=1 python convert_keras_to_tflite.py model.keras out.tflite
"""
import json, os, sys, tempfile, zipfile
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import h5py
import tensorflow as tf
import tf_keras as keras

CLASSES = {"Conv2D": "conv2d", "DepthwiseConv2D": "depthwise_conv2d",
           "BatchNormalization": "batch_normalization", "Dense": "dense"}


def read_groups(h5):
    found = {}
    def visit(name, obj):
        if isinstance(obj, h5py.Group) and "vars" in obj and len(obj["vars"]) > 0:
            key = ("\\" + name).replace("\\_layer_checkpoint_dependencies\\", "/").lstrip("/")
            found[key] = [obj["vars"][str(i)][()] for i in range(len(obj["vars"]))]
    h5.visititems(visit)
    return found


def build_and_fill(keras_file):
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(keras_file) as z:
            z.extractall(tmp)
        config = json.load(open(os.path.join(tmp, "config.json")))
        model = keras.Model.from_config(config["config"])
        groups = read_groups(h5py.File(os.path.join(tmp, "model.weights.h5"), "r"))

    filled = 0
    def assign(m, prefix):
        nonlocal filled
        counts = {}
        for layer in m.layers:
            if isinstance(layer, keras.Model):
                assign(layer, prefix + ("/" if prefix else "") + "functional")
                continue
            base = CLASSES.get(type(layer).__name__)
            if base is None:
                if layer.weights:
                    raise ValueError(f"Unhandled weighted layer {layer.name}")
                continue
            i = counts.get(base, 0)
            counts[base] = i + 1
            key = prefix + ("/" if prefix else "") + (base if i == 0 else f"{base}_{i}")
            arrays = groups[key]
            if [tuple(a.shape) for a in arrays] != [tuple(w.shape) for w in layer.weights]:
                raise ValueError(f"Shape mismatch for {layer.name} <- {key}")
            layer.set_weights(arrays)
            filled += 1
    assign(model, "")
    print("layers filled:", filled)
    return model


def main(src, dst):
    model = build_and_fill(src)
    fn = tf.function(lambda x: model(x, training=False),
                     input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32)])
    converter = tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()], model)
    open(dst, "wb").write(converter.convert())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
