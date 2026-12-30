import io
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

# ---------------- Settings ----------------
MODEL_PATH = "models/gs_mnv2_160_f32.lite"  # FP32 ground-station model
NUM_THREADS = 4
LABELS = ["background", "parakeet", "robot"]
PORT = 5000
RESAMPLE = Image.Resampling.BOX  # same as bench_device.py
# ------------------------------------------


def load_model(model_path):
    """Create the interpreter once."""
    interpreter = Interpreter(model_path=model_path, num_threads=NUM_THREADS)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def classify(img_source, interpreter, input_details, output_details):
    """Same steps as bench_device.py. img_source can be a path or a
    file-like object (BytesIO). Returns (predicted index, confidence, infer_ms)."""
    # Load image
    img = Image.open(img_source).convert("RGB")

    # Preprocess based on input dtype
    img = img.resize((input_details[0]["shape"][1],
                      input_details[0]["shape"][2]), resample=RESAMPLE)
    input_dtype = input_details[0]["dtype"]

    if input_dtype == np.uint8:
        input_data = np.expand_dims(np.array(img), axis=0)
    elif input_dtype == np.int8:
        scale, zero_point = input_details[0]["quantization"]
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = (img_array / scale + zero_point).clip(-128, 127).astype(np.int8)
        input_data = np.expand_dims(img_array, axis=0)
    else:  # float32
        input_data = np.expand_dims(np.array(img, dtype=np.float32), axis=0) / 255.0

    # Inference (model-only time)
    start = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    infer_ms = (time.perf_counter() - start) * 1000

    # Handle output
    predictions = interpreter.get_tensor(output_details[0]["index"])[0]
    if output_details[0]["dtype"] in [np.int8, np.uint8]:
        scale, zero_point = output_details[0]["quantization"]
        predictions = (predictions.astype(np.float32) - zero_point) * scale

    pred = int(np.argmax(predictions))
    return pred, float(predictions[pred]), infer_ms


# ---------- Startup (runs once) ----------
interpreter, input_details, output_details = load_model(MODEL_PATH)
MODEL_NAME = Path(MODEL_PATH).name

# Warm-up on a black JPEG so the first real request isn't slow
dummy = io.BytesIO()
Image.new("RGB", (160, 160)).save(dummy, format="JPEG")
dummy.seek(0)
classify(dummy, interpreter, input_details, output_details)
print("Model loaded and warmed up: {}".format(MODEL_NAME))

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.route("/classify", methods=["POST"])
def classify_route():
    if not request.data:
        return jsonify({"error": "empty body, send raw JPEG bytes"}), 400

    start = time.perf_counter()
    try:
        pred, conf, infer_ms = classify(io.BytesIO(request.data), interpreter,
                                        input_details, output_details)
    except Exception as e:
        return jsonify({"error": "could not classify image: {}".format(e)}), 400
    label = LABELS[pred]
    total_ms = (time.perf_counter() - start) * 1000

    return jsonify({
        "label": label,
        "confidence": round(conf, 4),
        "server_infer_ms": round(infer_ms, 3),
        "server_total_ms": round(total_ms, 3),
    })


if __name__ == "__main__":
    # threaded=False: one request at a time, because the interpreter is shared
    app.run(host="0.0.0.0", port=PORT, threaded=False)
