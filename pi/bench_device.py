import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

# ---------------- Settings ----------------
N_WARMUP = 10
N_RUNS = 100
NUM_THREADS = 4
RESAMPLE = Image.Resampling.BOX  
MODELS = sorted(str(p) for p in Path("models").iterdir()
                if p.suffix in (".lite", ".tflite"))  # the 4 model files
LABELS = ["background", "parakeet", "robot"]
DATA_DIR = "data"
RESULTS_DIR = Path("results")
# ------------------------------------------


def load_model(model_path):
    """Create the interpreter once per model."""
    interpreter = Interpreter(model_path=model_path, num_threads=NUM_THREADS)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def classify(img_path, interpreter, input_details, output_details):
    """Same steps as image_classification(), without printing.
    Returns (predicted index, confidence, infer_ms)."""
    # Load image
    img = Image.open(img_path).convert("RGB")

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


def stats(x):
    return np.mean(x), np.median(x), np.percentile(x, 95)


# Read the test set from info.labels
with open(Path(DATA_DIR) / "info.labels") as f:
    info = json.load(f)

test_set = [(str(Path(DATA_DIR) / e["path"]), e["label"]["label"])
            for e in info["files"] if e["category"] == "testing"]
print("Test images: {}".format(len(test_set)))
print("Models: {}".format(MODELS))

RESULTS_DIR.mkdir(exist_ok=True)
acc_file = open(RESULTS_DIR / "accuracy.csv", "w", newline="")
lat_file = open(RESULTS_DIR / "latency_device.csv", "w", newline="")
acc_writer = csv.writer(acc_file)
lat_writer = csv.writer(lat_file)
acc_writer.writerow(["model", "image", "true_label", "pred_label",
                     "confidence", "correct"])
lat_writer.writerow(["model", "run", "infer_ms", "e2e_ms"])

summary = {}

for model_path in MODELS:
    model_name = Path(model_path).name
    interpreter, input_details, output_details = load_model(model_path)

    # ---------- Part A: accuracy ----------
    n_correct = 0
    for img_path, true_label in test_set:
        pred, conf, _ = classify(img_path, interpreter,
                                 input_details, output_details)
        pred_label = LABELS[pred]
        correct = int(pred_label == true_label)
        n_correct += correct
        acc_writer.writerow([model_name, Path(img_path).name, true_label,
                             pred_label, "{:.4f}".format(conf), correct])
    accuracy = 100 * n_correct / len(test_set)

    # ---------- Part B: latency ----------
    # Warm-up (not recorded)
    for i in range(N_WARMUP):
        img_path, _ = test_set[i % len(test_set)]
        classify(img_path, interpreter, input_details, output_details)

    # Timed runs (no printing in here)
    infer_times = []
    e2e_times = []
    for run in range(N_RUNS):
        img_path, _ = test_set[run % len(test_set)]
        start = time.perf_counter()
        pred, conf, infer_ms = classify(img_path, interpreter,
                                        input_details, output_details)
        pred_label = LABELS[pred]
        e2e_ms = (time.perf_counter() - start) * 1000
        infer_times.append(infer_ms)
        e2e_times.append(e2e_ms)

    for run in range(N_RUNS):
        lat_writer.writerow([model_name, run + 1,
                             "{:.3f}".format(infer_times[run]),
                             "{:.3f}".format(e2e_times[run])])

    summary[model_name] = (accuracy, stats(infer_times), stats(e2e_times))

acc_file.close()
lat_file.close()

# ---------- Summary ----------
print("\n{:30} {:>7} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8}".format(
    "model", "acc %", "inf mean", "inf med", "inf p95",
    "e2e mean", "e2e med", "e2e p95"))
for model_name, (acc, inf, e2e) in summary.items():
    print("{:30} {:7.1f} | {:8.2f} {:8.2f} {:8.2f} | {:8.2f} {:8.2f} {:8.2f}".format(
        model_name, acc, *inf, *e2e))
print("\nTimes in ms. Results saved to {}/".format(RESULTS_DIR))
