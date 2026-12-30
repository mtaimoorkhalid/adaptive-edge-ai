import os, json, time, csv, random, urllib.request
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

SERVER = os.environ.get("SERVER", "http://localhost:5000")
DATA_DIR = os.environ.get("DATA_DIR", "data")         
OUT_DIR = os.environ.get("OUT_DIR", "results/switch")
DEVICE_MODEL = "models/dev_mnv2_96_035_int8.lite"
LABELS = ["background", "parakeet", "robot"]
NUM_THREADS = 4
RESAMPLE = Image.Resampling.BOX                       
RTT_MS = 20.0                                          
BASE_MS = 22.2                                         
MARGIN_MS = float(os.environ.get("MARGIN_MS", "0"))    
DEADLINE_MS = 100.0
TIMEOUT_S = 2.0

TRACE = [("good", 10, 30), ("weak", 1, 25), ("good", 5, 20), ("dead", 0, 20), ("recovering", 2.5, 25)]
SETUPS = ["device", "offload", "switch"]


def load_test_set():
    with open(os.path.join(DATA_DIR, "info.labels")) as f:
        info = json.load(f)
    return [(os.path.join(DATA_DIR, e["path"]), e["label"]["label"])
            for e in info["files"] if e["category"] == "testing"]


def build_trace(test_set):
    """Fixed list of steps: (segment, bandwidth, image path, true label). Images in a fixed cycle."""
    if os.environ.get("SHUFFLE") == "1":  
        test_set = test_set[:]
        random.Random(42).shuffle(test_set)
    steps, i = [], 0
    for seg, bw, n in TRACE:
        for _ in range(n):
            path, true = test_set[i % len(test_set)]
            steps.append((seg, bw, path, true))
            i += 1
    return steps


def load_device():
    itp = Interpreter(model_path=DEVICE_MODEL, num_threads=NUM_THREADS)
    itp.allocate_tensors()
    return itp, itp.get_input_details()[0], itp.get_output_details()[0]


def device_classify(path, dev):
    """Same preprocessing as bench_device.py: RGB, BOX resize, int8 quantization. Returns (label, conf)."""
    itp, inp, out = dev
    h, w = int(inp["shape"][1]), int(inp["shape"][2])
    img = Image.open(path).convert("RGB").resize((w, h), resample=RESAMPLE)
    x = np.asarray(img, dtype=np.float32) / 255.0
    if np.issubdtype(inp["dtype"], np.integer):
        scale, zp = inp["quantization"]
        lim = np.iinfo(inp["dtype"])
        x = (x / scale + zp).clip(lim.min, lim.max).astype(inp["dtype"])
    itp.set_tensor(inp["index"], np.expand_dims(x, 0))
    itp.invoke()
    y = itp.get_tensor(out["index"])[0]
    if np.issubdtype(out["dtype"], np.integer):
        scale, zp = out["quantization"]
        y = (y.astype(np.float32) - zp) * scale
    k = int(np.argmax(y))
    return LABELS[k], float(y[k])


def offload(path, bw):
    """Emulated link delay, then a real request to the ground station. Raises if the link is down or fails."""
    if bw == 0:
        raise ConnectionError("link down")
    with open(path, "rb") as f:
        body = f.read()
    time.sleep((len(body) * 8 / (bw * 1e6) * 1000 + RTT_MS) / 1000)
    req = urllib.request.Request(SERVER + "/classify", data=body,
                                 headers={"Content-Type": "image/jpeg"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        r = json.loads(resp.read())
    return r["label"], r["confidence"]


def predicted_ms(nbytes, bw):
    if bw == 0:
        return float("inf")
    return nbytes * 8 / (bw * 1e6) * 1000 + RTT_MS + BASE_MS + MARGIN_MS


def run_setup(name, steps, dev):
    rows = []
    for i, (seg, bw, path, true) in enumerate(steps):
        nbytes = os.path.getsize(path)
        label, where, failed = None, "", 0
        t0 = time.perf_counter()
        if name == "device":
            label, _ = device_classify(path, dev)
            where = "device"
        elif name == "offload":
            try:
                label, _ = offload(path, bw)
                where = "ground"
            except Exception:
                failed, where = 1, "none"
        else:  # switch
            if predicted_ms(nbytes, bw) <= DEADLINE_MS:
                try:
                    label, _ = offload(path, bw)
                    where = "ground"
                except Exception:          
                    failed = 1
                    label, _ = device_classify(path, dev)
                    where = "device_fallback"
            else:
                label, _ = device_classify(path, dev)
                where = "device"
        e2e = (time.perf_counter() - t0) * 1000
        answered = label is not None
        correct = int(answered and label == true)
        on_time = int(answered and e2e <= DEADLINE_MS)
        rows.append([name, i, seg, bw, os.path.basename(path), nbytes, where,
                     label or "", true, correct, round(e2e, 3) if answered else "",
                     on_time, int(correct and on_time), failed])
    return rows


def summarize(name, rows):
    n = len(rows)
    ans = [r for r in rows if r[10] != ""]
    e2e = [r[10] for r in ans]
    return {
        "setup": name, "images": n, "answered_pct": 100 * len(ans) / n,
        "accuracy_pct": 100 * sum(r[9] for r in rows) / n,         
        "on_time_pct": 100 * sum(r[11] for r in rows) / n,
        "correct_on_time_pct": 100 * sum(r[12] for r in rows) / n,  
        "median_ms": float(np.median(e2e)) if e2e else float("nan"),
        "p95_ms": float(np.percentile(e2e, 95)) if e2e else float("nan"),
        "failed_transfers": sum(r[13] for r in rows),
        "offloaded_pct": 100 * sum(1 for r in rows if r[6] == "ground") / n,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_set = load_test_set()
    steps = build_trace(test_set)
    dev = load_device()
    print(f"Server: {SERVER}  Data: {DATA_DIR}  Images: {len(test_set)}  Trace steps: {len(steps)}  Margin: {MARGIN_MS} ms")
    print("Trace: " + ", ".join(f"{s} {b} Mbit/s x{n}" for s, b, n in TRACE))

    for i in range(10):                    
        device_classify(test_set[i % len(test_set)][0], dev)
    for i in range(5):
        offload(test_set[i % len(test_set)][0], 1000)

    all_rows, summaries = [], []
    for name in SETUPS:
        rows = run_setup(name, steps, dev)
        all_rows += rows
        summaries.append(summarize(name, rows))
        print(f"  {name} done")

    with open(os.path.join(OUT_DIR, "switch_raw.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["setup", "step", "segment", "bandwidth_mbit", "file", "image_bytes", "where",
                    "pred", "true", "correct", "e2e_ms", "on_time", "correct_on_time", "failed"])
        w.writerows(all_rows)
    with open(os.path.join(OUT_DIR, "switch_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()), lineterminator="\n")
        w.writeheader()
        for s in summaries:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})

    lines = [
        f"Three-setup comparison, {time.strftime('%Y-%m-%d %H:%M')}, server {SERVER}, data {DATA_DIR}",
        f"Trace ({len(steps)} images): " + ", ".join(f"{s} {b} Mbit/s x{n}" for s, b, n in TRACE),
        f"Rule: offload if size/bandwidth + {RTT_MS:.0f} ms RTT + {BASE_MS} ms + margin {MARGIN_MS:.0f} ms <= {DEADLINE_MS:.0f} ms, else Pi.",
        "Setup   | accuracy | on time | correct+on time | median | P95     | failed | offloaded",
    ]
    for s in summaries:
        lines.append(f"{s['setup']:<7} | {s['accuracy_pct']:6.1f}% | {s['on_time_pct']:6.1f}% | "
                     f"{s['correct_on_time_pct']:14.1f}% | {s['median_ms']:6.1f} | {s['p95_ms']:7.1f} | "
                     f"{s['failed_transfers']:>6} | {s['offloaded_pct']:7.1f}%")
    lines.append("Correct + on time per segment (%):")
    segs = []
    for seg, bw, _ in TRACE:
        key = f"{seg} {bw}"
        if key not in segs:
            segs.append(key)
    lines.append("Segment          | " + " | ".join(f"{n:>7}" for n in SETUPS))
    for key in segs:
        vals = []
        for name in SETUPS:
            rs = [r for r in all_rows if r[0] == name and f"{r[2]} {r[3]}" == key]
            vals.append(100 * sum(r[12] for r in rs) / len(rs))
        lines.append(f"{key:<16} | " + " | ".join(f"{v:6.1f}%" for v in vals))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT_DIR, "summary_switch.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
