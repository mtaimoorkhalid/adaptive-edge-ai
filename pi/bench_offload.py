import os, json, time, csv, urllib.request
import numpy as np

SERVER = os.environ.get("SERVER", "http://localhost:5000")
DATA_DIR = "data"
OUT_DIR = "results/offload"
N_WARMUP = 10
N_RUNS = 100
TIMEOUT_S = 2.0


def load_test_set():
    with open(os.path.join(DATA_DIR, "info.labels")) as f:
        info = json.load(f)
    return [(os.path.join(DATA_DIR, e["path"]), e["label"]["label"])
            for e in info["files"] if e["category"] == "testing"]


def send(img_path):
    """Read the image file, send it, wait for the answer. Returns (result, e2e_ms, bytes)."""
    t0 = time.perf_counter()
    with open(img_path, "rb") as f:
        body = f.read()
    req = urllib.request.Request(SERVER + "/classify", data=body,
                                 headers={"Content-Type": "image/jpeg"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        result = json.loads(resp.read())
    e2e_ms = (time.perf_counter() - t0) * 1000
    return result, e2e_ms, len(body)


def stats(values):
    return np.mean(values), np.median(values), np.percentile(values, 95)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_set = load_test_set()
    print(f"Server: {SERVER}   Test images: {len(test_set)}")

    # Part A: accuracy of the ground station model over the network
    rows, correct = [], 0
    for path, true_label in test_set:
        result, e2e_ms, nbytes = send(path)
        ok = result["label"] == true_label
        correct += ok
        rows.append([os.path.basename(path), true_label, result["label"],
                     result["confidence"], int(ok), nbytes, round(e2e_ms, 3),
                     result["server_total_ms"]])
    with open(os.path.join(OUT_DIR, "accuracy_offload.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "true", "pred", "confidence", "correct",
                    "image_bytes", "e2e_ms", "server_total_ms"])
        w.writerows(rows)
    acc = 100 * correct / len(test_set)
    sizes_kb = [r[5] / 1000 for r in rows]

    # Part B: response time, 10 warm-up + 100 timed requests (images in a fixed cycle)
    for i in range(N_WARMUP):
        send(test_set[i % len(test_set)][0])
    lat, failed = [], 0
    for i in range(N_RUNS):
        path = test_set[i % len(test_set)][0]
        try:
            result, e2e_ms, nbytes = send(path)
        except Exception as ex:
            failed += 1
            print("request failed:", ex)
            continue
        lat.append([i, os.path.basename(path), nbytes, round(e2e_ms, 3),
                    result["server_total_ms"], result["server_infer_ms"],
                    round(e2e_ms - result["server_total_ms"], 3)])
    with open(os.path.join(OUT_DIR, "latency_offload.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "file", "image_bytes", "e2e_ms", "server_total_ms",
                    "server_infer_ms", "network_ms"])
        w.writerows(lat)

    e2e = [r[3] for r in lat]
    srv = [r[4] for r in lat]
    inf = [r[5] for r in lat]
    net = [r[6] for r in lat]
    lines = [
        f"Offload baseline (no link emulation), {time.strftime('%Y-%m-%d %H:%M')}, server {SERVER}",
        f"Accuracy, ground station FP32 over the network: {acc:.1f}% ({correct}/{len(test_set)})",
        f"Image size (KB = 1000 bytes): mean {np.mean(sizes_kb):.1f}, min {min(sizes_kb):.1f}, max {max(sizes_kb):.1f}",
        f"Timed requests: {len(lat)} of {N_RUNS} (failed: {failed}), after {N_WARMUP} warm-up",
        "                         mean / median / P95 (ms)",
    ]
    for name, vals in [("E2E on the Pi", e2e), ("Server total", srv),
                       ("Server inference", inf), ("Network + HTTP", net)]:
        m, med, p = stats(vals)
        lines.append(f"{name:<24} {m:6.2f} / {med:6.2f} / {p:6.2f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT_DIR, "summary_offload.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
