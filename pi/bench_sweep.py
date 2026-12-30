import os, json, time, csv, urllib.request
import numpy as np

SERVER = os.environ.get("SERVER", "http://localhost:5000")
DATA_DIR = "data"
OUT_DIR = "results/sweep"
BANDWIDTHS_MBIT = [20, 10, 5, 4, 3, 2.5, 2, 1.5, 1, 0.5, 0.2, 0.1, 0]  # 0 = link down
RTT_MS = 20.0         
DEADLINE_MS = 100.0    
TIMEOUT_S = 2.0        
N_WARMUP = 5
DEVICE_E2E_MS = 1.51  
DEVICE_ACC = 94.6      


def load_test_set():
    with open(os.path.join(DATA_DIR, "info.labels")) as f:
        info = json.load(f)
    return [(os.path.join(DATA_DIR, e["path"]), e["label"]["label"])
            for e in info["files"] if e["category"] == "testing"]


def emulated_delay_ms(nbytes, bw_mbit):
    return nbytes * 8 / (bw_mbit * 1e6) * 1000 + RTT_MS


def offload(img_path, bw_mbit):
    """Returns (result or None, e2e_ms, image_bytes, emulated_delay_ms or None)."""
    t0 = time.perf_counter()
    with open(img_path, "rb") as f:
        body = f.read()
    if bw_mbit == 0:                       
        return None, (time.perf_counter() - t0) * 1000, len(body), None
    delay = emulated_delay_ms(len(body), bw_mbit)
    time.sleep(delay / 1000)               
    req = urllib.request.Request(SERVER + "/classify", data=body,
                                 headers={"Content-Type": "image/jpeg"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        result = json.loads(resp.read())
    return result, (time.perf_counter() - t0) * 1000, len(body), delay


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_set = load_test_set()
    n = len(test_set)
    print(f"Server: {SERVER}  Test images: {n}  RTT: {RTT_MS} ms  Deadline: {DEADLINE_MS} ms")

    for i in range(N_WARMUP):              
        offload(test_set[i % n][0], 1000)

    raw, summary = [], []
    for bw in BANDWIDTHS_MBIT:
        e2es, real_parts, met, correct, failed = [], [], 0, 0, 0
        for path, true_label in test_set:
            try:
                result, e2e, nbytes, delay = offload(path, bw)
            except Exception as ex:
                result, e2e, delay = None, None, None
                nbytes = os.path.getsize(path)
                print("  request failed:", ex)
            name = os.path.basename(path)
            if result is None:
                failed += 1
                raw.append([bw, name, nbytes, "", "", "", "", 0, 1])
                continue
            ok = result["label"] == true_label
            on_time = e2e <= DEADLINE_MS
            correct += ok
            met += on_time
            e2es.append(e2e)
            real_parts.append(e2e - delay)
            raw.append([bw, name, nbytes, round(delay, 3), round(e2e, 3),
                        result["server_total_ms"], int(ok), int(on_time), 0])
        if e2es:
            row = [bw, len(e2es), np.median(e2es), np.percentile(e2es, 95),
                   100 * met / n, 100 * correct / len(e2es), failed, np.median(real_parts)]
        else:
            row = [bw, 0, float("nan"), float("nan"), 0.0, float("nan"), failed, float("nan")]
        summary.append(row)
        print(f"  {bw:>5} Mbit/s done: median {row[2]:8.1f} ms, on time {row[4]:5.1f}%, failed {failed}")

    with open(os.path.join(OUT_DIR, "sweep_raw.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bandwidth_mbit", "file", "image_bytes", "emulated_delay_ms", "e2e_ms",
                    "server_total_ms", "correct", "met_deadline", "failed"])
        w.writerows(raw)
    with open(os.path.join(OUT_DIR, "sweep_summary.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bandwidth_mbit", "answered", "median_e2e_ms", "p95_e2e_ms",
                    "pct_met_deadline", "accuracy_pct", "failed", "median_real_part_ms"])
        w.writerows([[r[0], r[1]] + [round(x, 2) for x in r[2:6]] + [r[6], round(r[7], 2)]
                     for r in summary])


    ok_median = [r[0] for r in summary if r[0] > 0 and r[2] <= DEADLINE_MS]
    ok_95 = [r[0] for r in summary if r[0] > 0 and r[4] >= 95]
    sizes = [os.path.getsize(p) for p, _ in test_set]
    base = summary[0][7]                   
    budget_ms = DEADLINE_MS - RTT_MS - base

    def needed(nbytes):                  
        return nbytes * 8 / (budget_ms / 1000) / 1e6

    lines = [
        f"Bandwidth sweep with link emulation, {time.strftime('%Y-%m-%d %H:%M')}, server {SERVER}",
        f"Emulated delay = image size / bandwidth + RTT {RTT_MS:.0f} ms. Deadline {DEADLINE_MS:.0f} ms. {n} test images per bandwidth.",
        "BW (Mbit/s) | answered | median E2E | P95 E2E | on time | accuracy | failed",
    ]
    for r in summary:
        lines.append(f"{r[0]:>11} | {r[1]:>8} | {r[2]:8.1f} ms | {r[3]:7.1f} ms | {r[4]:6.1f}% | "
                     f"{r[5]:7.1f}% | {r[6]:>6}")
    lines += [
        f"Lowest tested bandwidth with median E2E <= {DEADLINE_MS:.0f} ms: {min(ok_median) if ok_median else 'none'} Mbit/s",
        f"Lowest tested bandwidth with >= 95% of images on time: {min(ok_95) if ok_95 else 'none'} Mbit/s",
        f"Real (non-emulated) part of E2E, median at {summary[0][0]} Mbit/s: {base:.1f} ms",
        f"Calculated bandwidth needed: median image ({np.median(sizes)/1000:.1f} KB) {needed(np.median(sizes)):.2f} Mbit/s, "
        f"largest image ({max(sizes)/1000:.1f} KB) {needed(max(sizes)):.2f} Mbit/s",
        f"Device only (Pi, INT8, Seminar 2): {DEVICE_E2E_MS} ms median, {DEVICE_ACC}% accuracy, works at any bandwidth",
    ]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT_DIR, "summary_sweep.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
