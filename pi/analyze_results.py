import os, csv
import numpy as np

SWEEP = "results/sweep/sweep_raw.csv"
SWITCH_RUNS = [("easy set, margin 0 ms", "results/switch_m0/switch_raw.csv"),
               ("easy set, margin 10 ms", "results/switch_m10/switch_raw.csv"),
               ("hard set, margin 10 ms", "results/switch_hard_m10/switch_raw.csv")]
DEADLINES = [50.0, 100.0, 150.0]
OUT = "results/analysis/analysis.txt"


def stats(v):
    if not v:
        return "     -        -        -"
    return f"{np.mean(v):7.1f}  {np.median(v):7.1f}  {np.percentile(v, 95):7.1f}"


def part_a(lines):
    rows = list(csv.DictReader(open(SWEEP)))
    bws = []
    for r in rows:
        b = float(r["bandwidth_mbit"])
        if b not in bws:
            bws.append(b)
    lines.append("A. Bandwidth sweep: response time and share of images on time for three deadlines")
    lines.append("BW (Mbit/s) | n  | mean / median / P95 (ms)  | on time <=50 | <=100 | <=150")
    per_bw = {}
    for b in bws:
        rs = [r for r in rows if float(r["bandwidth_mbit"]) == b]
        e2e = [float(r["e2e_ms"]) for r in rs if r["e2e_ms"] != ""]
        on = [100 * sum(1 for x in e2e if x <= d) / len(rs) for d in DEADLINES]
        per_bw[b] = (e2e, on)
        lines.append(f"{b:>11} | {len(rs):>2} | {stats(e2e)} | {on[0]:10.1f}% | {on[1]:5.1f}% | {on[2]:5.1f}%")
    lines.append("Threshold per deadline (lowest tested bandwidth > 0):")
    for i, d in enumerate(DEADLINES):
        med_ok = [b for b in bws if b > 0 and per_bw[b][0] and np.median(per_bw[b][0]) <= d]
        p95_ok = [b for b in bws if b > 0 and per_bw[b][1][i] >= 95]
        lines.append(f"  deadline {d:5.0f} ms: median on time down to {min(med_ok) if med_ok else 'none'} Mbit/s; "
                     f">= 95% of images on time down to {min(p95_ok) if p95_ok else 'none'} Mbit/s")
    lines.append("")


def part_b(lines):
    lines.append("B. Three-setup comparison, accuracy and availability as separate numbers")
    lines.append("   accuracy (answered) = correct / answered; availability = answered / all images;")
    lines.append("   missed deadline = late or no answer")
    for title, path in SWITCH_RUNS:
        if not os.path.exists(path):
            lines.append(f"  ({title}: {path} not found)")
            continue
        rows = list(csv.DictReader(open(path)))
        lines.append(f"-- {title} ({path})")
        lines.append("Setup   | avail. | acc. answered | acc. all | missed dl | failed | mean / median / P95 (ms)")
        for setup in ["device", "offload", "switch"]:
            rs = [r for r in rows if r["setup"] == setup]
            n = len(rs)
            ans = [r for r in rs if r["e2e_ms"] != ""]
            correct = sum(int(r["correct"]) for r in rs)
            e2e = [float(r["e2e_ms"]) for r in ans]
            missed = n - sum(int(r["on_time"]) for r in rs)
            failed = sum(int(r["failed"]) for r in rs)
            acc_ans = 100 * correct / len(ans) if ans else float("nan")
            lines.append(f"{setup:<7} | {100*len(ans)/n:5.1f}% | {acc_ans:12.1f}% | {100*correct/n:7.1f}% | "
                         f"{missed:>3} of {n} | {failed:>6} | {stats(e2e)}")
        sw = [r for r in rows if r["setup"] == "switch"]
        g = [r for r in sw if r["where"] == "ground"]
        d = [r for r in sw if r["where"].startswith("device")]
        lines.append(f"  switch detail: offloaded {len(g)} (accuracy {100*sum(int(r['correct']) for r in g)/max(len(g),1):.1f}%), "
                     f"on the Pi {len(d)} (accuracy {100*sum(int(r['correct']) for r in d)/max(len(d),1):.1f}%)")
    lines.append("")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    lines = []
    part_a(lines)
    part_b(lines)
    text = "\n".join(lines)
    print(text)
    open(OUT, "w").write(text + "\n")


if __name__ == "__main__":
    main()
