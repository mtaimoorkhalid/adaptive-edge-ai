import os, json, csv
import numpy as np
from PIL import Image

DATA_DIR = "data"
OUT_DIR = "results/dupcheck"
NEAR = 8.0     


def thumb(path):
    img = Image.open(path).convert("L").resize((16, 16), resample=Image.Resampling.BOX)
    return np.asarray(img, dtype=np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    info = json.load(open(os.path.join(DATA_DIR, "info.labels")))
    train = [(e["path"], e["label"]["label"]) for e in info["files"] if e["category"] == "training"]
    test = [(e["path"], e["label"]["label"]) for e in info["files"] if e["category"] == "testing"]
    tr = np.stack([thumb(os.path.join(DATA_DIR, p)) for p, _ in train])
    rows = []
    for p, lab in test:
        d = np.abs(tr - thumb(os.path.join(DATA_DIR, p))).mean(axis=(1, 2))
        j = int(np.argmin(d))
        rows.append([os.path.basename(p), lab, os.path.basename(train[j][0]), train[j][1], round(float(d[j]), 2)])
    rows.sort(key=lambda r: r[4])
    with open(os.path.join(OUT_DIR, "nearest_train.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test_file", "test_label", "nearest_train_file", "train_label", "distance"])
        w.writerows(rows)


    pairs = Image.new("RGB", (2 * 160 + 10, 6 * 170), "white")
    for k, r in enumerate(rows[:6]):
        a = Image.open(os.path.join(DATA_DIR, "testing", r[0])).convert("RGB").resize((160, 160))
        tp = [p for p, _ in train if os.path.basename(p) == r[2]][0]
        b = Image.open(os.path.join(DATA_DIR, tp)).convert("RGB").resize((160, 160))
        pairs.paste(a, (0, k * 170)); pairs.paste(b, (170, k * 170))
    pairs.save(os.path.join(OUT_DIR, "closest_pairs.png"))

    dists = [r[4] for r in rows]
    near = [r for r in rows if r[4] < NEAR]
    lines = [
        f"Near-duplicate check: {len(test)} test vs {len(train)} training images (16x16 grayscale, mean abs difference)",
        f"Distance to the closest training image: min {min(dists):.1f}, median {np.median(dists):.1f}, max {max(dists):.1f}",
        f"Test images with a near-duplicate in training (distance < {NEAR:.0f}): {len(near)} of {len(test)}",
        f"Closest training image has the same label: {sum(r[1] == r[3] for r in rows)} of {len(test)}",
        "10 closest pairs (test -> training, distance):",
    ] + [f"  {r[0][:40]:<40} -> {r[2][:40]:<40} {r[4]:5.1f}" for r in rows[:10]]
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT_DIR, "summary_dupcheck.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
