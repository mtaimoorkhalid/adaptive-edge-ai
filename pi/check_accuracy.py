import os, json, urllib.request
from collections import defaultdict
import bench_switch as bs          


def ground(path):
    body = open(path, "rb").read()
    req = urllib.request.Request(bs.SERVER + "/classify", data=body,
                                 headers={"Content-Type": "image/jpeg"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())["label"]


def main():
    test = bs.load_test_set()
    dev = bs.load_device()
    per = defaultdict(lambda: [0, 0, 0])     
    for path, true in test:
        name = os.path.basename(path)
        var = name.split("__")[0] if "__" in name else "original"
        d = bs.device_classify(path, dev)[0] == true
        g = ground(path) == true
        per[var][0] += 1; per[var][1] += d; per[var][2] += g
    lines = [f"Accuracy on {bs.DATA_DIR} ({len(test)} images): device INT8 on the Pi vs ground station FP32",
             "Variant   |   n | device  | ground"]
    tot = [0, 0, 0]
    for var, (n, d, g) in per.items():
        lines.append(f"{var:<9} | {n:>3} | {100*d/n:5.1f}%  | {100*g/n:5.1f}%")
        tot = [tot[0] + n, tot[1] + d, tot[2] + g]
    lines.append(f"{'all':<9} | {tot[0]:>3} | {100*tot[1]/tot[0]:5.1f}%  | {100*tot[2]/tot[0]:5.1f}%")
    text = "\n".join(lines)
    print(text)
    os.makedirs("results/hard", exist_ok=True)
    open(f"results/hard/accuracy_{os.path.basename(bs.DATA_DIR.rstrip('/'))}.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
