import os, json
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

SRC = "data"
DST = "data_hard"


def covered(img):
    img = img.copy()
    w, h = img.size
    ImageDraw.Draw(img).rectangle([int(0.30 * w), int(0.30 * h), int(0.70 * w), int(0.70 * h)], fill=(0, 0, 0))
    return img      


VARIANTS = {
    "rot30": lambda im: im.rotate(30, resample=Image.Resampling.BILINEAR),
    "bright": lambda im: ImageEnhance.Brightness(im).enhance(1.8),
    "dark": lambda im: ImageEnhance.Brightness(im).enhance(0.35),
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=4)),
    "covered": covered,
}


def main():
    info = json.load(open(os.path.join(SRC, "info.labels")))
    test = [e for e in info["files"] if e["category"] == "testing"]
    os.makedirs(os.path.join(DST, "testing"), exist_ok=True)
    files = []
    for name, fn in VARIANTS.items():
        for e in test:
            base = os.path.basename(e["path"])
            img = Image.open(os.path.join(SRC, e["path"])).convert("RGB")
            out = f"testing/{name}__{base}"
            fn(img).save(os.path.join(DST, out), quality=90)
            files.append({"path": out, "category": "testing", "label": e["label"]})
    json.dump({"version": 1, "files": files}, open(os.path.join(DST, "info.labels"), "w"))
    print(f"Wrote {len(files)} images ({len(VARIANTS)} variants x {len(test)}) to {DST}/testing")


if __name__ == "__main__":
    main()
