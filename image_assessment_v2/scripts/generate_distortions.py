r"""
generate_distortions.py  -  makes standard synthetic distortions for IQA_v2

Recipe: distortion TYPES from ImageNet-C (Hendrycks & Dietterich, ICLR 2019) and KADID-10k
        (Lin et al., QoMEX 2019), 5 levels each, mild -> strong.
        Noise, brightness, JPEG: ImageNet-C severity values unchanged.
        Pixelate (changed 2026-12-16): ImageNet-C scale factors made 1.7-4 px blocks on a 2,048 px
        photo (almost invisible) and the 0.6 factor gave uneven blocks, so L1 scored worse than L2.
        Now the block size is a fraction of the short side, log-spaced; L5 = the relative block
        size of ImageNet-C severity 5 (4 px on 224 px = 1.8 % of the side).
        Blur and contrast: ImageNet-C values are for 224 px images and start too strong for
        full-size phone photos, so they are log-spaced (x2 per level) as a fraction of the
        image's short side, from barely visible (L1) to about ImageNet-C severity 3 (L5).
        Labels do NOT come from the level: levels only spread the data; quality labels come
        from SSIM/LPIPS, machine checks and human ratings.

Run (venv active; the script can sit in IQA_v2\ or IQA_v2\Programes\):
    pip install numpy opencv-python pillow
    python generate_distortions.py              # default settings below
    python generate_distortions.py --test 5     # quick test on 5 images only
    python generate_distortions.py --only pixelate   # redo one type only; other images and log rows kept

Input : originals\metadata_final.csv (site_group + fold) + originals\*.jpg
Output: reference\<image_id>.jpg                     (resized clean copy = FR reference)
        synthetic\<type>\L<k>\<image_id>__<type>_L<k>.jpg
        synthetic_log.csv                            (one row per generated image)
"""
import argparse, csv, hashlib, math, os, sys, time
import numpy as np
import cv2
from PIL import Image, ImageOps

# ---------------- settings ----------------
LONG_SIDE = 2048          # every reference resized so its long side = 2048 px
SAVE_QUALITY = 95         # JPEG quality for reference AND distorted images (same for both)
TYPES_PER_IMAGE = 3       # each original gets this many types x 5 levels (balanced). 0 = all types

# ImageNet-C severities (levels 1..5)
LEVELS = {
    "gaussian_noise": [0.08, 0.12, 0.18, 0.26, 0.38],          # std (image in 0..1)
    "shot_noise":     [60, 25, 12, 5, 3],                      # photons (low = noisier) - low light
    "defocus_blur":   [0.001, 0.002, 0.004, 0.008, 0.016],    # disk radius / short side
    "motion_blur":    [0.003, 0.006, 0.012, 0.024, 0.048],    # streak length / short side (random angle)
    "brightness":     [0.1, 0.2, 0.3, 0.4, 0.5],               # + V in HSV (over-exposure)
    "darken":         [0.75, 0.6, 0.45, 0.3, 0.2],             # multiply V (under-exposure, KADID-style)
    "contrast":       [0.8, 0.65, 0.5, 0.35, 0.2],             # (x-mean)*c + mean
    "jpeg":           [25, 18, 15, 10, 7],                     # JPEG quality
    "pixelate":       [0.002, 0.004, 0.007, 0.012, 0.018],    # block size / short side (v1 used 0.6..0.25 scale)
}
TYPES = list(LEVELS)


def seed_for(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------- distortions (x: float32 RGB in 0..1) ----------------
def gaussian_noise(x, c, rng, s):
    return np.clip(x + rng.normal(0, c, x.shape), 0, 1)

def shot_noise(x, c, rng, s):
    return np.clip(rng.poisson(x * c) / c, 0, 1)

def disk(radius, alias):
    r = max(1, int(round(radius)))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1, -1)
    k /= k.sum()
    if alias > 0:
        k = cv2.GaussianBlur(k, (0, 0), alias)
        k /= k.sum()
    return k

def defocus_blur(x, c, rng, s):
    return np.clip(cv2.filter2D(x, -1, disk(c * s, 0.5)), 0, 1)

def motion_blur(x, c, rng, s):
    length = max(2, int(round(c * s)))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    angle = rng.uniform(-45, 45)
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    k /= k.sum()
    return np.clip(cv2.filter2D(x, -1, k), 0, 1), round(angle, 1)

def brightness(x, c, rng, s):
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def darken(x, c, rng, s):
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = np.clip(hsv[..., 2] * c, 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def contrast(x, c, rng, s):
    m = x.mean(axis=(0, 1), keepdims=True)
    return np.clip((x - m) * c + m, 0, 1)

def pixelate(x, c, rng, s):
    h, w = x.shape[:2]
    b = max(2, round(c * s))                          # block size in px (whole number -> even blocks)
    small = cv2.resize(x, (math.ceil(w / b), math.ceil(h / b)), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (small.shape[1] * b, small.shape[0] * b), interpolation=cv2.INTER_NEAREST)
    return big[:h, :w], f"block={b}px"

FUNCS = dict(gaussian_noise=gaussian_noise, shot_noise=shot_noise, defocus_blur=defocus_blur,
             motion_blur=motion_blur, brightness=brightness, darken=darken, contrast=contrast,
             pixelate=pixelate)


# ---------------- helpers ----------------
def load_reference(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    f = LONG_SIDE / max(w, h)
    if f < 1:
        im = im.resize((round(w * f), round(h * f)), Image.LANCZOS)
    return im

def to_pil(x):
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))

def types_for(index):
    if TYPES_PER_IMAGE <= 0 or TYPES_PER_IMAGE >= len(TYPES):
        return TYPES
    return [TYPES[(index * TYPES_PER_IMAGE + j) % len(TYPES)] for j in range(TYPES_PER_IMAGE)]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    # works when the script sits in IQA_v2\ or in a subfolder such as IQA_v2\Programes\
    default_root = here if os.path.isdir(os.path.join(here, "originals")) else os.path.dirname(here)
    ap.add_argument("--root", default=default_root)
    ap.add_argument("--test", type=int, default=0, help="only the first N images")
    ap.add_argument("--only", choices=TYPES, help="regenerate one type only; keeps all other images and log rows")
    a = ap.parse_args()

    orig = os.path.join(a.root, "originals")
    meta_path = next((p for p in (os.path.join(orig, "metadata_final.csv"), os.path.join(orig, "metadata_full.csv"), os.path.join(orig, "metadata.csv"))
                      if os.path.exists(p)), None)
    if not meta_path:
        sys.exit("metadata_final.csv not found in originals\\")
    rows = list(csv.DictReader(open(meta_path, newline="", encoding="utf-8")))
    rows.sort(key=lambda r: r["image_id"])
    all_rows = list(rows)                               # type assignment uses the position in the full list
    if a.test:
        rows = rows[: a.test]

    ref_dir = os.path.join(a.root, "reference")
    syn_dir = os.path.join(a.root, "synthetic")
    os.makedirs(ref_dir, exist_ok=True)
    log_path = os.path.join(a.root, "synthetic_log.csv")
    cols = ["file", "image_id", "site_id", "site_group", "scene_id", "fold", "type", "level", "parameter",
            "extra", "seed", "width", "height", "reference_file"]
    old_log = []
    if a.only:
        if not os.path.exists(log_path):
            sys.exit("--only needs an existing synthetic_log.csv")
        old_log = list(csv.DictReader(open(log_path, newline="", encoding="utf-8")))
        keep_ids = {r["image_id"] for r in old_log if r["type"] == a.only}
        rows = [r for r in rows if r["image_id"] in keep_ids]
        print(f"--only {a.only}: {len(rows)} originals, {len(rows) * 5} images to regenerate")
    new_rows = []

    class _W:                                           # collects rows; written at the end
        def writerow(self, d): new_rows.append(d)
    w = _W()

    t0, n = time.time(), 0
    for i, r in enumerate(rows):
        ref = load_reference(os.path.join(orig, r["file"]))
        ref_name = f"{r['image_id']}.jpg"
        if not a.only:                                  # --only keeps the existing references
            ref.save(os.path.join(ref_dir, ref_name), quality=SAVE_QUALITY)
        x = np.asarray(ref, np.float32) / 255.0
        s = min(x.shape[:2])                            # short side in px (blur sizes are fractions of it)
        idx = next(k for k, m in enumerate(all_rows) if m["image_id"] == r["image_id"])
        for t in types_for(idx):
            if a.only and t != a.only:
                continue
            for lvl, c in enumerate(LEVELS[t], 1):
                seed = seed_for(r["image_id"], t, lvl)
                rng = np.random.default_rng(seed)
                extra = ""
                out_dir = os.path.join(syn_dir, t, f"L{lvl}")
                os.makedirs(out_dir, exist_ok=True)
                name = f"{r['image_id']}__{t}_L{lvl}.jpg"
                if t == "jpeg":
                    ref.save(os.path.join(out_dir, name), quality=int(c))
                else:
                    y = FUNCS[t](x, c, rng, s)
                    if isinstance(y, tuple):
                        y, extra = y[0], (y[1] if isinstance(y[1], str) else f"angle={y[1]}")
                    to_pil(y).save(os.path.join(out_dir, name), quality=SAVE_QUALITY)
                w.writerow(dict(file=f"synthetic/{t}/L{lvl}/{name}", image_id=r["image_id"],
                                site_id=r.get("site_id", ""), site_group=r.get("site_group", ""), scene_id=r.get("scene_id", ""),
                                fold=r.get("fold", ""), type=t, level=lvl, parameter=c, extra=extra,
                                seed=seed, width=ref.size[0], height=ref.size[1],
                                reference_file=f"reference/{ref_name}"))
                n += 1
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            el = time.time() - t0
            print(f"  {i + 1}/{len(rows)} originals, {n} images, {el / 60:.1f} min "
                  f"(~{el / (i + 1) * (len(rows) - i - 1) / 60:.0f} min left)")
    if a.only:                                          # replace that type's rows, keep the order of the log
        fresh = {x["file"]: x for x in new_rows}
        out = [fresh.get(x["file"], x) if x["type"] == a.only else x for x in old_log]
    else:
        out = new_rows
    with open(log_path, "w", newline="", encoding="utf-8") as log:
        wr = csv.DictWriter(log, fieldnames=cols)
        wr.writeheader()
        wr.writerows(out)
    print("\nDone:", n, "distorted images  |  log:", log_path, f"({len(out)} rows)")


if __name__ == "__main__":
    main()
