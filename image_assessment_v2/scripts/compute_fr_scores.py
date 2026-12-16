r"""
compute_fr_scores.py  -  step 3: human-view labels (full-reference scores) for the synthetic set

For every distorted image in synthetic_log.csv it compares the image with its clean reference:
  SSIM  (Wang et al., 2004)   1 = identical, lower = worse      -> grey image, Wang's automatic downsampling
  LPIPS (Zhang et al., 2018)  0 = identical, higher = worse     -> AlexNet, both images at 768 px long side

Place in IQA_v2\Programes\ and run with the venv active:
    python -m pip install scikit-image lpips
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   (CPU)
    python compute_fr_scores.py --test 20      # quick test
    python compute_fr_scores.py                # all 11,880 (can be stopped and re-run: it resumes)

Output: IQA_v2\fr_scores.csv  (one row per distorted image: file, image_id, site_group, fold,
        type, level, ssim, lpips)
"""
import argparse, csv, os, sys, time
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

LPIPS_SIDE = 768

here = os.path.dirname(os.path.abspath(__file__))
ROOT = here if os.path.isdir(os.path.join(here, "synthetic")) else os.path.dirname(here)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def downsample(g):
    """Wang et al.'s recommended pre-step for SSIM: average-filter and downsample by
    F = max(1, round(min(H, W) / 256)), so the score matches normal viewing distance."""
    F = max(1, round(min(g.shape) / 256))
    if F == 1:
        return g
    h, w = (g.shape[0] // F) * F, (g.shape[1] // F) * F
    return g[:h, :w].reshape(h // F, F, w // F, F).mean(axis=(1, 3))


def ssim_grey(a, b):
    ga = downsample(np.asarray(a.convert("L"), np.float32))
    gb = downsample(np.asarray(b.convert("L"), np.float32))
    return float(structural_similarity(ga, gb, data_range=255.0, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0, help="only the first N rows")
    ap.add_argument("--no-lpips", action="store_true", help="SSIM only (no torch needed)")
    ap.add_argument("--redo", help="delete this type's rows from the output first, then score them again (e.g. pixelate)")
    a = ap.parse_args()

    log_path = os.path.join(ROOT, "synthetic_log.csv")
    out_path = os.path.join(ROOT, "fr_scores.csv" if not a.test else "fr_scores_test.csv")
    if not os.path.exists(log_path):
        sys.exit("synthetic_log.csv not found in " + ROOT)
    rows = list(csv.DictReader(open(log_path, newline="", encoding="utf-8")))
    rows.sort(key=lambda r: (r["image_id"], r["type"], int(r["level"])))
    if a.test:
        rows = rows[: a.test]

    lp = None
    if not a.no_lpips:
        import torch, lpips
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        print("LPIPS on", dev)

        def lpips_score(x, y):
            def t(im):
                w, h = im.size
                f = LPIPS_SIDE / max(w, h)
                im = im.resize((round(w * f), round(h * f)), Image.BICUBIC)
                arr = np.asarray(im, np.float32) / 127.5 - 1.0
                return torch.from_numpy(arr).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                return float(lp(t(x), t(y)).item())

    cols = ["file", "image_id", "site_group", "fold", "type", "level", "ssim", "lpips"]
    if a.redo and os.path.exists(out_path):            # drop old scores of one type, keep the rest
        old = list(csv.DictReader(open(out_path, newline="", encoding="utf-8")))
        kept = [x for x in old if x["type"] != a.redo]
        with open(out_path, "w", newline="", encoding="utf-8") as g:
            wr = csv.DictWriter(g, fieldnames=cols); wr.writeheader(); wr.writerows(kept)
        print(f"--redo {a.redo}: removed {len(old) - len(kept)} old rows")
    done = set()
    if os.path.exists(out_path):                       # resume
        done = {r["file"] for r in csv.DictReader(open(out_path, newline="", encoding="utf-8"))}
    new = not os.path.exists(out_path)
    f = open(out_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()

    todo = [r for r in rows if r["file"] not in done]
    print(f"{len(rows)} rows, {len(done)} already done, {len(todo)} to do")
    t0, ref_cache = time.time(), {}
    for i, r in enumerate(todo, 1):
        ref_path = os.path.join(ROOT, r["reference_file"])
        if ref_path not in ref_cache:
            ref_cache = {ref_path: load_rgb(ref_path)}    # rows are sorted by image: keep one reference
        ref = ref_cache[ref_path]
        dist = load_rgb(os.path.join(ROOT, r["file"]))
        if dist.size != ref.size:
            sys.exit(f"Size mismatch: {r['file']}")
        out = dict(file=r["file"], image_id=r["image_id"], site_group=r.get("site_group", ""),
                   fold=r.get("fold", ""), type=r["type"], level=r["level"],
                   ssim=round(ssim_grey(ref, dist), 5),
                   lpips=round(lpips_score(ref, dist), 5) if lp else "")
        w.writerow(out)
        if i % 100 == 0 or i == len(todo):
            f.flush()
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  {el / 60:.1f} min  (~{el / i * (len(todo) - i) / 60:.0f} min left)")
    f.close()

    # short summary: mean score per type and level
    res = list(csv.DictReader(open(out_path, newline="", encoding="utf-8")))
    print("\nSaved:", out_path, "|", len(res), "rows")
    for metric in ("ssim", "lpips"):
        if not any(x[metric] for x in res):
            continue
        print(f"Mean {metric.upper()} by type (L1 -> L5):")
        for t in sorted({x["type"] for x in res}):
            m = [np.mean([float(x[metric]) for x in res if x["type"] == t and x["level"] == str(k) and x[metric]]
                         or [np.nan]) for k in range(1, 6)]
            print(f"  {t:15s} " + "  ".join(f"{v:.3f}" for v in m))


if __name__ == "__main__":
    main()
