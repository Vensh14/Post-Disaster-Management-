r"""
make_public_indexes.py  -  index files for KADID-10k, CrisisMMD and the two Roboflow sets
(LIVE Challenge already has its own: make_livec_index.py)

Place in IQA_v2\Programes\ and run with the venv active:
    python make_public_indexes.py

Every index has the same first columns as livec_index.csv:
    dataset, image_path, mos, mos_std, mos_scale, reference_id, distortion, level, split, fold
plus a few dataset-specific columns. Paths are relative to IQA_v2\.

Splits
- KADID-10k : 5 folds BY REFERENCE IMAGE (all 125 versions of one scene stay together); fold 5 = test.
- CrisisMMD : the official train / dev / test split of the dataset; images used by both tasks appear once.
- Roboflow  : the split the exporter made (train / valid / test); landslide set has no split -> "all".
"""
import csv, json, os, random, sys
from collections import OrderedDict

here = os.path.dirname(os.path.abspath(__file__))
ROOT = here if os.path.isdir(os.path.join(here, "public")) else os.path.dirname(here)
PUB = os.path.join(ROOT, "public")
BASE_COLS = ["dataset", "image_path", "mos", "mos_std", "mos_scale", "reference_id",
             "distortion", "level", "split", "fold"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def save(rows, path, extra=()):
    cols = BASE_COLS + [c for c in extra if c not in BASE_COLS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    missing = sum(not os.path.exists(os.path.join(ROOT, r["image_path"])) for r in rows)
    print(f"  saved {rel(path)}: {len(rows)} images, missing files: {missing}")


# ---------------- KADID-10k ----------------
KADID_TYPES = {  # codes from the KADID-10k paper (Lin, Hosu & Saupe, QoMEX 2019)
    1: "gaussian_blur", 2: "lens_blur", 3: "motion_blur", 4: "color_diffusion", 5: "color_shift",
    6: "color_quantization", 7: "color_saturation_1", 8: "color_saturation_2", 9: "jpeg2000",
    10: "jpeg", 11: "white_noise", 12: "white_noise_color", 13: "impulse_noise",
    14: "multiplicative_noise", 15: "denoise", 16: "brighten", 17: "darken", 18: "mean_shift",
    19: "jitter", 20: "non_eccentricity_patch", 21: "pixelate", 22: "quantization",
    23: "color_block", 24: "high_sharpen", 25: "contrast_change"}


def kadid():
    base = os.path.join(PUB, "KADID10k", "kadid10k")
    src = os.path.join(base, "dmos.csv")
    if not os.path.exists(src):
        print("  KADID-10k: dmos.csv not found, skipped"); return
    data = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    refs = sorted({r["ref_img"] for r in data})
    rnd = random.Random(42); order = refs[:]; rnd.shuffle(order)
    ref_fold = {ref: i % 5 + 1 for i, ref in enumerate(order)}
    rows = []
    for r in data:
        ref = os.path.splitext(r["ref_img"])[0]               # I01
        _, t, l = os.path.splitext(r["dist_img"])[0].split("_")  # I01_03_02 -> 03, 02
        fold = ref_fold[r["ref_img"]]
        rows.append(dict(dataset="KADID10k", image_path=rel(os.path.join(base, "images", r["dist_img"])),
                         mos=r["dmos"], mos_std=round(float(r["var"]) ** 0.5, 4), mos_scale="1-5",
                         reference_id=ref, distortion=KADID_TYPES.get(int(t), t), level=int(l),
                         split="test" if fold == 5 else "train", fold=fold,
                         reference_path=rel(os.path.join(base, "images", r["ref_img"]))))
    save(rows, os.path.join(PUB, "KADID10k", "kadid_index.csv"), ["reference_path"])


# ---------------- CrisisMMD ----------------
def crisismmd():
    base = os.path.join(PUB, "CrisisMMD")
    imgs = OrderedDict()
    for task in ("informative", "damage"):
        for split in ("train", "dev", "test"):
            p = os.path.join(base, task, f"{split}.json")
            if not os.path.exists(p):
                continue
            for r in json.load(open(p, encoding="utf-8")):
                key = r["image_path"]
                e = imgs.setdefault(key, dict(dataset="CrisisMMD", image_path=rel(os.path.join(base, key)),
                                              mos="", mos_std="", mos_scale="", reference_id=r["image_id"],
                                              distortion="authentic", level="", split=split, fold="",
                                              event=r["event_name"], informative="", damage=""))
                e[task] = r["label"]
    if not imgs:
        print("  CrisisMMD: json files not found, skipped"); return
    save(list(imgs.values()), os.path.join(base, "crisismmd_index.csv"), ["event", "informative", "damage"])


# ---------------- Roboflow ----------------
def roboflow(folder, name):
    base = os.path.join(PUB, folder)
    if not os.path.isdir(base):
        print(f"  {folder}: not found, skipped"); return
    rows = []
    for split in ("train", "valid", "test", ""):
        d = os.path.join(base, split, "images") if split else os.path.join(base, "images")
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(IMG_EXT):
                rows.append(dict(dataset=name, image_path=rel(os.path.join(d, fn)), mos="", mos_std="",
                                 mos_scale="", reference_id=os.path.splitext(fn)[0], distortion="authentic",
                                 level="", split=split or "all", fold=""))
    save(rows, os.path.join(base, f"{folder.lower()}_index.csv"))


if __name__ == "__main__":
    if not os.path.isdir(PUB):
        sys.exit("public folder not found in " + ROOT)
    print("KADID-10k");          kadid()
    print("CrisisMMD");          crisismmd()
    print("Roboflow fallen tree"); roboflow("Roboflow_treefallen", "Roboflow_FallenTree")
    print("Roboflow landslide");   roboflow("Roboflow_Landslide", "Roboflow_Landslide")
