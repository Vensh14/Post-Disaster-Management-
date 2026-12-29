r"""
make_livec_index.py  -  builds the index file for the LIVE Challenge (LIVE In the Wild) dataset

Place in IQA_v2\Programes\ (or IQA_v2\) and run with the venv active:
    python -m pip install scipy numpy
    python make_livec_index.py

Input : public\LIVEC\LIVEC\Data\AllImages_release.mat, AllMOS_release.mat, AllStdDev_release.mat
        public\LIVEC\LIVEC\Images\
Output: public\LIVEC\livec_index.csv
        columns: dataset, image_path, mos, mos_std, mos_scale, reference_id, distortion, level, split, fold

Notes
- The .mat files hold 1,169 entries; the first 7 are the "trainingImages" examples shown to raters,
  which are not part of the 1,162 test images (standard practice: drop them).
- MOS scale is 0-100 (higher = better).
- No reference images exist (real photos), so the split is random: 80/20 (seed 42) and 5 folds.
"""
import csv, os, sys
import numpy as np
from scipy.io import loadmat

here = os.path.dirname(os.path.abspath(__file__))
root = here if os.path.isdir(os.path.join(here, "public")) else os.path.dirname(here)
base = os.path.join(root, "public", "LIVEC", "LIVEC")
data_dir, img_dir = os.path.join(base, "Data"), os.path.join(base, "Images")
out_path = os.path.join(root, "public", "LIVEC", "livec_index.csv")


def load_vec(fname):
    m = loadmat(os.path.join(data_dir, fname))
    key = [k for k in m if not k.startswith("__")][0]
    return np.squeeze(m[key])


if not os.path.isdir(data_dir):
    sys.exit(f"Not found: {data_dir}")

names = [str(np.squeeze(n)) for n in load_vec("AllImages_release.mat")]
mos = load_vec("AllMOS_release.mat").astype(float)
std = load_vec("AllStdDev_release.mat").astype(float)
if not (len(names) == len(mos) == len(std)):
    sys.exit(f"Length mismatch: {len(names)} names, {len(mos)} MOS, {len(std)} std")

skip = 7 if len(names) == 1169 else 0          # drop the 7 rater-training examples
names, mos, std = names[skip:], mos[skip:], std[skip:]

rng = np.random.default_rng(42)
order = rng.permutation(len(names))
fold = np.empty(len(names), int)
fold[order] = np.arange(len(names)) % 5 + 1     # 5 equal random folds
split = np.where(np.isin(fold, [5]), "test", "train")   # fold 5 = the 20% test part

missing, rows = 0, []
for i, n in enumerate(names):
    path = os.path.join(img_dir, n)
    if not os.path.exists(path):
        missing += 1
    rows.append(dict(dataset="LIVEC", image_path=os.path.relpath(path, root).replace("\\", "/"),
                     mos=round(mos[i], 4), mos_std=round(std[i], 4), mos_scale="0-100",
                     reference_id=os.path.splitext(n)[0], distortion="authentic", level="",
                     split=split[i], fold=fold[i]))

with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("Saved:", out_path)
print("Images:", len(rows), "| missing files:", missing)
print(f"MOS: min {mos.min():.1f}  median {np.median(mos):.1f}  max {mos.max():.1f}")
print("Split:", {s: int((split == s).sum()) for s in ("train", "test")})
