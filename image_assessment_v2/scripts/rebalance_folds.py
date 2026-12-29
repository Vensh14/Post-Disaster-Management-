r"""
rebalance_folds.py  -  new 5 folds balanced for IQA AND ICA; old files are kept unchanged

Why: the first folds (metadata_final.csv) balanced photos, bad photos and phones only.
For ICA some rare classes ended up almost absent from a fold (structural damage: 3 photos
in fold 5; occlusion = 0: 1 photo in fold 3), so those test results would mean nothing.
This script keeps the SAME 82 site groups (photos of one place stay together) and only
changes which fold each group goes to, balancing:
    photos, bad photos (old_quality_label = 0), each phone model,
    and every level of all 10 ICA labels.
Done before any model is trained, so no result influenced the folds.

Reads (never changed):
    IQA_v2\originals\metadata_final.csv, IQA_v2\originals\*.jpg
    Contextual_Study\Context_labeling_0_1_2.csv, Contextual_Study\Images\*.jpg
    IQA_v2\synthetic_log.csv, IQA_v2\fr_scores.csv
Writes (new names; old fold kept in column fold_v1):
    IQA_v2\originals\metadata_final_v2.csv
    IQA_v2\ica\ica_labels_folds_v2.csv
    IQA_v2\synthetic_log_v2.csv
    IQA_v2\fr_scores_v2.csv

Run from IQA_v2:
    .\.venv\Scripts\python.exe Programes\rebalance_folds.py
"""
import csv, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
ROOT = here if os.path.isdir(os.path.join(here, "originals")) else os.path.dirname(here)   # IQA_v2
ICA_DIR = os.path.join(os.path.dirname(ROOT), "Contextual_Study")
ORIG = os.path.join(ROOT, "originals")
META = os.path.join(ORIG, "metadata_final.csv")
LABELS = os.path.join(ICA_DIR, "Context_labeling_0_1_2.csv")
ICA_IMG = os.path.join(ICA_DIR, "Images")
CATS = ["Landslide", "fallen_Tree", "Struc_Damage", "Garbage", "Coverage", "Visibility",
        "Occlusion", "Scene Context", "Side", "Distance"]
K, SEED, RESTARTS = 5, 42, 40
W_PHOTOS = 4.0            # keeping fold sizes equal matters most
MIN_PER_FOLD = 5


def read(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))


def write(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print("  saved", os.path.relpath(path, ROOT), f"({len(rows)} rows)")


def sizes(folder):
    out = {}
    for e in os.scandir(folder):
        if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg")):
            out.setdefault(e.stat().st_size, []).append(e.name)
    if any(len(v) > 1 for v in out.values()):
        sys.exit("File sizes are not unique in " + folder)
    return {s: v[0] for s, v in out.items()}


for p in (META, LABELS, ICA_IMG):
    if not os.path.exists(p):
        sys.exit("Not found: " + p)

# ---- 1. join ICA labels to IQA metadata (match by file size) ----
meta = read(META)
by_file = {r["file"]: r for r in meta}
iqa_sz, ica_sz = sizes(ORIG), sizes(ICA_IMG)
ica2iqa = {name: iqa_sz[s] for s, name in ica_sz.items() if s in iqa_sz}
labels = read(LABELS)
ica = []
for r in labels:
    m = by_file.get(ica2iqa.get(r["Image_Name"].strip()))
    if not m:
        sys.exit("Could not match ICA image " + r["Image_Name"])
    ica.append({"ica_image": r["Image_Name"].strip(), "iqa_image_id": m["image_id"],
                "site_group": m["site_group"], "phone": m["Model"], **{c: r[c] for c in CATS}})
ica_by_id = {r["iqa_image_id"]: r for r in ica}
print(f"Matched {len(ica)} ICA labels to IQA photos")

# ---- 2. one feature row per photo, summed per site group ----
phones = sorted({r["Model"] for r in meta})
levels = {c: sorted({r[c] for r in ica}, key=int) for c in CATS}
names = (["photos", "bad"] + [f"phone:{p}" for p in phones]
         + [f"{c}={lv}" for c in CATS for lv in levels[c]])
groups = sorted({r["site_group"] for r in meta})
gi = {g: i for i, g in enumerate(groups)}
X = np.zeros((len(groups), len(names)))
for r in meta:
    lab = ica_by_id[r["image_id"]]
    v = [1, int(r["old_quality_label"] == "0")] + [int(r["Model"] == p) for p in phones] \
        + [int(lab[c] == lv) for c in CATS for lv in levels[c]]
    X[gi[r["site_group"]]] += v
target = X.sum(0) / K
w = np.ones(len(names)); w[0] = W_PHOTOS


def cost(fold_sums):        # weighted squared relative deviation from an equal share
    return float((w * ((fold_sums - target) / target) ** 2).sum())


# ---- 3. search: random start + single-group moves and swaps, many restarts ----
rng = np.random.default_rng(SEED)
best_a, best_c = None, np.inf
for rs in range(RESTARTS):
    a = rng.permutation(np.arange(len(groups)) % K)
    S = np.stack([X[a == k].sum(0) for k in range(K)])
    c = cost(S)
    improved = True
    while improved:
        improved = False
        for g in rng.permutation(len(groups)):            # move group g to another fold
            f = a[g]
            for k in range(K):
                if k == f:
                    continue
                S2 = S.copy(); S2[f] -= X[g]; S2[k] += X[g]
                c2 = cost(S2)
                if c2 < c - 1e-12:
                    a[g], S, c, improved = k, S2, c2, True
                    break
        for g in rng.permutation(len(groups)):            # swap g with a group in another fold
            for h in range(len(groups)):
                if a[h] == a[g]:
                    continue
                f, k = a[g], a[h]
                S2 = S.copy(); S2[f] += X[h] - X[g]; S2[k] += X[g] - X[h]
                c2 = cost(S2)
                if c2 < c - 1e-12:
                    a[g], a[h], S, c, improved = k, f, S2, c2, True
    if c < best_c:
        best_a, best_c = a.copy(), c
new_fold = {g: str(int(best_a[gi[g]]) + 1) for g in groups}
old_fold = {r["site_group"]: r["fold"] for r in meta}

# ---- 4. counts: old vs new ----
def table(fold_of):
    S = np.zeros((K, len(names)))
    for r in meta:
        lab = ica_by_id[r["image_id"]]
        v = [1, int(r["old_quality_label"] == "0")] + [int(r["Model"] == p) for p in phones] \
            + [int(lab[c] == lv) for c in CATS for lv in levels[c]]
        S[int(fold_of[r["site_group"]]) - 1] += v
    return S.astype(int)

T_old, T_new = table(old_fold), table(new_fold)
print(f"\nCounts per fold (old -> new), search cost {cost(T_old.astype(float)):.2f} -> {best_c:.2f}")
print(f"{'':28s}" + "".join(f"{'F' + str(k + 1):>14s}" for k in range(K)))
for j, n in enumerate(names):
    print(f"{n:28s}" + "".join(f"{T_old[k, j]:>6d} ->{T_new[k, j]:>5d}" for k in range(K)))
low = [(names[j], k + 1, T_new[k, j]) for j in range(len(names)) for k in range(K) if T_new[k, j] < MIN_PER_FOLD]
print(f"\nNew folds: classes with fewer than {MIN_PER_FOLD} photos in a fold:")
print("  none" if not low else "\n".join(f"  {n}: fold {k} has {v}" for n, k, v in low))
moved = sum(old_fold[g] != new_fold[g] for g in groups)
print(f"Site groups that changed fold: {moved} of {len(groups)}")

# ---- 5. save new files (old ones untouched) ----
print("\nSaving:")
cols = list(meta[0].keys())
cols = cols[:cols.index("fold") + 1] + ["fold_v1"] + cols[cols.index("fold") + 1:]
write(os.path.join(ORIG, "metadata_final_v2.csv"),
      [{**r, "fold_v1": r["fold"], "fold": new_fold[r["site_group"]]} for r in meta], cols)
os.makedirs(os.path.join(ROOT, "ica"), exist_ok=True)
write(os.path.join(ROOT, "ica", "ica_labels_folds_v2.csv"),
      [{**r, "fold": new_fold[r["site_group"]], "fold_v1": old_fold[r["site_group"]]} for r in ica],
      ["ica_image", "iqa_image_id", "site_group", "fold", "fold_v1", "phone"] + CATS)
for fn in ("synthetic_log.csv", "fr_scores.csv"):
    p = os.path.join(ROOT, fn)
    if not os.path.exists(p):
        print("  skipped", fn, "(not found)"); continue
    rows = read(p)
    c = list(rows[0].keys())
    c = c[:c.index("fold") + 1] + ["fold_v1"] + c[c.index("fold") + 1:]
    write(os.path.join(ROOT, fn.replace(".csv", "_v2.csv")),
          [{**r, "fold_v1": r["fold"], "fold": new_fold[r["site_group"]]} for r in rows], c)
print("\nDone. Old files are unchanged.")
