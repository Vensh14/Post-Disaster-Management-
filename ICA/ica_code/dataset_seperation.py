"""
Split images sequentially into train / val / test and copy them to new folders.

Source : I:\EEE\FYP_EE405\Contextual_Study\Images            (792 images)
Output : I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset\train_test_dataset_separated
            ├── train   (first 556 images)
            ├── val     (next 118 images)
            └── test    (remaining images)
"""

import re
import shutil
from pathlib import Path

SRC_DIR = Path(r"I:\EEE\FYP_EE405\Contextual_Study\Images")
OUT_DIR = Path(r"I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset") / "train_test_dataset_separated"

N_TRAIN = 556
N_VAL = 118
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def natural_key(path: Path):
    """Sort so that img2 comes before img10 (natural order)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def main():
    images = sorted(
        (p for p in SRC_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS),
        key=natural_key,
    )
    total = len(images)
    print(f"Found {total} images in {SRC_DIR}")

    if total < N_TRAIN + N_VAL:
        raise SystemExit(f"Not enough images: need at least {N_TRAIN + N_VAL}, found {total}")

    splits = {
        "train": images[:N_TRAIN],
        "val": images[N_TRAIN:N_TRAIN + N_VAL],
        "test": images[N_TRAIN + N_VAL:],
    }

    manifest_lines = ["filename,split"]
    for name, files in splits.items():
        dest = OUT_DIR / name
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)      # copy, original images stay untouched
            manifest_lines.append(f"{f.name},{name}")
        print(f"{name:5s}: {len(files)} images -> {dest}")

    (OUT_DIR / "split_manifest.csv").write_text("\n".join(manifest_lines), encoding="utf-8")
    print(f"Manifest saved: {OUT_DIR / 'split_manifest.csv'}")

    # sanity check: no file appears in more than one split
    names = [f.name for files in splits.values() for f in files]
    assert len(names) == len(set(names)), "A file appears in more than one split!"
    print("Check passed: no image is shared between splits.")


if __name__ == "__main__":
    main()