import cv2
import os
import re
import numpy as np
import pandas as pd

# ======================================================
# SELECT FEATURE
# ======================================================

selected_feature = "brightness"

# Available features
features = [
    "blur",
    "brightness",
    "noise",
    "contrast",
    "compression",
    "sharpness",
    "exposure",
    "MIXED"
]

if selected_feature not in features:
    raise ValueError("Invalid feature selected.")

# ======================================================
# PATHS
# ======================================================

base_folder = r"I:\EEE\SEM_6\FYP_EE405\Disaster"

image_folder = os.path.join(
    base_folder,
    f"generated_{selected_feature}"
)

csv_file = os.path.join(
    base_folder,
    f"generated_{selected_feature}.csv"
)

summary_csv = os.path.join(
    base_folder,
    f"generated_{selected_feature}_summary.csv"
)

# ======================================================
# FEATURE FUNCTIONS
# ======================================================

def blur_value(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def brightness_value(gray):
    return np.mean(gray)


def noise_value(gray):

    smooth = cv2.GaussianBlur(gray, (3,3), 0)

    noise = gray.astype(np.float32) - smooth.astype(np.float32)

    return np.std(noise)


def contrast_value(gray):
    return np.std(gray)


def compression_value(img):

    _, enc = cv2.imencode(
        ".jpg",
        img,
        [cv2.IMWRITE_JPEG_QUALITY,95]
    )

    return len(enc) / (img.shape[0] * img.shape[1])


def sharpness_value(gray):

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)

    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)

    return np.mean(np.sqrt(gx**2 + gy**2))


def exposure_value(gray):

    return np.sum(gray > 240) / gray.size


functions = {

    "blur": blur_value,
    "brightness": brightness_value,
    "noise": noise_value,
    "contrast": contrast_value,
    "compression": compression_value,
    "sharpness": sharpness_value,
    "exposure": exposure_value

}

# ======================================================
# READ IMAGES
# ======================================================

images = sorted([

    x for x in os.listdir(image_folder)

    if x.lower().endswith((".jpg",".jpeg",".png"))

])

print("Images found:", len(images))

results = []

# ======================================================
# PROCESS
# ======================================================

for image_name in images:

    path = os.path.join(
        image_folder,
        image_name
    )

    img = cv2.imread(path)

    if img is None:
        continue

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # -------------------------------------
    # Get level from filename
    # -------------------------------------

    m = re.search(r"_L([1-4])", image_name)

    if m:

        level = int(m.group(1))

    else:

        level = 0

    # -------------------------------------
    # Image name without extension
    # -------------------------------------

    image_id = os.path.splitext(image_name)[0]

    # -------------------------------------
    # Calculate selected feature only
    # -------------------------------------

    value = functions[selected_feature](gray if selected_feature != "compression" else img)

    results.append({

        "Image_Name": image_id,

        "Feature": selected_feature,

        "Level": level,

        "Feature_Value": round(float(value),4)

    })

# ======================================================
# SAVE FEATURE VALUES
# ======================================================

df = pd.DataFrame(results)

df.to_csv(
    csv_file,
    index=False
)

print("Saved:", csv_file)

# ======================================================
# SUMMARY
# ======================================================

summary = (

    df.groupby("Level")["Feature_Value"]

    .agg(

        Count="count",

        Minimum="min",

        Maximum="max",

        Mean="mean",

        Median="median",

        Std="std"

    )

    .reset_index()

)

summary.to_csv(
    summary_csv,
    index=False
)

print("Saved:", summary_csv)

print("\nDone.")