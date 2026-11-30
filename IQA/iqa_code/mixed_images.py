import cv2
import os
import re
import numpy as np
import pandas as pd


# ======================================================
# PATH
# ======================================================

image_folder = r"I:\EEE\SEM_6\FYP_EE405\Disaster\generated_MIXED"

csv_file = r"I:\EEE\SEM_6\FYP_EE405\Disaster\generated_MIXED.csv"


# ======================================================
# FEATURE FUNCTIONS
# ======================================================

def get_blur(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def get_brightness(gray):
    return np.mean(gray)


def get_noise(gray):

    smooth = cv2.GaussianBlur(
        gray,
        (3,3),
        0
    )

    noise = gray.astype(np.float32)-smooth.astype(np.float32)

    return np.std(noise)


def get_contrast(gray):
    return np.std(gray)


def get_compression(img):

    _, enc = cv2.imencode(
        ".jpg",
        img,
        [cv2.IMWRITE_JPEG_QUALITY,95]
    )

    return len(enc)/(img.shape[0]*img.shape[1])


def get_sharpness(gray):

    gx = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1,
        0
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0,
        1
    )

    return np.mean(
        np.sqrt(gx**2 + gy**2)
    )


def get_exposure(gray):

    return np.sum(gray > 240)/gray.size



# ======================================================
# READ IMAGES
# ======================================================

images = [

    f for f in os.listdir(image_folder)

    if f.lower().endswith(
        (".jpg",".jpeg",".png")
    )

]


print("Images found:",len(images))


results=[]


# ======================================================
# PROCESS
# ======================================================

for image_name in images:


    path=os.path.join(
        image_folder,
        image_name
    )


    img=cv2.imread(path)


    if img is None:
        continue



    gray=cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )


    # ------------------------------
    # Extract level from filename
    # ------------------------------

    match=re.search(
        r"_L([1-4])",
        image_name
    )


    if match:

        level=int(match.group(1))

    else:

        level=0



    image_id=os.path.splitext(
        image_name
    )[0]



    # ------------------------------
    # Calculate all features
    # ------------------------------

    results.append({

        "Image_Name":image_id,

        "Level":level,

        "Blur":round(get_blur(gray),4),

        "Brightness":round(get_brightness(gray),4),

        "Noise":round(get_noise(gray),4),

        "Contrast":round(get_contrast(gray),4),

        "Compression":round(get_compression(img),6),

        "Sharpness":round(get_sharpness(gray),4),

        "Exposure":round(get_exposure(gray),6)

    })



# ======================================================
# SAVE CSV
# ======================================================


df=pd.DataFrame(results)


df.to_csv(
    csv_file,
    index=False
)


print("==============================")
print("Feature calculation completed")
print("Saved:")
print(csv_file)
print("Total images:",len(df))
print("==============================")