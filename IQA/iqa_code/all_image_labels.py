import cv2
import os
import re
import numpy as np
import pandas as pd


# =====================================================
# PATHS
# =====================================================

csv_path = r"C:/Users/Vensh Sambs/Desktop/Disaster data/Final_Image_Quality_Dataset.csv"


# CHANGE ONLY THIS FOLDER EACH TIME

image_folder = r"I:/EEE/SEM_6/FYP_EE405/Disaster/generated_MIXED"



# =====================================================
# READ EXISTING CSV
# =====================================================

df = pd.read_csv(csv_path)


# Find starting number automatically

start_num = int(df["Image_Num"].max()) + 1


print("Starting Image Number:", start_num)



# =====================================================
# FEATURE FUNCTIONS
# =====================================================


def get_blur(gray):

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()



def get_brightness(gray):

    return np.mean(gray)



def get_noise(gray):

    blur = cv2.GaussianBlur(
        gray,
        (3,3),
        0
    )

    noise = (
        gray.astype(np.float32)
        -
        blur.astype(np.float32)
    )

    return np.std(noise)



def get_contrast(gray):

    return np.std(gray)



def get_compression(img):

    _, enc = cv2.imencode(
        ".jpg",
        img,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            95
        ]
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

    return np.sum(
        gray > 240
    ) / gray.size



# =====================================================
# LEVEL FUNCTIONS
# =====================================================


def blur_level(v):

    if v > 15:
        return 1
    elif v > 4:
        return 2
    elif v > 2:
        return 3
    else:
        return 4



def brightness_level(v):

    if 100 <= v <= 160:
        return 1
    elif v > 160:
        return 2
    elif v >= 40:
        return 3
    else:
        return 4



def noise_level(v):

    if v < 15:
        return 1
    elif v < 25:
        return 2
    elif v < 38:
        return 3
    else:
        return 4



def contrast_level(v):

    if v > 40:
        return 1
    elif v > 30:
        return 2
    elif v > 15:
        return 3
    else:
        return 4



def compression_level(v):

    if v > 0.35:
        return 1
    elif v > 0.25:
        return 2
    elif v > 0.15:
        return 3
    else:
        return 4



def sharpness_level(v):

    if v > 90:
        return 1
    elif v > 75:
        return 2
    elif v > 65:
        return 3
    else:
        return 4



def exposure_level(v):

    if v < 0.15:
        return 1
    elif v < 0.35:
        return 2
    elif v < 0.6:
        return 3
    else:
        return 4



# =====================================================
# ORIGINAL IMAGE LABEL MAPPING
# =====================================================

visibility_map = {}
quality_map = {}


for _, row in df.iterrows():

    original = row["Name"]

    # image_0001.jpg

    key = os.path.splitext(original)[0]

    visibility_map[key] = row["Visibility"]

    quality_map[key] = row["Quality"]



# =====================================================
# PROCESS GENERATED IMAGES
# =====================================================


rows = []


images = sorted(
    [
        x for x in os.listdir(image_folder)
        if x.lower().endswith(
            (".jpg",".jpeg",".png")
        )
    ]
)


print("Images found:",len(images))



num = start_num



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


    # Extract original image number

    match = re.search(
        r"(image_\d+)",
        image_name
    )


    if match:

        original_key = match.group(1)

    else:

        original_key = ""



    # visibility from original

    visibility = visibility_map.get(
        original_key,
        ""
    )


    # quality from original

    original_quality = quality_map.get(
        original_key,
        0
    )


    # Extract distortion level from filename

    level_match = re.search(
        r"L(\d)",
        image_name
    )


    if level_match:

        distortion_level = int(
            level_match.group(1)
        )

    else:

        distortion_level = 4



    # Quality assignment

    if original_quality == 1 and distortion_level == 1:

        quality = 1

    else:

        quality = 0



    # Type column should remain empty

    img_type = ""



    # calculate features

    blur=get_blur(gray)

    brightness=get_brightness(gray)

    noise=get_noise(gray)

    contrast=get_contrast(gray)

    compression=get_compression(img)

    sharpness=get_sharpness(gray)

    exposure=get_exposure(gray)



    rows.append(
        [
            num,
            image_name,
            visibility,
            quality,
            img_type,

            blur_level(blur),
            brightness_level(brightness),
            noise_level(noise),
            contrast_level(contrast),
            compression_level(compression),
            sharpness_level(sharpness),
            exposure_level(exposure)
        ]
    )


    num += 1



# =====================================================
# ADD TO CSV
# =====================================================


new_df = pd.DataFrame(
    rows,
    columns=df.columns
)


final_df = pd.concat(
    [
        df,
        new_df
    ],
    ignore_index=True
)



new_csv_path = r"C:/Users/Vensh Sambs/Desktop/Disaster data/Final_Image_Quality_Dataset.csv"


final_df.to_csv(
    new_csv_path,
    index=False
)



print("============================")
print("Completed")
print("Added images:",len(rows))
print("New last Image_Num:",num-1)
print("============================")