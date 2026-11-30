import cv2
import numpy as np
import pandas as pd
import os


# =====================================================
# PATHS
# =====================================================

image_folder = r"I:\EEE\SEM_6\FYP_EE405\Disaster\Disaster_Images"

csv_path = r"C:\Users\Vensh Sambs\Desktop\Disaster data\Image_lables.csv"

output_csv = r"C:\Users\Vensh Sambs\Desktop\Disaster data\Image_lables_updated.csv"


# =====================================================
# READ CSV
# =====================================================

df = pd.read_csv(csv_path)


# =====================================================
# FEATURE CALCULATION
# =====================================================


# Blur

def get_blur(gray):

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()



# Brightness

def get_brightness(gray):

    return np.mean(gray)



# Noise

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



# Contrast

def get_contrast(gray):

    return np.std(gray)



# Compression

def get_compression(img):

    _, encoded = cv2.imencode(
        ".jpg",
        img,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            95
        ]
    )

    size = len(encoded)

    pixels = (
        img.shape[0]
        *
        img.shape[1]
    )

    return size / pixels



# Sharpness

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
        np.sqrt(
            gx**2 + gy**2
        )
    )



# Exposure

def get_exposure(gray):

    over = np.sum(
        gray > 240
    )

    under = np.sum(
        gray < 15
    )

    return (
        over + under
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

    elif 40 <= v < 100:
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
# PROCESS IMAGES
# =====================================================


print("Processing images...")


for i in range(len(df)):


    image_name = df.loc[i, "Name"]


    image_path = os.path.join(
        image_folder,
        image_name
    )


    img = cv2.imread(
        image_path
    )


    if img is None:

        print(
            "Cannot read:",
            image_name
        )

        continue



    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )


    # Calculate features

    blur = get_blur(gray)

    brightness = get_brightness(gray)

    noise = get_noise(gray)

    contrast = get_contrast(gray)

    compression = get_compression(img)

    sharpness = get_sharpness(gray)

    exposure = get_exposure(gray)



    # Update only feature columns

    df.loc[i,"Blur"] = blur_level(blur)

    df.loc[i,"Brightness"] = brightness_level(brightness)

    df.loc[i,"Noise"] = noise_level(noise)

    df.loc[i,"Contrast"] = contrast_level(contrast)

    df.loc[i,"Compression"] = compression_level(compression)

    df.loc[i,"Sharpness"] = sharpness_level(sharpness)

    df.loc[i,"Exposure"] = exposure_level(exposure)



    if (i+1)%100 == 0:

        print(
            i+1,
            "images completed"
        )



# =====================================================
# SAVE RESULT
# =====================================================


df.to_csv(
    output_csv,
    index=False
)


print("\n================================")
print("Completed Successfully")
print("Saved:")
print(output_csv)
print("================================")