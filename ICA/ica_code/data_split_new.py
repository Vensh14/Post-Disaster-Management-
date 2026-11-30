import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# 1. PATHS
# ============================================================

IMAGE_DIR = r"I:\EEE\FYP_EE405\Contextual_Study\Images"

CSV_PATH = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_0_1_2.csv"

OUTPUT_DIR = r"I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset"


# ============================================================
# 2. SETTINGS
# ============================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# 3. READ CSV
# ============================================================

df = pd.read_csv(CSV_PATH)

print("CSV loaded successfully.")
print("Number of rows:", len(df))

print("\nCSV columns:")
print(df.columns.tolist())


# ============================================================
# 4. FIND IMAGE FILENAME COLUMN
# ============================================================

possible_image_columns = [
    "Image",
    "image",
    "Image Name",
    "image_name",
    "Image_Name",
    "Filename",
    "filename",
    "File Name",
    "file_name",
    "FileName",
    "Name",
    "name"
]

image_column = None

for column in possible_image_columns:
    if column in df.columns:
        image_column = column
        break

if image_column is None:
    raise ValueError(
        "\nCould not automatically find the image filename column.\n"
        "Please check the printed CSV columns and set IMAGE_COLUMN manually."
    )

print("\nImage filename column:", image_column)


# ============================================================
# 5. REMOVE ROWS WITHOUT IMAGE NAME
# ============================================================

df = df.dropna(subset=[image_column]).copy()

df[image_column] = df[image_column].astype(str).str.strip()

print("Rows after removing missing image names:", len(df))


# ============================================================
# 6. CHECK THAT IMAGES EXIST
# ============================================================

existing_rows = []
missing_images = []

for _, row in df.iterrows():

    image_name = row[image_column]

    image_path = os.path.join(IMAGE_DIR, image_name)

    if os.path.isfile(image_path):
        existing_rows.append(row)
    else:
        missing_images.append(image_name)


df = pd.DataFrame(existing_rows)

print("\nImages found:", len(df))
print("Images missing:", len(missing_images))

if missing_images:
    print("\nFirst missing images:")
    for image in missing_images[:20]:
        print(image)


# ============================================================
# 7. CHECK TOTAL NUMBER OF IMAGES
# ============================================================

if len(df) != 792:

    print(
        "\nWARNING:"
        f" Expected 792 images, but found {len(df)} images."
    )

    print(
        "Please check the image filenames and CSV before continuing."
    )


# ============================================================
# 8. CREATE TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# First:
# 70% training
# 30% temporary

train_df, temp_df = train_test_split(
    df,
    test_size=(VALIDATION_RATIO + TEST_RATIO),
    random_state=RANDOM_SEED,
    shuffle=True
)

# From the remaining 30%:
# 50% validation
# 50% test
#
# Therefore:
# 15% validation
# 15% test

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=RANDOM_SEED,
    shuffle=True
)


print("\n================================================")
print("DATASET SPLIT")
print("================================================")

print("Total      :", len(df))
print("Train      :", len(train_df))
print("Validation :", len(validation_df))
print("Test       :", len(test_df))


# ============================================================
# 9. CREATE OUTPUT FOLDERS
# ============================================================

train_dir = os.path.join(OUTPUT_DIR, "train")
validation_dir = os.path.join(OUTPUT_DIR, "validation")
test_dir = os.path.join(OUTPUT_DIR, "test")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(validation_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)


# ============================================================
# 10. COPY IMAGES
# ============================================================

def copy_images(dataframe, destination_folder):

    copied = 0

    for _, row in dataframe.iterrows():

        image_name = row[image_column]

        source_path = os.path.join(
            IMAGE_DIR,
            image_name
        )

        destination_path = os.path.join(
            destination_folder,
            image_name
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        copied += 1

    return copied


print("\nCopying training images...")
train_count = copy_images(train_df, train_dir)

print("Copying validation images...")
validation_count = copy_images(validation_df, validation_dir)

print("Copying test images...")
test_count = copy_images(test_df, test_dir)


# ============================================================
# 11. SAVE CSV FILES FOR EACH SPLIT
# ============================================================

train_csv = os.path.join(
    OUTPUT_DIR,
    "train_labels.csv"
)

validation_csv = os.path.join(
    OUTPUT_DIR,
    "validation_labels.csv"
)

test_csv = os.path.join(
    OUTPUT_DIR,
    "test_labels.csv"
)


train_df.to_csv(
    train_csv,
    index=False
)

validation_df.to_csv(
    validation_csv,
    index=False
)

test_df.to_csv(
    test_csv,
    index=False
)


# ============================================================
# 12. SAVE COMPLETE SPLIT INFORMATION
# ============================================================

split_df = pd.concat(
    [
        train_df.assign(Split="train"),
        validation_df.assign(Split="validation"),
        test_df.assign(Split="test")
    ],
    ignore_index=True
)

split_csv = os.path.join(
    OUTPUT_DIR,
    "dataset_split.csv"
)

split_df.to_csv(
    split_csv,
    index=False
)


# ============================================================
# 13. FINAL RESULT
# ============================================================

print("\n================================================")
print("SPLIT COMPLETED")
print("================================================")

print("Training images   :", train_count)
print("Validation images :", validation_count)
print("Test images       :", test_count)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nCreated files:")

print("train/")
print("validation/")
print("test/")
print("train_labels.csv")
print("validation_labels.csv")
print("test_labels.csv")
print("dataset_split.csv")

print("\nDone.")