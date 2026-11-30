import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================================
# PATHS - CHANGE THESE
# ==========================================================

csv_path = r"I:\EEE\SEM_6\FYP_EE405\Contextual_Study\Context_labeling.csv"

image_folder = r"I:\EEE\SEM_6\FYP_EE405\Contextual_Study\Images"

output_folder = r"I:\EEE\SEM_6\FYP_EE405\Contextual_Study\Context_MobileNet"

# ==========================================================
# READ CSV
# ==========================================================

df = pd.read_csv(csv_path)

print("Total CSV rows:", len(df))

# ==========================================================
# SELECT ONLY LABELED IMAGES
# ==========================================================

context_columns = [
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context",
    "Side",
    "Distance"
]

# Keep rows where all contextual labels exist
labeled_df = df.dropna(subset=context_columns).copy()

print("Labeled images:", len(labeled_df))

# ==========================================================
# CHECK
# ==========================================================

if len(labeled_df) != 250:
    print("WARNING: Expected 250 labeled images.")
    print("Found:", len(labeled_df))

# ==========================================================
# CREATE TRAIN / VALIDATION / TEST
# ==========================================================

# First:
# 250 -> 200 training + 50 temporary

train_df, temp_df = train_test_split(
    labeled_df,
    test_size=50,
    random_state=42,
    shuffle=True
)

# Then:
# 50 -> 30 validation + 20 test

val_df, test_df = train_test_split(
    temp_df,
    test_size=20,
    random_state=42,
    shuffle=True
)

print("\n====================================")
print("DATASET SPLIT")
print("====================================")
print("Training   :", len(train_df))
print("Validation :", len(val_df))
print("Testing    :", len(test_df))

# ==========================================================
# CREATE FOLDERS
# ==========================================================

train_folder = os.path.join(output_folder, "train")
val_folder = os.path.join(output_folder, "validation")
test_folder = os.path.join(output_folder, "test")

os.makedirs(train_folder, exist_ok=True)
os.makedirs(val_folder, exist_ok=True)
os.makedirs(test_folder, exist_ok=True)

# ==========================================================
# FUNCTION TO COPY IMAGES
# ==========================================================

def copy_images(dataframe, destination_folder):

    copied = 0
    missing = 0

    for _, row in dataframe.iterrows():

        image_name = row["Image_Name"]

        source = os.path.join(image_folder, image_name)
        destination = os.path.join(destination_folder, image_name)

        if os.path.exists(source):

            shutil.copy2(source, destination)
            copied += 1

        else:

            print("Missing:", source)
            missing += 1

    print(
        f"{os.path.basename(destination_folder)}: "
        f"{copied} copied, {missing} missing"
    )


# ==========================================================
# COPY IMAGES
# ==========================================================

copy_images(train_df, train_folder)
copy_images(val_df, val_folder)
copy_images(test_df, test_folder)

# ==========================================================
# SAVE CSV FILES
# ==========================================================

train_df.to_csv(
    os.path.join(output_folder, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(output_folder, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(output_folder, "test.csv"),
    index=False
)

print("\n====================================")
print("DATASET CREATION COMPLETED")
print("====================================")
print("Output:", output_folder)