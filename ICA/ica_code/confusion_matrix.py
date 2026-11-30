import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


# ============================================================
# 1. PATHS
# ============================================================

BASE_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\Loss function analysis"

CSV_PATH = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_0_1_2.csv"

DATASET_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset"

TEST_FOLDER = os.path.join(DATASET_FOLDER, "test")


# ============================================================
# 2. CATEGORIES
# ============================================================

CATEGORIES = [
    "Landslide",
    "fallen_Tree",
    "Struc_Damage",
    "Garbage",
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context",
    "Side",
    "Distance"
]


# ============================================================
# 3. MODELS
# ============================================================

MODELS = [
    "MobileNetV3",
    "ShuffleNetV2"
]


# ============================================================
# 4. LOSS FUNCTIONS
# ============================================================

LOSSES = [
    "Cross_Entropy",
    "Weighted_Cross_Entropy",
    "Focal_Loss"
]


# ============================================================
# 5. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ============================================================
# 6. IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ============================================================
# 7. DATASET
# ============================================================

class ContextDataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_folder,
        label_column,
        transform=None
    ):

        self.dataframe = dataframe.reset_index(drop=True)
        self.image_folder = image_folder
        self.label_column = label_column
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_name = row["Image_Name"]

        label = int(
            row[self.label_column]
        )

        image_path = os.path.join(
            self.image_folder,
            image_name
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label


# ============================================================
# 8. CREATE MODEL
# ============================================================

def create_model(
    model_name,
    num_classes
):

    if model_name == "MobileNetV3":

        model = models.mobilenet_v3_small(
            weights=None
        )

        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features,
            num_classes
        )


    elif model_name == "ShuffleNetV2":

        model = models.shufflenet_v2_x1_0(
            weights=None
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )


    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )


    return model


# ============================================================
# 9. LOAD MODEL
# ============================================================

def load_model(
    model_path,
    model_name,
    num_classes
):

    model = create_model(
        model_name,
        num_classes
    )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )


    # --------------------------------------------------------
    # Checkpoint contains model_state_dict
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )


    # --------------------------------------------------------
    # Checkpoint directly contains state_dict
    # --------------------------------------------------------

    elif isinstance(checkpoint, dict):

        model.load_state_dict(
            checkpoint
        )


    else:

        model.load_state_dict(
            checkpoint.state_dict()
        )


    model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# 10. GET PREDICTIONS
# ============================================================

def get_predictions(
    model,
    dataloader
):

    all_labels = []
    all_predictions = []


    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )


            all_labels.extend(
                labels.numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )


    return (
        np.array(all_labels),
        np.array(all_predictions)
    )


# ============================================================
# 11. SAVE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    class_labels,
    save_folder,
    category,
    model_name,
    loss_name
):

    # --------------------------------------------------------
    # Calculate confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(len(class_labels))
    )


    # --------------------------------------------------------
    # Save numerical confusion matrix
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=class_labels,
        columns=class_labels
    )


    csv_path = os.path.join(
        save_folder,
        "confusion_matrix.csv"
    )


    cm_df.to_csv(
        csv_path
    )


    # --------------------------------------------------------
    # Create heatmap
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 6)
    )


    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels
    )


    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "True Label"
    )


    plt.title(
        f"{category} - {model_name} - {loss_name}"
    )


    plt.tight_layout()


    # --------------------------------------------------------
    # Save heatmap
    # --------------------------------------------------------

    image_path = os.path.join(
        save_folder,
        "confusion_matrix.png"
    )


    plt.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "Saved:",
        image_path
    )


# ============================================================
# 12. READ CSV
# ============================================================

df = pd.read_csv(
    CSV_PATH
)


print("\nCSV columns:")

print(
    df.columns.tolist()
)


# ============================================================
# 13. CHECK IMAGE COLUMN
# ============================================================

if "Image_Name" not in df.columns:

    raise ValueError(
        "Image_Name column was not found in CSV."
    )


# ============================================================
# 14. GET TEST IMAGES
# ============================================================

test_images = set(
    os.listdir(TEST_FOLDER)
)


test_df = df[
    df["Image_Name"].isin(test_images)
].copy()


print(
    "\nNumber of test images:",
    len(test_df)
)


# ============================================================
# 15. PROCESS ALL CATEGORIES
# ============================================================

for category in CATEGORIES:

    print("\n")
    print("=" * 70)

    print(
        "CATEGORY:",
        category
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Check category exists
    # --------------------------------------------------------

    if category not in df.columns:

        print(
            "Category not found in CSV:",
            category
        )

        continue


    # --------------------------------------------------------
    # Remove missing labels
    # --------------------------------------------------------

    category_df = test_df[
        test_df[category].notna()
    ].copy()


    # --------------------------------------------------------
    # Convert labels to integer
    # --------------------------------------------------------

    category_df[category] = (
        category_df[category]
        .astype(int)
    )


    # --------------------------------------------------------
    # Find classes
    # --------------------------------------------------------

    class_values = sorted(
        category_df[category].unique()
    )


    num_classes = len(
        class_values
    )


    print(
        "Classes:",
        class_values
    )

    print(
        "Number of classes:",
        num_classes
    )


    # --------------------------------------------------------
    # Create dataset
    # --------------------------------------------------------

    dataset = ContextDataset(
        category_df,
        TEST_FOLDER,
        category,
        transform
    )


    # --------------------------------------------------------
    # Create dataloader
    # --------------------------------------------------------

    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )


    # ========================================================
    # PROCESS MODELS
    # ========================================================

    for model_name in MODELS:

        print(
            "\nModel:",
            model_name
        )


        # ====================================================
        # PROCESS LOSS FUNCTIONS
        # ====================================================

        for loss_name in LOSSES:

            print(
                "Loss:",
                loss_name
            )


            # ------------------------------------------------
            # Model path
            # ------------------------------------------------

            model_path = os.path.join(
                BASE_FOLDER,
                category,
                model_name,
                loss_name,
                "best_model.pth"
            )


            # ------------------------------------------------
            # Check model
            # ------------------------------------------------

            if not os.path.exists(
                model_path
            ):

                print(
                    "NOT FOUND:",
                    model_path
                )

                continue


            print(
                "Loading:",
                model_path
            )


            # ------------------------------------------------
            # Load model
            # ------------------------------------------------

            try:

                model = load_model(
                    model_path,
                    model_name,
                    num_classes
                )

            except Exception as e:

                print(
                    "ERROR loading model:"
                )

                print(e)

                continue


            # ------------------------------------------------
            # Get predictions
            # ------------------------------------------------

            try:

                y_true, y_pred = (
                    get_predictions(
                        model,
                        dataloader
                    )
                )

            except Exception as e:

                print(
                    "ERROR during prediction:"
                )

                print(e)

                continue


            # ------------------------------------------------
            # Class labels
            # ------------------------------------------------

            class_labels = [
                str(x)
                for x in class_values
            ]


            # ------------------------------------------------
            # Save location
            # ------------------------------------------------

            save_folder = os.path.join(
                BASE_FOLDER,
                category,
                model_name,
                loss_name
            )


            # ------------------------------------------------
            # Save confusion matrix
            # ------------------------------------------------

            save_confusion_matrix(
                y_true,
                y_pred,
                class_labels,
                save_folder,
                category,
                model_name,
                loss_name
            )


print("\n")
print("=" * 70)
print("ALL CONFUSION MATRICES COMPLETED")
print("=" * 70)