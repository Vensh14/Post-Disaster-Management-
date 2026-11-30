import os
import shutil
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms


# ============================================================
# 1. PATHS
# ============================================================

TEST_IMAGE_FOLDER = (
    r"I:\EEE\FYP_EE405\Contextual_Study"
    r"\train_validate_test_dataset\test"
)

TEST_LABELS_CSV = (
    r"I:\EEE\FYP_EE405\Contextual_Study"
    r"\train_validate_test_dataset\test_labels.csv"
)

MODEL_BASE_FOLDER = (
    r"I:\EEE\FYP_EE405\Contextual_Study"
    r"\Loss function analysis"
)

OUTPUT_FOLDER = (
    r"I:\EEE\FYP_EE405\Contextual_Study"
    r"\Error_Analysis_10_Categories"
)


# ============================================================
# 2. ALL 10 CATEGORIES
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
# 3. NUMBER OF CLASSES
# ============================================================

# First 4 categories are binary
# Remaining 6 categories have 3 classes

NUM_CLASSES = {

    "Landslide": 2,
    "fallen_Tree": 2,
    "Struc_Damage": 2,
    "Garbage": 2,

    "Coverage": 3,
    "Visibility": 3,
    "Occlusion": 3,
    "Scene Context": 4,
    "Side": 3,
    "Distance": 3
}


# ============================================================
# 4. BEST LOSS FOR EACH CATEGORY
# ============================================================
#
# IMPORTANT:
# Replace these with YOUR actual selected losses.
#
# Exact folder names:
# Cross_Entropy
# Weighted_Cross_Entropy
# Focal_Loss
# ============================================================

BEST_LOSS = {

    "Landslide": "Focal_Loss",
    "fallen_Tree": "Focal_Loss",
    "Struc_Damage": "Focal_Loss",
    "Garbage": "Weighted_Cross_Entropy",

    "Coverage": "Weighted_Cross_Entropy",
    "Visibility": "Weighted_Cross_Entropy",
    "Occlusion": "Cross_Entropy",
    "Scene Context": "Weighted_Cross_Entropy",
    "Side": "Focal_Loss",
    "Distance": "Focal_Loss"
}


# ============================================================
# 5. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 6. IMAGE TRANSFORMATION
# ============================================================
#
# IMPORTANT:
# This must match your training preprocessing.
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 7. CREATE MOBILENETV3
# ============================================================

def create_model(num_classes):

    model = models.mobilenet_v3_small(
        weights=None
    )

    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        in_features,
        num_classes
    )

    return model


# ============================================================
# 8. LOAD MODEL
# ============================================================

def load_model(model_path, num_classes):

    model = create_model(
        num_classes
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    # --------------------------------------------------------
    # Check checkpoint format
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        else:

            state_dict = checkpoint

        # ----------------------------------------------------
        # Remove "module." if DataParallel was used
        # ----------------------------------------------------

        clean_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):

                key = key[7:]

            clean_state_dict[key] = value

        model.load_state_dict(
            clean_state_dict
        )

    else:

        model = checkpoint


    model = model.to(device)

    model.eval()

    return model


# ============================================================
# 9. FIND IMAGE
# ============================================================

def find_image(image_name):

    # Try direct path first

    direct_path = os.path.join(
        TEST_IMAGE_FOLDER,
        image_name
    )

    if os.path.exists(direct_path):

        return direct_path


    # Search subfolders if necessary

    for root, dirs, files in os.walk(
        TEST_IMAGE_FOLDER
    ):

        if image_name in files:

            return os.path.join(
                root,
                image_name
            )


    return None


# ============================================================
# 10. CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


for category in CATEGORIES:

    category_folder = os.path.join(
        OUTPUT_FOLDER,
        category
    )

    # --------------------------------------------------------
    # Binary categories
    # --------------------------------------------------------

    if NUM_CLASSES[category] == 2:

        result_types = [
            "TP",
            "TN",
            "FP",
            "FN"
        ]

    # --------------------------------------------------------
    # Multi-class categories
    # --------------------------------------------------------

    else:

        result_types = [
            "Correct",
            "Misclassified"
        ]


    for result_type in result_types:

        os.makedirs(
            os.path.join(
                category_folder,
                result_type
            ),
            exist_ok=True
        )


# ============================================================
# 11. READ TEST LABELS
# ============================================================

df = pd.read_csv(
    TEST_LABELS_CSV
)


print()
print("=" * 70)
print("TEST DATA")
print("=" * 70)

print(
    "Number of test images:",
    len(df)
)

print()


# ============================================================
# 12. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Image_Name"
] + CATEGORIES


missing_columns = [

    column

    for column in required_columns

    if column not in df.columns
]


if len(missing_columns) > 0:

    print(
        "ERROR: Missing columns:"
    )

    print(
        missing_columns
    )

    raise ValueError(
        "Required columns are missing from CSV."
    )


# ============================================================
# 13. SUMMARY STORAGE
# ============================================================

overall_summary = []


# ============================================================
# 14. PROCESS ALL 10 CATEGORIES
# ============================================================

for category in CATEGORIES:

    print()
    print("=" * 70)

    print(
        "CATEGORY:",
        category
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Number of classes
    # --------------------------------------------------------

    num_classes = NUM_CLASSES[
        category
    ]


    # --------------------------------------------------------
    # Selected loss
    # --------------------------------------------------------

    loss_name = BEST_LOSS[
        category
    ]


    print(
        "Number of classes:",
        num_classes
    )

    print(
        "Selected loss:",
        loss_name
    )


    # --------------------------------------------------------
    # Model path
    # --------------------------------------------------------

    model_path = os.path.join(

        MODEL_BASE_FOLDER,

        category,

        "MobileNetV3",

        loss_name,

        "best_model.pth"
    )


    print(
        "Model path:",
        model_path
    )


    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not os.path.exists(
        model_path
    ):

        print(
            "ERROR: Model not found!"
        )

        continue


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    try:

        model = load_model(
            model_path,
            num_classes
        )

    except Exception as e:

        print(
            "ERROR loading model:"
        )

        print(e)

        continue


    # --------------------------------------------------------
    # Result storage
    # --------------------------------------------------------

    results = []


    # Counters

    if num_classes == 2:

        TP = 0
        TN = 0
        FP = 0
        FN = 0

    else:

        correct = 0
        misclassified = 0


    # ========================================================
    # PROCESS TEST IMAGES
    # ========================================================

    for _, row in df.iterrows():

        # ----------------------------------------------------
        # Image name
        # ----------------------------------------------------

        image_name = str(
            row["Image_Name"]
        )


        # ----------------------------------------------------
        # Actual label
        # ----------------------------------------------------

        try:

            actual = int(
                row[category]
            )

        except:

            print(
                "Invalid label:",
                image_name,
                category
            )

            continue


        # ----------------------------------------------------
        # Find image
        # ----------------------------------------------------

        image_path = find_image(
            image_name
        )


        if image_path is None:

            print(
                "Image not found:",
                image_name
            )

            continue


        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as e:

            print(
                "Cannot open:",
                image_name
            )

            print(e)

            continue


        # ----------------------------------------------------
        # Transform
        # ----------------------------------------------------

        input_tensor = transform(
            image
        )

        input_tensor = (
            input_tensor
            .unsqueeze(0)
            .to(device)
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(
                input_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )

            predicted = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence = probabilities[
                0,
                predicted
            ].item()


        # ====================================================
        # BINARY CATEGORY
        # ====================================================

        if num_classes == 2:

            if actual == 1 and predicted == 1:

                result_type = "TP"

                TP += 1


            elif actual == 0 and predicted == 0:

                result_type = "TN"

                TN += 1


            elif actual == 0 and predicted == 1:

                result_type = "FP"

                FP += 1


            else:

                result_type = "FN"

                FN += 1


        # ====================================================
        # MULTI-CLASS CATEGORY
        # ====================================================

        else:

            if actual == predicted:

                result_type = "Correct"

                correct += 1

            else:

                result_type = "Misclassified"

                misclassified += 1


        # ----------------------------------------------------
        # Destination
        # ----------------------------------------------------

        destination_folder = os.path.join(

            OUTPUT_FOLDER,

            category,

            result_type
        )


        destination_path = os.path.join(

            destination_folder,

            image_name
        )


        # ----------------------------------------------------
        # Copy image
        # ----------------------------------------------------

        shutil.copy2(

            image_path,

            destination_path
        )


        # ----------------------------------------------------
        # Save prediction information
        # ----------------------------------------------------

        results.append({

            "Image_Name":
                image_name,

            "Actual":
                actual,

            "Predicted":
                predicted,

            "Confidence":
                round(
                    confidence,
                    4
                ),

            "Result_Type":
                result_type

        })


    # ========================================================
    # SAVE CATEGORY CSV
    # ========================================================

    result_df = pd.DataFrame(
        results
    )


    csv_path = os.path.join(

        OUTPUT_FOLDER,

        category,

        "prediction_analysis.csv"
    )


    result_df.to_csv(

        csv_path,

        index=False
    )


    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print()

    if num_classes == 2:

        total = (
            TP +
            TN +
            FP +
            FN
        )

        accuracy = (
            (TP + TN) / total
            if total > 0
            else 0
        )


        print(
            "TP:",
            TP
        )

        print(
            "TN:",
            TN
        )

        print(
            "FP:",
            FP
        )

        print(
            "FN:",
            FN
        )

        print(
            "Total:",
            total
        )

        print(
            f"Accuracy: {accuracy:.4f}"
        )


        overall_summary.append({

            "Category":
                category,

            "Loss":
                loss_name,

            "TP":
                TP,

            "TN":
                TN,

            "FP":
                FP,

            "FN":
                FN,

            "Correct":
                TP + TN,

            "Misclassified":
                FP + FN,

            "Accuracy":
                round(
                    accuracy,
                    4
                )

        })


    else:

        total = (
            correct +
            misclassified
        )

        accuracy = (
            correct / total
            if total > 0
            else 0
        )


        print(
            "Correct:",
            correct
        )

        print(
            "Misclassified:",
            misclassified
        )

        print(
            "Total:",
            total
        )

        print(
            f"Accuracy: {accuracy:.4f}"
        )


        overall_summary.append({

            "Category":
                category,

            "Loss":
                loss_name,

            "TP":
                "",

            "TN":
                "",

            "FP":
                "",

            "FN":
                "",

            "Correct":
                correct,

            "Misclassified":
                misclassified,

            "Accuracy":
                round(
                    accuracy,
                    4
                )

        })


    print()

    print(
        "Saved:",
        os.path.join(
            OUTPUT_FOLDER,
            category
        )
    )


    # --------------------------------------------------------
    # Free model memory
    # --------------------------------------------------------

    del model

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# 15. SAVE OVERALL SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    overall_summary
)


summary_path = os.path.join(

    OUTPUT_FOLDER,

    "overall_error_analysis.csv"
)


summary_df.to_csv(

    summary_path,

    index=False
)


# ============================================================
# 16. FINISHED
# ============================================================

print()
print("=" * 70)

print(
    "10-CATEGORY ERROR ANALYSIS COMPLETED"
)

print("=" * 70)

print()

print(
    "Results saved to:"
)

print(
    OUTPUT_FOLDER
)

print()

print(
    "Overall summary:"
)

print(
    summary_df.to_string(
        index=False
    )
)