import os
import copy
import random
import gc

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms

from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# 1. CHANGE ONLY THIS CATEGORY NAME
# ============================================================

CATEGORY = "Scene Context"


# ============================================================
# 2. PATHS
# ============================================================

DATASET_DIR = r"I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset"

OUTPUT_DIR = r"I:\EEE\FYP_EE405\Contextual_Study\Loss function analysis"


# ============================================================
# 3. MODELS AND LOSS FUNCTIONS
# ============================================================

MODELS = [
    "MobileNetV3",
    "ShuffleNetV2"
]

LOSSES = [
    "Cross_Entropy",
    "Weighted_Cross_Entropy",
    "Focal_Loss"
]


# ============================================================
# 4. TRAINING SETTINGS
# ============================================================

IMAGE_SIZE = 224

BATCH_SIZE = 16

MAX_EPOCHS = 40

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 6

FOCAL_GAMMA = 2.0

RANDOM_SEED = 42


# ============================================================
# 5. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)

print("CATEGORY:", CATEGORY)

print("DEVICE:", device)

print("=" * 60)


# ============================================================
# 6. SET RANDOM SEED
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


set_seed(RANDOM_SEED)


# ============================================================
# 7. DATASET PATHS
# ============================================================

train_dir = os.path.join(
    DATASET_DIR,
    "train"
)

validation_dir = os.path.join(
    DATASET_DIR,
    "validation"
)

test_dir = os.path.join(
    DATASET_DIR,
    "test"
)

train_csv = os.path.join(
    DATASET_DIR,
    "train_labels.csv"
)

validation_csv = os.path.join(
    DATASET_DIR,
    "validation_labels.csv"
)

test_csv = os.path.join(
    DATASET_DIR,
    "test_labels.csv"
)


# ============================================================
# 8. CHECK PATHS
# ============================================================

required_paths = [

    train_dir,

    validation_dir,

    test_dir,

    train_csv,

    validation_csv,

    test_csv

]


for path in required_paths:

    if not os.path.exists(path):

        raise FileNotFoundError(

            f"\nPath not found:\n{path}"

        )


# ============================================================
# 9. LOAD CSV FILES
# ============================================================

train_df = pd.read_csv(
    train_csv
)

validation_df = pd.read_csv(
    validation_csv
)

test_df = pd.read_csv(
    test_csv
)


# ============================================================
# 10. FIND IMAGE COLUMN
# ============================================================

IMAGE_COLUMN_CANDIDATES = [

    "Image",

    "image",

    "Image_Name",

    "image_name",

    "Image Name",

    "Filename",

    "filename",

    "File_Name",

    "file_name",

    "File",

    "file"

]


def find_image_column(df):

    for column in IMAGE_COLUMN_CANDIDATES:

        if column in df.columns:

            return column

    raise ValueError(

        "\nImage column not found.\n"

        "Available columns:\n"

        + str(list(df.columns))

    )


IMAGE_COLUMN = find_image_column(
    train_df
)


# ============================================================
# 11. CHECK CATEGORY
# ============================================================

if CATEGORY not in train_df.columns:

    raise ValueError(

        f"\nCategory '{CATEGORY}' was not found.\n\n"

        f"Available columns:\n{list(train_df.columns)}"

    )


# ============================================================
# 12. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]

    )

])


validation_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]

    )

])


# ============================================================
# 13. DATASET CLASS
# ============================================================

class ContextDataset(Dataset):

    def __init__(
        self,
        image_dir,
        dataframe,
        category,
        class_to_index,
        transform=None
    ):

        self.image_dir = image_dir

        self.category = category

        self.class_to_index = class_to_index

        self.transform = transform

        self.df = dataframe.copy()


        # Remove rows without a label

        self.df = self.df.dropna(

            subset=[category]

        ).reset_index(
            drop=True
        )


        # Convert labels to integers

        self.df[category] = (

            self.df[category]
            .astype(int)

        )


    def __len__(self):

        return len(
            self.df
        )


    def __getitem__(self, index):

        row = self.df.iloc[index]


        image_name = str(

            row[IMAGE_COLUMN]

        )


        image_path = os.path.join(

            self.image_dir,

            image_name

        )


        if not os.path.exists(image_path):

            raise FileNotFoundError(

                f"\nImage not found:\n{image_path}"

            )


        image = Image.open(

            image_path

        ).convert("RGB")


        original_label = int(

            row[self.category]

        )


        label = self.class_to_index[

            original_label

        ]


        if self.transform is not None:

            image = self.transform(
                image
            )


        return (

            image,

            torch.tensor(

                label,

                dtype=torch.long

            )

        )


# ============================================================
# 14. FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):

    def __init__(
        self,
        alpha=None,
        gamma=2.0
    ):

        super().__init__()

        self.alpha = alpha

        self.gamma = gamma


    def forward(
        self,
        inputs,
        targets
    ):

        log_prob = F.log_softmax(

            inputs,

            dim=1

        )


        prob = torch.exp(
            log_prob
        )


        target_log_prob = log_prob.gather(

            1,

            targets.unsqueeze(1)

        ).squeeze(1)


        target_prob = prob.gather(

            1,

            targets.unsqueeze(1)

        ).squeeze(1)


        focal_factor = (

            1.0 - target_prob

        ) ** self.gamma


        loss = (

            -target_log_prob
            *
            focal_factor

        )


        if self.alpha is not None:

            alpha_values = self.alpha[

                targets

            ]

            loss = (

                loss
                *
                alpha_values

            )


        return loss.mean()


# ============================================================
# 15. CREATE MODEL
# ============================================================

def create_model(
    model_name,
    num_classes
):


    if model_name == "MobileNetV3":

        model = models.mobilenet_v3_small(

            weights=
            models.MobileNet_V3_Small_Weights.DEFAULT

        )


        model.classifier[3] = nn.Linear(

            model.classifier[3].in_features,

            num_classes

        )


    elif model_name == "ShuffleNetV2":

        model = models.shufflenet_v2_x1_0(

            weights=
            models.ShuffleNet_V2_X1_0_Weights.DEFAULT

        )


        model.fc = nn.Linear(

            model.fc.in_features,

            num_classes

        )


    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )


    return model.to(device)


# ============================================================
# 16. CREATE LOSS
# ============================================================

def create_loss(
    loss_name,
    class_weights
):


    if loss_name == "Cross_Entropy":

        return nn.CrossEntropyLoss()


    elif loss_name == "Weighted_Cross_Entropy":

        return nn.CrossEntropyLoss(

            weight=class_weights

        )


    elif loss_name == "Focal_Loss":

        return FocalLoss(

            alpha=class_weights,

            gamma=FOCAL_GAMMA

        )


    else:

        raise ValueError(
            f"Unknown loss: {loss_name}"
        )


# ============================================================
# 17. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    criterion,
    optimizer,
    loader
):

    model.train()

    total_loss = 0.0

    all_labels = []

    all_predictions = []


    for images, labels in loader:

        images = images.to(device)

        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(

            outputs,

            labels

        )


        loss.backward()


        optimizer.step()


        total_loss += (

            loss.item()
            *
            images.size(0)

        )


        predictions = torch.argmax(

            outputs,

            dim=1

        )


        all_labels.extend(

            labels.detach()
            .cpu()
            .numpy()

        )


        all_predictions.extend(

            predictions.detach()
            .cpu()
            .numpy()

        )


    average_loss = (

        total_loss
        /
        len(loader.dataset)

    )


    accuracy = accuracy_score(

        all_labels,

        all_predictions

    )


    f1 = f1_score(

        all_labels,

        all_predictions,

        average="weighted",

        zero_division=0

    )


    return (

        average_loss,

        accuracy,

        f1

    )


# ============================================================
# 18. VALIDATION FUNCTION
# ============================================================

def validate(
    model,
    criterion,
    loader,
    num_classes
):

    model.eval()

    total_loss = 0.0

    all_labels = []

    all_predictions = []

    all_probabilities = []


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)


            outputs = model(
                images
            )


            loss = criterion(

                outputs,

                labels

            )


            total_loss += (

                loss.item()
                *
                images.size(0)

            )


            probabilities = torch.softmax(

                outputs,

                dim=1

            )


            predictions = torch.argmax(

                outputs,

                dim=1

            )


            all_labels.extend(

                labels.cpu().numpy()

            )


            all_predictions.extend(

                predictions.cpu().numpy()

            )


            all_probabilities.extend(

                probabilities.cpu().numpy()

            )


    average_loss = (

        total_loss
        /
        len(loader.dataset)

    )


    accuracy = accuracy_score(

        all_labels,

        all_predictions

    )


    f1 = f1_score(

        all_labels,

        all_predictions,

        average="weighted",

        zero_division=0

    )


    try:

        probabilities = np.array(

            all_probabilities

        )


        if num_classes == 2:

            auc = roc_auc_score(

                all_labels,

                probabilities[:, 1]

            )

        else:

            auc = roc_auc_score(

                all_labels,

                probabilities,

                multi_class="ovr",

                average="weighted"

            )


    except ValueError:

        auc = np.nan


    return (

        average_loss,

        accuracy,

        f1,

        auc

    )


# ============================================================
# 19. TEST FUNCTION
# ============================================================

def test_model(
    model,
    loader,
    num_classes
):

    model.eval()

    all_labels = []

    all_predictions = []

    all_probabilities = []


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)


            outputs = model(
                images
            )


            probabilities = torch.softmax(

                outputs,

                dim=1

            )


            predictions = torch.argmax(

                outputs,

                dim=1

            )


            all_labels.extend(

                labels.cpu().numpy()

            )


            all_predictions.extend(

                predictions.cpu().numpy()

            )


            all_probabilities.extend(

                probabilities.cpu().numpy()

            )


    probabilities = np.array(

        all_probabilities

    )


    accuracy = accuracy_score(

        all_labels,

        all_predictions

    )


    precision = precision_score(

        all_labels,

        all_predictions,

        average="weighted",

        zero_division=0

    )


    recall = recall_score(

        all_labels,

        all_predictions,

        average="weighted",

        zero_division=0

    )


    f1 = f1_score(

        all_labels,

        all_predictions,

        average="weighted",

        zero_division=0

    )


    try:

        if num_classes == 2:

            auc = roc_auc_score(

                all_labels,

                probabilities[:, 1]

            )

        else:

            auc = roc_auc_score(

                all_labels,

                probabilities,

                multi_class="ovr",

                average="weighted"

            )

    except ValueError:

        auc = np.nan


    return {

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "AUC": auc

    }


# ============================================================
# 20. DETERMINE ALL CLASSES
# ============================================================

all_label_values = sorted(

    set(

        train_df[CATEGORY]
        .dropna()
        .astype(int)
        .tolist()

        +

        validation_df[CATEGORY]
        .dropna()
        .astype(int)
        .tolist()

        +

        test_df[CATEGORY]
        .dropna()
        .astype(int)
        .tolist()

    )

)


num_classes = len(
    all_label_values
)


class_to_index = {

    original_label: index

    for index, original_label

    in enumerate(
        all_label_values
    )

}


print("\n")

print(
    "Original class labels:",
    all_label_values
)

print(
    "Number of classes:",
    num_classes
)


# ============================================================
# 21. CREATE DATASETS
# ============================================================

train_dataset = ContextDataset(

    train_dir,

    train_df,

    CATEGORY,

    class_to_index,

    train_transform

)


validation_dataset = ContextDataset(

    validation_dir,

    validation_df,

    CATEGORY,

    class_to_index,

    validation_transform

)


test_dataset = ContextDataset(

    test_dir,

    test_df,

    CATEGORY,

    class_to_index,

    validation_transform

)


print("\nDataset sizes:")

print(
    "Train      :",
    len(train_dataset)
)

print(
    "Validation :",
    len(validation_dataset)
)

print(
    "Test       :",
    len(test_dataset)
)


# ============================================================
# 22. TRAINING CLASS COUNTS
# ============================================================

mapped_train_labels = [

    class_to_index[int(label)]

    for label in train_dataset.df[CATEGORY]

]


train_class_counts = np.bincount(

    mapped_train_labels,

    minlength=num_classes

)


print("\nTraining class counts:")

for i in range(num_classes):

    print(

        f"Class {all_label_values[i]} : "
        f"{train_class_counts[i]}"

    )


# ============================================================
# 23. CLASS WEIGHTS
# ============================================================

class_weights_np = np.zeros(

    num_classes,

    dtype=np.float32

)


for i in range(num_classes):

    count = train_class_counts[i]


    if count > 0:

        class_weights_np[i] = (

            len(mapped_train_labels)
            /
            (
                num_classes
                *
                count
            )

        )

    else:

        class_weights_np[i] = 0.0


class_weights = torch.tensor(

    class_weights_np,

    dtype=torch.float32

).to(device)


print("\nClass weights:")

print(
    class_weights_np
)


# ============================================================
# 24. DATA LOADERS
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)


validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)


# ============================================================
# 25. OUTPUT FOLDER
# ============================================================

category_output_dir = os.path.join(

    OUTPUT_DIR,

    CATEGORY.replace(
        " ",
        "_"
    )

)


os.makedirs(

    category_output_dir,

    exist_ok=True

)


# ============================================================
# 26. SAVE CLASS INFORMATION
# ============================================================

class_information = []


for i in range(num_classes):

    class_information.append({

        "Model_Class_Index": i,

        "Original_Label": all_label_values[i],

        "Train_Count": train_class_counts[i],

        "Class_Weight": class_weights_np[i]

    })


pd.DataFrame(

    class_information

).to_csv(

    os.path.join(

        category_output_dir,

        "class_distribution.csv"

    ),

    index=False

)


# ============================================================
# 27. MASTER RESULTS FOR THIS CATEGORY
# ============================================================

category_results = []


# ============================================================
# 28. RUN 6 EXPERIMENTS
# ============================================================

for model_name in MODELS:


    for loss_name in LOSSES:


        print("\n\n")

        print("=" * 60)

        print(
            f"CATEGORY : {CATEGORY}"
        )

        print(
            f"MODEL    : {model_name}"
        )

        print(
            f"LOSS     : {loss_name}"
        )

        print("=" * 60)


        # ====================================================
        # RESET RANDOM SEED
        # ====================================================

        set_seed(
            RANDOM_SEED
        )


        # ====================================================
        # EXPERIMENT FOLDER
        # ====================================================

        experiment_dir = os.path.join(

            category_output_dir,

            model_name,

            loss_name

        )


        os.makedirs(

            experiment_dir,

            exist_ok=True

        )


        # ====================================================
        # CREATE MODEL
        # ====================================================

        model = create_model(

            model_name,

            num_classes

        )


        # ====================================================
        # CREATE LOSS
        # ====================================================

        criterion = create_loss(

            loss_name,

            class_weights

        )


        # ====================================================
        # OPTIMIZER
        # ====================================================

        optimizer = optim.Adam(

            model.parameters(),

            lr=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY

        )


        # ====================================================
        # BEST MODEL VARIABLES
        # ====================================================

        best_val_f1 = -np.inf

        best_epoch = 0

        patience_counter = 0

        best_model_state = copy.deepcopy(

            model.state_dict()

        )


        history = []


        # ====================================================
        # EPOCH LOOP
        # ====================================================

        for epoch in range(

            1,

            MAX_EPOCHS + 1

        ):


            train_loss, train_accuracy, train_f1 = (

                train_one_epoch(

                    model,

                    criterion,

                    optimizer,

                    train_loader

                )

            )


            (

                val_loss,

                val_accuracy,

                val_f1,

                val_auc

            ) = validate(

                model,

                criterion,

                validation_loader,

                num_classes

            )


            history.append({

                "Epoch": epoch,

                "Train_Loss": train_loss,

                "Train_Accuracy": train_accuracy,

                "Train_F1": train_f1,

                "Validation_Loss": val_loss,

                "Validation_Accuracy": val_accuracy,

                "Validation_F1": val_f1,

                "Validation_AUC": val_auc

            })


            print(

                f"Epoch {epoch:02d}/"
                f"{MAX_EPOCHS} | "

                f"Train Loss: "
                f"{train_loss:.4f} | "

                f"Train F1: "
                f"{train_f1:.4f} | "

                f"Val Loss: "
                f"{val_loss:.4f} | "

                f"Val F1: "
                f"{val_f1:.4f} | "

                f"Val AUC: "
                f"{val_auc:.4f}"

            )


            # =================================================
            # BEST MODEL
            # =================================================

            if val_f1 > best_val_f1:

                best_val_f1 = val_f1

                best_epoch = epoch

                best_model_state = copy.deepcopy(

                    model.state_dict()

                )

                patience_counter = 0

                print(
                    "   -> Best model updated."
                )


            else:

                patience_counter += 1

                print(

                    f"   -> No improvement "
                    f"({patience_counter}/"
                    f"{EARLY_STOPPING_PATIENCE})"

                )


            # =================================================
            # EARLY STOPPING
            # =================================================

            if (

                patience_counter
                >=
                EARLY_STOPPING_PATIENCE

            ):

                print(
                    "   -> Early stopping."
                )

                break


        # ====================================================
        # SAVE TRAINING HISTORY
        # ====================================================

        pd.DataFrame(

            history

        ).to_csv(

            os.path.join(

                experiment_dir,

                "training_history.csv"

            ),

            index=False

        )


        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        torch.save(

            {

                "model_state_dict":
                    best_model_state,

                "model_name":
                    model_name,

                "category":
                    CATEGORY,

                "loss":
                    loss_name,

                "num_classes":
                    num_classes,

                "class_to_index":
                    class_to_index,

                "best_epoch":
                    best_epoch,

                "best_validation_f1":
                    best_val_f1

            },

            os.path.join(

                experiment_dir,

                "best_model.pth"

            )

        )


        # ====================================================
        # LOAD BEST MODEL
        # ====================================================

        model.load_state_dict(

            best_model_state

        )


        # ====================================================
        # TEST
        # ====================================================

        test_results = test_model(

            model,

            test_loader,

            num_classes

        )


        # ====================================================
        # FINAL RESULT
        # ====================================================

        result = {

            "Category":
                CATEGORY,

            "Model":
                model_name,

            "Loss":
                loss_name,

            "Num_Classes":
                num_classes,

            "Train_Images":
                len(train_dataset),

            "Validation_Images":
                len(validation_dataset),

            "Test_Images":
                len(test_dataset),

            "Best_Epoch":
                best_epoch,

            "Best_Validation_F1":
                best_val_f1,

            "Accuracy":
                test_results["Accuracy"],

            "Precision":
                test_results["Precision"],

            "Recall":
                test_results["Recall"],

            "F1":
                test_results["F1"],

            "AUC":
                test_results["AUC"]

        }


        category_results.append(
            result
        )


        # ====================================================
        # SAVE INDIVIDUAL RESULT
        # ====================================================

        pd.DataFrame(

            [result]

        ).to_csv(

            os.path.join(

                experiment_dir,

                "test_results.csv"

            ),

            index=False

        )


        # ====================================================
        # SAVE CATEGORY RESULTS AFTER EVERY EXPERIMENT
        # ====================================================

        pd.DataFrame(

            category_results

        ).to_csv(

            os.path.join(

                category_output_dir,

                "category_comparison.csv"

            ),

            index=False

        )


        # ====================================================
        # PRINT RESULT
        # ====================================================

        print("\n")

        print("TEST RESULTS")

        print(

            f"Best Epoch : "
            f"{best_epoch}"

        )

        print(

            f"Accuracy   : "
            f"{test_results['Accuracy']:.4f}"

        )

        print(

            f"Precision  : "
            f"{test_results['Precision']:.4f}"

        )

        print(

            f"Recall     : "
            f"{test_results['Recall']:.4f}"

        )

        print(

            f"F1         : "
            f"{test_results['F1']:.4f}"

        )


        if np.isnan(
            test_results["AUC"]
        ):

            print(
                "AUC        : NaN"
            )

        else:

            print(

                f"AUC        : "
                f"{test_results['AUC']:.4f}"

            )


        # ====================================================
        # RELEASE MEMORY
        # ====================================================

        del model

        del criterion

        del optimizer

        del best_model_state

        gc.collect()


        if torch.cuda.is_available():

            torch.cuda.empty_cache()


# ============================================================
# 29. FINAL CATEGORY RESULT
# ============================================================

category_results_df = pd.DataFrame(

    category_results

)


category_results_df.to_csv(

    os.path.join(

        category_output_dir,

        "category_comparison.csv"

    ),

    index=False

)


# ============================================================
# 30. FINAL DISPLAY
# ============================================================

print("\n\n")

print("=" * 60)

print(
    f"ALL 6 EXPERIMENTS COMPLETED FOR: {CATEGORY}"
)

print("=" * 60)


print("\nFinal comparison:\n")


print(

    category_results_df.to_string(
        index=False
    )

)


print("\nResults saved to:")

print(
    category_output_dir
)


print("\nDONE.")