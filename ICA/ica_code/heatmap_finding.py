import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# 1. PATHS
# ============================================================

BASE_MODEL_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\Loss function analysis"

# Put the images you want to check in this folder
IMAGE_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\train_validate_test_dataset\test"

# Grad-CAM results will be saved here
OUTPUT_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\GradCAM_Results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# 2. DISASTER CATEGORIES
# ============================================================

DISASTER_CATEGORIES = [
    "Landslide",
    "fallen_Tree",
    "Struc_Damage",
    "Garbage"
]


# ============================================================
# 3. MODELS
# ============================================================

MODEL_NAMES = [
    "MobileNetV3",
    "ShuffleNetV2"
]


# ============================================================
# 4. LOSS FUNCTIONS
# ============================================================

LOSS_FUNCTIONS = [
    "Cross_Entropy",
    "Weighted_Cross_Entropy",
    "Focal_Loss"
]


# ============================================================
# 5. DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ============================================================
# 6. IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),

    # ImageNet normalization
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 7. CREATE MODEL
# ============================================================

def create_model(model_name):

    # --------------------------------------------------------
    # MobileNetV3 Small
    # --------------------------------------------------------
    if model_name == "MobileNetV3":

        model = models.mobilenet_v3_small(weights=None)

        # Change final classifier to 2 classes
        in_features = model.classifier[3].in_features
        model.classifier[3] = torch.nn.Linear(in_features, 2)

        # Last convolutional layer for Grad-CAM
        target_layers = [model.features[-1]]

    # --------------------------------------------------------
    # ShuffleNetV2
    # --------------------------------------------------------
    elif model_name == "ShuffleNetV2":

        model = models.shufflenet_v2_x1_0(weights=None)

        # Change final classifier to 2 classes
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, 2)

        # Last convolutional layer for Grad-CAM
        target_layers = [model.conv5]

    else:
        raise ValueError("Unknown model: " + model_name)

    return model, target_layers


# ============================================================
# 8. LOAD TRAINED MODEL
# ============================================================

def load_trained_model(model_name, model_path):

    model, target_layers = create_model(model_name)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    # --------------------------------------------------------
    # Different possible checkpoint formats
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        # Remove "module." if model was trained using DataParallel
        new_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):
                key = key[7:]

            new_state_dict[key] = value

        model.load_state_dict(new_state_dict)

    else:

        model = checkpoint

    model = model.to(device)
    model.eval()

    return model, target_layers


# ============================================================
# 9. PREPARE IMAGE
# ============================================================

def prepare_image(image_path):

    image = Image.open(image_path).convert("RGB")

    # Resize image for visualization
    image_resized = image.resize((224, 224))

    # Convert to numpy
    rgb_image = np.array(image_resized).astype(np.float32) / 255.0

    # Prepare model input
    input_tensor = transform(image).unsqueeze(0).to(device)

    return image_resized, rgb_image, input_tensor


# ============================================================
# 10. GENERATE GRAD-CAM
# ============================================================

def generate_gradcam(
        model,
        target_layers,
        input_tensor,
        rgb_image):

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[0][predicted_class].item()


    # --------------------------------------------------------
    # We are interested in class 1 = Disaster Present
    # --------------------------------------------------------

    target_class = 1

    targets = [
        ClassifierOutputTarget(target_class)
    ]


    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )

    grayscale_cam = grayscale_cam[0]


    # --------------------------------------------------------
    # Create overlay
    # --------------------------------------------------------

    visualization = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True
    )


    return (
        predicted_class,
        confidence,
        grayscale_cam,
        visualization
    )


# ============================================================
# 11. SAVE RESULT
# ============================================================

def save_result(
        original_image,
        grayscale_cam,
        visualization,
        category,
        model_name,
        loss_name,
        predicted_class,
        confidence,
        image_name,
        save_folder):


    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )


    # --------------------------------------------------------
    # Original
    # --------------------------------------------------------

    axes[0].imshow(original_image)

    axes[0].set_title(
        "Original Image"
    )

    axes[0].axis("off")


    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    axes[1].imshow(
        grayscale_cam,
        cmap="jet"
    )

    axes[1].set_title(
        "Grad-CAM Heatmap"
    )

    axes[1].axis("off")


    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    axes[2].imshow(visualization)

    prediction_text = (
        "YES"
        if predicted_class == 1
        else "NO"
    )

    axes[2].set_title(
        f"{model_name}\n"
        f"Prediction: {prediction_text}\n"
        f"Confidence: {confidence * 100:.2f}%"
    )

    axes[2].axis("off")


    # --------------------------------------------------------
    # Main title
    # --------------------------------------------------------

    fig.suptitle(
        f"{category} | {model_name} | {loss_name}",
        fontsize=14
    )


    plt.tight_layout()


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    base_name = os.path.splitext(image_name)[0]

    save_path = os.path.join(
        save_folder,
        base_name + "_GradCAM.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 12. FIND ALL TEST IMAGES
# ============================================================

def get_test_images(folder):

    image_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    )

    image_paths = []

    for root, dirs, files in os.walk(folder):

        for file in files:

            if file.lower().endswith(image_extensions):

                image_paths.append(
                    os.path.join(root, file)
                )

    return image_paths


# ============================================================
# 13. GET TEST IMAGES
# ============================================================

test_images = get_test_images(IMAGE_FOLDER)

print()
print("Number of test images:", len(test_images))
print()


# ============================================================
# 14. MAIN LOOP
# ============================================================

for category in DISASTER_CATEGORIES:

    print("=" * 70)
    print("CATEGORY:", category)
    print("=" * 70)


    for model_name in MODEL_NAMES:

        print()
        print("Model:", model_name)


        for loss_name in LOSS_FUNCTIONS:

            print("Loss:", loss_name)


            # ------------------------------------------------
            # Model path
            # ------------------------------------------------

            model_path = os.path.join(
                BASE_MODEL_FOLDER,
                category,
                model_name,
                loss_name,
                "best_model.pth"
            )


            # ------------------------------------------------
            # Check model exists
            # ------------------------------------------------

            if not os.path.exists(model_path):

                print(
                    "Model not found:",
                    model_path
                )

                continue


            # ------------------------------------------------
            # Output folder
            # ------------------------------------------------

            save_folder = os.path.join(
                OUTPUT_FOLDER,
                category,
                model_name,
                loss_name
            )

            os.makedirs(
                save_folder,
                exist_ok=True
            )


            # ------------------------------------------------
            # Load model
            # ------------------------------------------------

            try:

                model, target_layers = load_trained_model(
                    model_name,
                    model_path
                )

            except Exception as e:

                print(
                    "Error loading model:",
                    e
                )

                continue


            # ------------------------------------------------
            # Process every image
            # ------------------------------------------------

            for image_path in test_images:

                image_name = os.path.basename(
                    image_path
                )

                try:

                    (
                        original_image,
                        rgb_image,
                        input_tensor

                    ) = prepare_image(
                        image_path
                    )


                    (
                        predicted_class,
                        confidence,
                        grayscale_cam,
                        visualization

                    ) = generate_gradcam(
                        model,
                        target_layers,
                        input_tensor,
                        rgb_image
                    )


                    save_result(
                        original_image,
                        grayscale_cam,
                        visualization,
                        category,
                        model_name,
                        loss_name,
                        predicted_class,
                        confidence,
                        image_name,
                        save_folder
                    )


                except Exception as e:

                    print(
                        "Error with image:",
                        image_name
                    )

                    print(e)


            print(
                "Saved to:",
                save_folder
            )


            # Free GPU memory
            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ============================================================
# 15. FINISHED
# ============================================================

print()
print("=" * 70)
print("GRAD-CAM GENERATION COMPLETED")
print("=" * 70)