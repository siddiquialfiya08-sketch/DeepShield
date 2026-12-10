import os
import cv2
import torch
import numpy as np
from PIL import Image

from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from model.cnn_model import DeepfakeCNN


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "saved_models/best_model.pth"
OUTPUT_DIR = "results/gradcam"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# LOAD MODEL
# ============================================================

model = DeepfakeCNN(use_frequency=False)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()

print("DeepShield model loaded successfully!")


# ============================================================
# IMAGE TRANSFORM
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
# TARGET FOR FAKE CLASS
# ============================================================

class FakeTarget:
    """
    The model's single output is a logit where:
    positive -> REAL
    negative -> FAKE

    Therefore, for Grad-CAM we use -logit
    so that the explanation focuses on FAKE.
    """

    def __call__(self, model_output):
        return -model_output.squeeze()


# ============================================================
# GENERATE GRAD-CAM
# ============================================================

def generate_gradcam(image_path):

    # --------------------------------------------------------
    # Check file
    # --------------------------------------------------------

    if not os.path.isfile(image_path):
        print("\nERROR: Image not found.")
        print(image_path)
        return

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image = Image.open(image_path).convert("RGB")

    # Original image for visualization
    rgb_img = np.array(image).astype(np.float32) / 255.0

    rgb_img = cv2.resize(
        rgb_img,
        (224, 224)
    )

    # --------------------------------------------------------
    # Prepare input
    # --------------------------------------------------------

    input_tensor = transform(image).unsqueeze(0)

    input_tensor = input_tensor.to(device)

    # IMPORTANT:
    # The EfficientNet backbone is frozen during training.
    # Grad-CAM still needs gradients through the input.
    input_tensor.requires_grad_(True)

    # --------------------------------------------------------
    # Target convolutional layer
    # --------------------------------------------------------

    target_layers = [
        model.backbone.features[-1]
    ]

    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [
        FakeTarget()
    ]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )

    grayscale_cam = grayscale_cam[0]

    # --------------------------------------------------------
    # Create heatmap
    # --------------------------------------------------------

    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True
    )

    # --------------------------------------------------------
    # Save Grad-CAM
    # --------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        "gradcam_result.jpg"
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            input_tensor.detach()
        )

        real_probability = torch.sigmoid(
            output
        ).item()

    fake_probability = 1 - real_probability

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n===================================")
    print("        GRAD-CAM ANALYSIS")
    print("===================================")

    print(
        f"Fake probability : {fake_probability * 100:.2f}%"
    )

    print(
        f"Real probability : {real_probability * 100:.2f}%"
    )

    if fake_probability >= 0.5:
        print("Prediction       : FAKE")
    else:
        print("Prediction       : REAL")

    print("-----------------------------------")

    print("Grad-CAM saved to:")
    print(output_path)

    print("===================================")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    image_path = input(
        "\nEnter the path of a face image: "
    ).strip()

    # Remove quotation marks if pasted
    image_path = image_path.strip('"')

    generate_gradcam(image_path) 