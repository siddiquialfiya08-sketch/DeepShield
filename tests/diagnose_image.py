"""Inspect an image prediction and compare raw-image with optional face-crop inference."""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.predict import get_decision_label, get_transform, load_model, preprocess_image
from preprocessing.face_detector import detect_and_crop_face


def score(model, device, image):
    tensor = preprocess_image(image, get_transform()).to(device)
    with torch.inference_mode():
        probability_real = torch.sigmoid(model(tensor)[0, 0]).item()
    return probability_real, tuple(tensor.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "saved_models/best_model.pth")
    parser.add_argument("--label", choices=("fake", "real"), help="Optional independently known label")
    parser.add_argument("--skip-face-crop", action="store_true")
    args = parser.parse_args()

    image_path = args.image if args.image.is_absolute() else ROOT / args.image
    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    with Image.open(image_path) as opened_image:
        image = opened_image.convert("RGB")

    model, device = load_model(str(model_path))
    raw_probability, input_shape = score(model, device, image)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    print(f"Image: {image_path}")
    print(f"Dimensions: {image.size[0]}x{image.size[1]}; mode=RGB")
    print(f"Ground-truth label: {args.label or 'not provided'}")
    print(f"Checkpoint SHA-256: {digest}")
    print(f"Device: {device}; model input: {input_shape}; transform: resize 224x224 + ImageNet normalization")
    print(f"Raw image: P(Real)={raw_probability:.6f}; label={get_decision_label(raw_probability)}")

    if not args.skip_face_crop:
        image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        face_crop = detect_and_crop_face(image_bgr)
        crop_probability, crop_shape = score(
            model,
            device,
            Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)),
        )
        print(f"Face-cropped image: crop={face_crop.shape[1]}x{face_crop.shape[0]}; input={crop_shape}")
        print(f"Face-cropped score: P(Real)={crop_probability:.6f}; label={get_decision_label(crop_probability)}")


if __name__ == "__main__":
    main()