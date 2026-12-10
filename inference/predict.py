"""
Single-image and video inference: load model, same preprocessing as training, output Real/Fake + confidence.
Run from project root: python -m inference.predict path/to/image.jpg
"""

import os
import sys

import torch
from PIL import Image
from torchvision import transforms

# Allow running from project root or from inference/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.cnn_model import DeepfakeCNN

# Match training preprocessing (dataset.py)
IMAGE_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def load_model(model_path="saved_models/best_model.pth", device=None):
    """Load trained DeepfakeCNN from checkpoint."""
    if device is None:
        device = _get_device()
    model = DeepfakeCNN().to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, device


def preprocess_image(image_input, transform=None):
    """
    image_input: path (str), PIL Image, or numpy array (BGR/RGB).
    Returns: tensor (1, 3, 224, 224) on CPU (call .to(device) before model).
    """
    if transform is None:
        transform = get_transform()

    if isinstance(image_input, str):
        pil = Image.open(image_input).convert("RGB")
    elif hasattr(image_input, "convert"):
        pil = image_input.convert("RGB") if image_input.mode != "RGB" else image_input
    else:
        import numpy as np
        arr = image_input if isinstance(image_input, np.ndarray) else np.array(image_input)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        pil = Image.fromarray(arr)
    tensor = transform(pil).unsqueeze(0)
    return tensor


def predict(model, image_tensor, device):
    """
    Run model forward; image_tensor shape (1, 3, 224, 224).
    Returns: label ("Real" or "Fake"), confidence in [0, 1].
    """
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        logit = model(image_tensor)[0, 0].item()
    prob = torch.sigmoid(torch.tensor(logit)).item()
    if abs(prob - 0.5) < 0.15:
        label = "Needs Human Review"
    else:
        label = "Real" if prob >= 0.5 else "Fake"
    confidence = prob if prob >= 0.5 else (1.0 - prob)
    return label, confidence


def get_confidence_status(prob_real: float):
    """Return a human-readable certainty level for a probability value."""
    prob_real = float(prob_real)
    margin = abs(prob_real - 0.5)
    if margin >= 0.4:
        return "High certainty"
    if margin >= 0.2:
        return "Medium certainty"
    return "Low certainty — human review recommended"


def aggregate_video_scores(frame_scores, decision_threshold=0.5, review_boundary=0.15):
    """Combine average score, frame variance, and suspicious-frame count into a safer video verdict."""
    scores = [float(v) for v in frame_scores]
    if not scores:
        return {"label": "Needs Human Review", "prob_real": 0.0, "confidence": 0.0, "review_required": True}

    mean_score = sum(scores) / len(scores)
    variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
    suspicious_count = sum(1 for s in scores if s < decision_threshold)
    review_required = abs(mean_score - 0.5) < review_boundary or variance > 0.12 or suspicious_count > 0.45 * len(scores)

    if review_required:
        label = "Needs Human Review"
        confidence = max(0.0, 1.0 - abs(mean_score - 0.5) * 2.0)
    elif mean_score >= decision_threshold:
        label = "Real"
        confidence = mean_score if mean_score >= 0.5 else (1.0 - mean_score)
    else:
        label = "Fake"
        confidence = (1.0 - mean_score) if mean_score < 0.5 else mean_score

    return {
        "label": label,
        "prob_real": mean_score,
        "confidence": round(confidence, 4),
        "review_required": review_required,
        "suspicious_frames": suspicious_count,
        "variance": variance,
    }


def needs_human_review(prob_real: float, boundary: float = 0.15) -> bool:
    """Return True when the model is close to the 50/50 decision boundary."""
    return abs(float(prob_real) - 0.5) < boundary


def get_decision_label(prob_real: float, boundary: float = 0.15):
    """Return either Real/Fake or a review-needed label when the prediction is not decisive."""
    if needs_human_review(prob_real, boundary):
        return "Needs Human Review"
    return "Real" if float(prob_real) >= 0.5 else "Fake"


def build_prediction_explanation(label, confidence, prob_real):
    """Translate model probability into plain-language reasoning."""
    prob_real = float(prob_real)
    status = get_confidence_status(prob_real)
    review_required = needs_human_review(prob_real)
    if review_required:
        summary = (
            f"The model is close to the decision boundary, so this result should be treated as a human-review case. "
            f"The real score is {prob_real:.1%}, which is very close to the 50% cutoff. "
            f"The overall confidence is {confidence:.1%}, and the model certainty is {status.lower()}. "
            f"Because the prediction is borderline, a human inspection is recommended before making a final conclusion."
        )
    elif label == "Real":
        summary = (
            f"This looks real because the model gave it a real score of {prob_real:.1%}. "
            f"That is above the normal cut-off, so it thinks the face looks genuine. "
            f"The overall confidence is {confidence:.1%}. "
            f"The model certainty is {status.lower()}."
        )
    else:
        summary = (
            f"This looks fake because the model gave it a real score of {prob_real:.1%}. "
            f"That is below the normal cut-off, so it thinks the face looks manipulated. "
            f"The overall confidence is {confidence:.1%}. "
            f"The model certainty is {status.lower()}."
        )
    return {
        "summary": summary,
        "evidence": [
            f"Real score: {prob_real:.2%}",
            f"Fake score: {(1.0 - prob_real):.2%}",
            "Decision cutoff: 50%",
            f"Certainty: {status}",
            "Human review needed: true" if review_required else "Human review needed: false",
        ],
    }


def build_video_explanation(label, prob_real, confidence, frame_results=None, suspicious_frames=None, frames_analyzed=0, threshold=0.5):
    """Translate the video-level score into a simple, readable explanation."""
    frame_results = frame_results or []
    suspicious_frames = suspicious_frames or []
    real_votes = sum(1 for item in frame_results if item.get("label") == "Real")
    fake_votes = sum(1 for item in frame_results if item.get("label") == "Fake")

    if suspicious_frames:
        strongest = suspicious_frames[0]
        suspicious_text = (
            f"The strongest suspicious moment was frame {strongest.get('frame_idx', 0)} at "
            f"{strongest.get('timestamp', 0.0):.2f}s, where the model saw a much lower real score."
        )
    else:
        suspicious_text = "The model mostly relied on the overall pattern across the video."

    status = get_confidence_status(prob_real)
    review_required = needs_human_review(prob_real)
    if review_required:
        summary = (
            f"This video is close to the decision boundary, so it should be treated as a human-review case. "
            f"The model saw an average real score of {prob_real:.1%}, which is very close to the 50% cutoff. "
            f"Across {frames_analyzed} sampled frames, the evidence is mixed, and {suspicious_text.lower()} "
            f"The model certainty is {status.lower()}, so a human inspection is recommended before making a final call."
        )
    elif label == "Real":
        summary = (
            f"This video looks real overall because the model saw an average real score of {prob_real:.1%}. "
            f"Across {frames_analyzed} sampled frames, more frames looked real than fake. "
            f"{suspicious_text} "
            f"The model certainty is {status.lower()}."
        )
    else:
        summary = (
            f"This video looks fake because the model saw an average real score of {prob_real:.1%}, which is below the normal cut-off. "
            f"Across {frames_analyzed} sampled frames, more frames looked fake than real. "
            f"{suspicious_text} "
            f"The model certainty is {status.lower()}."
        )

    evidence = [
        f"Average real score: {prob_real:.2%}",
        f"Average confidence: {confidence:.2%}",
        f"Cut-off: {threshold:.2f}",
        f"Certainty: {status}",
        "Human review needed: true" if review_required else "Human review needed: false",
    ]
    if suspicious_frames:
        evidence.append(f"Most suspicious frame: {suspicious_frames[0].get('frame_idx', 0)}")
    return {"summary": summary, "evidence": evidence}


def predict_image(model_path, image_path, device=None):
    """
    Load model, load image, preprocess, predict.
    Returns: dict with keys: label, confidence, prob_real.
    """
    model, device = load_model(model_path, device)
    transform = get_transform()
    tensor = preprocess_image(image_path, transform)
    label, confidence = predict(model, tensor, device)
    with torch.no_grad():
        logit = model(tensor.to(device))[0, 0].item()
    prob_real = torch.sigmoid(torch.tensor(logit)).item()
    reasoning = build_prediction_explanation(label, confidence, prob_real)
    return {
        "label": label,
        "confidence": confidence,
        "prob_real": prob_real,
        "reasoning": reasoning,
        "review_required": needs_human_review(prob_real),
    }


def predict_with_gradcam(model_path, image_path, device=None):
    """
    Same as predict_image but also returns Grad-CAM heatmap and overlay.
    Returns: dict with label, confidence, prob_real, heatmap (H,W), overlay (numpy BGR).
    """
    from explainability.gradcam import generate_gradcam
    from explainability.heatmap_utils import overlay_heatmap
    import numpy as np
    import cv2

    model, device = load_model(model_path, device)
    transform = get_transform()
    tensor = preprocess_image(image_path, transform).to(device)
    tensor.requires_grad_(True)

    heatmap = generate_gradcam(model, tensor, target_layer=model.backbone.features[-1])
    with torch.no_grad():
        logit = model(tensor.detach())[0, 0].item()
    prob_real = torch.sigmoid(torch.tensor(logit)).item()
    label = get_decision_label(prob_real)
    confidence = max(prob_real, 1.0 - prob_real)

    if isinstance(image_path, str):
        img_bgr = cv2.imread(image_path)
    else:
        img_bgr = cv2.cvtColor(np.array(Image.open(image_path).convert("RGB")), cv2.COLOR_RGB2BGR)
    if img_bgr is None:
        img_bgr = (tensor[0].detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
    overlay = overlay_heatmap(heatmap, img_bgr, alpha=0.5)

    reasoning = build_prediction_explanation(label, confidence, prob_real)
    return {
        "label": label,
        "confidence": confidence,
        "prob_real": prob_real,
        "heatmap": heatmap,
        "overlay": overlay,
        "reasoning": reasoning,
        "review_required": needs_human_review(prob_real),
    }


def predict_video(model_path, video_path, num_frames=16, device=None):
    """
    Sample num_frames evenly across the video, run inference on each, and
    return an aggregated result plus per-frame breakdown.

    Returns dict with keys:
        label        – majority-vote label ("Real" or "Fake")
        confidence   – average confidence across sampled frames
        prob_real    – average P(Real) across sampled frames
        frame_results – list of {frame_idx, label, confidence, prob_real}
        frames_analyzed – number of frames actually analyzed
    """
    import cv2

    model, device = load_model(model_path, device)
    transform = get_transform()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Video has no readable frames.")

    # Sample frame indices evenly across the video
    sample_count = min(num_frames, total_frames)
    indices = [int(i * total_frames / sample_count) for i in range(sample_count)]

    frame_results = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = preprocess_image(frame_rgb, transform)
        with torch.no_grad():
            logit = model(tensor.to(device))[0, 0].item()
        prob_real = torch.sigmoid(torch.tensor(logit)).item()
        lbl = "Real" if prob_real >= 0.5 else "Fake"
        conf = prob_real if lbl == "Real" else (1.0 - prob_real)
        frame_results.append({
            "frame_idx": idx,
            "label": lbl,
            "confidence": round(conf, 4),
            "prob_real": round(prob_real, 4),
        })

    cap.release()

    if not frame_results:
        return {"label": "Unknown", "confidence": 0.0, "prob_real": 0.0,
                "frame_results": [], "frames_analyzed": 0}

    avg_prob_real = sum(r["prob_real"] for r in frame_results) / len(frame_results)
    avg_confidence = sum(r["confidence"] for r in frame_results) / len(frame_results)
    real_votes = sum(1 for r in frame_results if r["label"] == "Real")
    majority_label = "Real" if real_votes > len(frame_results) / 2 else "Fake"

    return {
        "label": majority_label,
        "confidence": round(avg_confidence, 4),
        "prob_real": round(avg_prob_real, 4),
        "frame_results": frame_results,
        "frames_analyzed": len(frame_results),
        "review_required": needs_human_review(avg_prob_real),
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path or not os.path.isfile(path):
        print("Usage: python -m inference.predict <image_path>")
        sys.exit(1)
    out = predict_image("saved_models/best_model.pth", path)
    print(f"Label: {out['label']}  Confidence: {out['confidence']:.3f}  P(Real): {out['prob_real']:.3f}")
