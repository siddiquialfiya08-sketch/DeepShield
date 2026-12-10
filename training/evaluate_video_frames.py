"""Evaluate the video CNN on the extracted, video-level held-out split."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torchvision import transforms

from model.cnn_model import DeepfakeCNN


def _collect_video_scores(model, directory, transform, device):
    frame_records = []
    for class_name, label in (("fake", 0), ("real", 1)):
        for image_path in sorted((Path(directory) / class_name).glob("*.jpg")):
            match = re.match(r"(.+)_f\d+\.jpg$", image_path.name)
            if match:
                frame_records.append((image_path, label, match.group(1)))

    frame_scores = []
    for start in range(0, len(frame_records), 32):
        batch_records = frame_records[start:start + 32]
        batch = torch.stack([
            transform(Image.open(path).convert("RGB"))
            for path, _, _ in batch_records
        ]).to(device)
        with torch.no_grad():
            probabilities = torch.sigmoid(model(batch).squeeze(1)).cpu().tolist()
        frame_scores.extend(
            (label, probability, video_id)
            for (_, label, video_id), probability in zip(batch_records, probabilities)
        )

    video_scores = defaultdict(list)
    video_labels = {}
    for label, probability, video_id in frame_scores:
        video_scores[video_id].append(probability)
        video_labels[video_id] = label
    keys = sorted(video_scores)
    return frame_scores, [video_labels[key] for key in keys], [float(np.mean(video_scores[key])) for key in keys]


def _best_threshold(labels, scores):
    candidates = np.linspace(0.1, 0.9, 81)
    return max(
        candidates,
        key=lambda threshold: accuracy_score(labels, [int(score >= threshold) for score in scores]),
    )


def evaluate(test_dir, model_path, validation_dir=None, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    model = DeepfakeCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    frame_records, video_true, video_prob = _collect_video_scores(
        model, test_dir, transform, device
    )

    frame_true = [label for label, _, _ in frame_records]
    frame_pred = [int(score >= 0.5) for _, score, _ in frame_records]
    threshold = 0.5
    validation_accuracy = None
    if validation_dir:
        _, validation_true, validation_prob = _collect_video_scores(
            model, validation_dir, transform, device
        )
        threshold = float(_best_threshold(validation_true, validation_prob))
        validation_accuracy = accuracy_score(
            validation_true,
            [int(score >= threshold) for score in validation_prob],
        )
    video_pred = [int(score >= threshold) for score in video_prob]

    return {
        "frames": len(frame_true),
        "videos": len(video_true),
        "frame_accuracy": accuracy_score(frame_true, frame_pred),
        "frame_precision": precision_score(frame_true, frame_pred, zero_division=0),
        "frame_recall": recall_score(frame_true, frame_pred, zero_division=0),
        "frame_f1": f1_score(frame_true, frame_pred, zero_division=0),
        "video_accuracy": accuracy_score(video_true, video_pred),
        "video_precision": precision_score(video_true, video_pred, zero_division=0),
        "video_recall": recall_score(video_true, video_pred, zero_division=0),
        "video_f1": f1_score(video_true, video_pred, zero_division=0),
        "threshold": threshold,
        "validation_video_accuracy": validation_accuracy,
        "video_confusion_matrix": confusion_matrix(video_true, video_pred).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", default="datasets/video_face_frames/test")
    parser.add_argument("--model", default="saved_models/video_cnn_best.pth")
    parser.add_argument("--output", default="results/video_evaluation.json")
    parser.add_argument("--validation-dir", default="datasets/video_face_frames/valid")
    args = parser.parse_args()
    metrics = evaluate(args.test_dir, args.model, validation_dir=args.validation_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Video CNN held-out evaluation")
    print("-" * 40)
    print(f"Frames: {metrics['frames']} | Videos: {metrics['videos']}")
    print(f"Frame accuracy: {metrics['frame_accuracy']:.4f}")
    print(f"Frame F1:       {metrics['frame_f1']:.4f}")
    print(f"Video accuracy: {metrics['video_accuracy']:.4f}")
    print(f"Video precision:{metrics['video_precision']:.4f}")
    print(f"Video recall:   {metrics['video_recall']:.4f}")
    print(f"Video F1:       {metrics['video_f1']:.4f}")
    print(f"Threshold:      {metrics['threshold']:.2f}")
    if metrics["validation_video_accuracy"] is not None:
        print(f"Validation video accuracy at threshold: {metrics['validation_video_accuracy']:.4f}")
    print("Video confusion matrix (rows=true; 0=fake, 1=real):")
    print(metrics["video_confusion_matrix"])
    print(f"Saved metrics: {output_path}")


if __name__ == "__main__":
    main()