"""Evaluate DeepShield at video level using explicit real and fake directories.

Example:
    python -m training.evaluate_video \
        --real-dir datasets/ffpp/original_sequences/youtube/c23/videos \
        --fake-dir datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from inference.forensics import analyze_video
from inference.predict import load_model


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _video_files(directory):
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Video directory not found: {directory}")
    return sorted(
        file for file in path.iterdir()
        if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
    )


def evaluate_video_dataset(
    model_path,
    real_dir,
    fake_dir,
    num_frames=16,
    max_videos=None,
    device=None,
):
    """Return video-level metrics and per-video predictions.

    Labels follow the project convention: real=1 and fake=0. Each video is
    evaluated independently, so frames from one video cannot vote across rows.
    """
    real_files = _video_files(real_dir)
    fake_files = _video_files(fake_dir)
    if max_videos is not None:
        real_files = real_files[:max_videos]
        fake_files = fake_files[:max_videos]
    if not real_files or not fake_files:
        raise ValueError("Both video directories must contain at least one video.")

    model, device = load_model(model_path, device)
    records = []
    for label, files in ((1, real_files), (0, fake_files)):
        for video_path in tqdm(files, desc="Evaluating videos", unit="video"):
            result = analyze_video(model, device, str(video_path), num_frames=num_frames)
            records.append({
                "path": str(video_path),
                "label": label,
                "prob_real": result["prob_real"],
                "prediction": int(result["prob_real"] >= 0.5),
                "frames_analyzed": result["frames_analyzed"],
            })

    y_true = [record["label"] for record in records]
    y_prob = [record["prob_real"] for record in records]
    y_pred = [record["prediction"] for record in records]
    metrics = {
        "videos_analyzed": len(records),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "predictions": records,
    }
    return metrics


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", required=True, help="Directory containing real videos")
    parser.add_argument("--fake-dir", required=True, help="Directory containing fake videos")
    parser.add_argument("--model", default="saved_models/best_model.pth")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-videos", type=int, default=None)
    return parser


def main():
    args = _build_parser().parse_args()
    metrics = evaluate_video_dataset(
        model_path=args.model,
        real_dir=args.real_dir,
        fake_dir=args.fake_dir,
        num_frames=args.num_frames,
        max_videos=args.max_videos,
    )
    print("Video-level evaluation")
    print("-" * 40)
    for key in ("videos_analyzed", "accuracy", "precision", "recall", "f1", "roc_auc"):
        value = metrics[key]
        print(f"{key.replace('_', ' ').title()}: {value:.4f}" if isinstance(value, float) else f"{key.replace('_', ' ').title()}: {value}")
    print("Confusion matrix (rows=true; 0=fake, 1=real):")
    print(np.array(metrics["confusion_matrix"]))


if __name__ == "__main__":
    main()