"""Structured video forensic analysis built on the shared inference helpers."""

import os
import json

import cv2
import numpy as np
import torch

from inference.predict import get_transform, preprocess_image, build_video_explanation, needs_human_review, aggregate_video_scores
from preprocessing.face_detector import detect_and_crop_face


def _is_reliable_frame(frame):
    """Reject very low-quality or blurry frames before model inference."""
    if frame is None or frame.size == 0:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return False
    variance = float(gray.var())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return variance > 80.0 and sharpness > 30.0 and 20.0 < brightness < 245.0


def _load_video_threshold(default=0.5):
    """Load a validation-calibrated threshold when an evaluation report exists."""
    report_path = os.path.join("results", "video_evaluation.json")
    try:
        with open(report_path, "r", encoding="utf-8") as report_file:
            threshold = float(json.load(report_file).get("threshold", default))
        return threshold if 0.1 <= threshold <= 0.9 else default
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return default


def analyze_video(model, device, video_path, num_frames=16, top_k=5, use_tta=True):
    """Analyze sampled video frames and return a serializable forensic report.

    The current model provides binary real/fake evidence only. Manipulation type
    therefore remains explicitly undetermined in the returned report.
    """
    if not os.path.isfile(video_path):
        raise ValueError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Video has no readable frames.")

    sample_count = min(max(1, num_frames), total_frames)
    if sample_count == 1:
        indices = [0]
    else:
        indices = [
            round(i * (total_frames - 1) / (sample_count - 1))
            for i in range(sample_count)
        ]

    transform = get_transform()
    decision_threshold = _load_video_threshold()
    frame_results = []
    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue

        if not _is_reliable_frame(frame):
            continue

        face_or_frame = detect_and_crop_face(frame)
        frame_rgb = cv2.cvtColor(face_or_frame, cv2.COLOR_BGR2RGB)
        tensor = preprocess_image(frame_rgb, transform).to(device)
        with torch.no_grad():
            logits = [model(tensor)[0, 0]]
            if use_tta:
                logits.append(model(torch.flip(tensor, dims=[3]))[0, 0])
            prob_real = torch.sigmoid(torch.stack(logits).mean()).item()

        label = "Real" if prob_real >= decision_threshold else "Fake"
        confidence = prob_real if label == "Real" else 1.0 - prob_real
        timestamp = frame_idx / fps if fps > 0 else 0.0
        frame_results.append({
            "frame_idx": frame_idx,
            "timestamp": round(timestamp, 4),
            "label": label,
            "confidence": round(confidence, 4),
            "prob_real": round(prob_real, 4),
        })

    cap.release()
    if not frame_results:
        # fallback: if every sampled frame was poor quality, retry without the quality filter
        for frame_idx in indices:
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
            face_or_frame = detect_and_crop_face(frame)
            frame_rgb = cv2.cvtColor(face_or_frame, cv2.COLOR_BGR2RGB)
            tensor = preprocess_image(frame_rgb, transform).to(device)
            with torch.no_grad():
                logits = [model(tensor)[0, 0]]
                if use_tta:
                    logits.append(model(torch.flip(tensor, dims=[3]))[0, 0])
                prob_real = torch.sigmoid(torch.stack(logits).mean()).item()
            label = "Real" if prob_real >= decision_threshold else "Fake"
            confidence = prob_real if label == "Real" else 1.0 - prob_real
            frame_results.append({
                "frame_idx": frame_idx,
                "timestamp": round(frame_idx / fps, 4) if fps > 0 else 0.0,
                "label": label,
                "confidence": round(confidence, 4),
                "prob_real": round(prob_real, 4),
            })
        if not frame_results:
            raise ValueError("No readable sampled frames were found.")

    frame_scores = [item["prob_real"] for item in frame_results]
    aggregated = aggregate_video_scores(frame_scores, decision_threshold=decision_threshold)
    average_prob_real = aggregated["prob_real"]
    average_confidence = aggregated["confidence"]
    review_required = aggregated["review_required"] or needs_human_review(average_prob_real)
    real_votes = sum(item["label"] == "Real" for item in frame_results)
    label = aggregated["label"] if aggregated["label"] != "Needs Human Review" else "Needs Human Review"
    if review_required and aggregated["label"] == "Needs Human Review":
        label = "Needs Human Review"
    elif review_required:
        label = "Needs Human Review"
    elif average_prob_real >= decision_threshold:
        label = "Real"
    else:
        label = "Fake"

    suspicious_frames = sorted(
        (item for item in frame_results if item["prob_real"] < decision_threshold),
        key=lambda item: 1.0 - item["prob_real"],
        reverse=True,
    )[:max(1, top_k)]

    reasoning = build_video_explanation(
        label=label,
        prob_real=average_prob_real,
        confidence=average_confidence,
        frame_results=frame_results,
        suspicious_frames=suspicious_frames,
        frames_analyzed=len(frame_results),
        threshold=decision_threshold,
    )

    return {
        "label": label,
        "confidence": round(average_confidence, 4),
        "prob_real": round(average_prob_real, 4),
        "review_required": review_required,
        "authenticity_score": round(average_prob_real * 100, 2),
        "decision_threshold": decision_threshold,
        "frames_analyzed": len(frame_results),
        "frame_results": frame_results,
        "suspicious_frames": suspicious_frames,
        "video_metadata": {
            "filename": os.path.basename(video_path),
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "duration_seconds": round(total_frames / fps, 4) if fps > 0 else 0.0,
            "width": width,
            "height": height,
        },
        "manipulation_type": "Undetermined",
        "manipulation_type_status": "not_supported_by_binary_model",
        "limitations": [
            "Frame scores indicate model evidence and are not proof of manipulation.",
            "The current binary model does not classify the manipulation technique.",
            "Grad-CAM artifacts are not generated by this endpoint yet.",
        ],
        "reasoning": reasoning,
    }