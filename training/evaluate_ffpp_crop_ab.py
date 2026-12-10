"""Compare full-frame and face-cropped inference on source-grouped FF++ videos."""

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from inference.forensics import _is_reliable_frame
from inference.predict import get_transform, preprocess_image, load_model
from preprocessing.face_detector import detect_faces_all
from training.evaluate_image_heldout import calculate_fake_positive_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REAL_DIR = ROOT / "datasets/ffpp/original_sequences/youtube/c23/videos"
DEFAULT_FAKE_DIR = ROOT / "datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos"
DEFAULT_MODEL = ROOT / "saved_models/best_model.pth"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def build_source_components(real_files, fake_files):
    """Connect each manipulated pair to both originals and return stable components."""
    parent = {}

    def add(value):
        parent.setdefault(value, value)

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first, second):
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    real_ids = {path.stem for path in real_files if path.stem.isdigit()}
    fake_pairs = {}
    for path in fake_files:
        match = re.fullmatch(r"(\d+)_(\d+)", path.stem)
        if not match:
            continue
        first, second = match.groups()
        fake_pairs[path] = (first, second)
        add(first)
        add(second)
        union(first, second)

    for source_id in real_ids:
        add(source_id)

    members_by_root = defaultdict(set)
    for source_id in parent:
        members_by_root[find(source_id)].add(source_id)
    components = {
        min(members): sorted(members)
        for members in members_by_root.values()
    }
    component_by_source = {
        member: component_id
        for component_id, members in components.items()
        for member in members
    }
    video_component = {}
    for path in real_files:
        if path.stem in component_by_source:
            video_component[path] = component_by_source[path.stem]
    for path, (first, _) in fake_pairs.items():
        video_component[path] = component_by_source[first]

    missing_original_sources = sorted({
        source_id
        for pair in fake_pairs.values()
        for source_id in pair
        if source_id not in real_ids
    })
    return components, video_component, missing_original_sources


def face_crop_or_fallback(frame_bgr):
    """Apply the production detector's largest-face crop and report detection status."""
    faces = detect_faces_all(frame_bgr)
    if not faces:
        return frame_bgr, False

    image_height, image_width = frame_bgr.shape[:2]
    x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
    pad_x = int(width * 0.20)
    pad_y = int(height * 0.20)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image_width, x + width + pad_x)
    y2 = min(image_height, y + height + pad_y)
    return frame_bgr[y1:y2, x1:x2], True


def _sample_frames(video_path, num_frames):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return None, {"reason": "cannot_open_video", "frame_count": 0}

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            return None, {"reason": "video_has_no_frames", "frame_count": frame_count}

        sample_count = min(max(1, num_frames), frame_count)
        if sample_count == 1:
            indices = [0]
        else:
            indices = [
                round(index * (frame_count - 1) / (sample_count - 1))
                for index in range(sample_count)
            ]

        decoded = []
        unreadable = 0
        low_quality = 0
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                unreadable += 1
                continue
            if not _is_reliable_frame(frame):
                low_quality += 1
            decoded.append((frame_index, frame))

        if not decoded:
            return None, {
                "reason": "no_sampled_frames_decoded",
                "frame_count": frame_count,
                "unreadable_sampled_frames": unreadable,
            }

        reliable = [item for item in decoded if _is_reliable_frame(item[1])]
        used_quality_fallback = not reliable
        selected = reliable if reliable else decoded
        return (selected, fps), {
            "frame_count": frame_count,
            "sampled_frames": len(indices),
            "decoded_frames": len(decoded),
            "unreadable_sampled_frames": unreadable,
            "low_quality_sampled_frames": low_quality,
            "quality_fallback_used": used_quality_fallback,
        }
    finally:
        capture.release()


def _frame_variant_probabilities(model, device, transform, frames):
    tensors = []
    detections = []
    for _, frame in frames:
        full_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensors.append(preprocess_image(full_rgb, transform))
        cropped_frame, detected = face_crop_or_fallback(frame)
        cropped_rgb = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
        tensors.append(preprocess_image(cropped_rgb, transform))
        detections.append(detected)

    base_batch = torch.cat(tensors, dim=0).to(device)
    paired_batch = torch.cat([base_batch, torch.flip(base_batch, dims=[3])], dim=0)
    with torch.inference_mode():
        logits = model(paired_batch).reshape(-1)
        probabilities = torch.sigmoid((logits[:len(tensors)] + logits[len(tensors):]) / 2)

    probabilities = probabilities.cpu().tolist()
    return probabilities[0::2], probabilities[1::2], detections


def _metrics_for_records(records):
    if not records:
        return None
    labels = [record["label"] for record in records]
    predictions = [record["prediction"] for record in records]
    metrics = calculate_fake_positive_metrics(labels, predictions)
    return {key: value for key, value in metrics.items()}


def evaluate(real_dir=DEFAULT_REAL_DIR, fake_dir=DEFAULT_FAKE_DIR, model_path=DEFAULT_MODEL, num_frames=8):
    started = time.perf_counter()
    real_dir, fake_dir, model_path = Path(real_dir), Path(fake_dir), Path(model_path)
    for directory in (real_dir, fake_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Video directory not found: {directory}")

    real_files = sorted(
        path for path in real_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and path.stem.isdigit()
    )
    fake_files = sorted(
        path for path in fake_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        and re.fullmatch(r"\d+_\d+", path.stem)
    )
    if not real_files or not fake_files:
        raise ValueError("Both video directories must contain source-named video files.")

    components, video_component, missing_original_sources = build_source_components(real_files, fake_files)
    if len(video_component) != len(real_files) + len(fake_files):
        raise ValueError("Some videos could not be assigned to a related-source component.")

    model, device = load_model(str(model_path))
    transform = get_transform()
    records = []
    exclusions = []
    face_detection_failures = 0
    face_detection_attempts = 0
    quality_fallback_videos = 0
    sampled_frame_count = 0

    videos = [(path, 1, "youtube") for path in real_files]
    videos.extend((path, 0, "Deepfakes") for path in fake_files)
    for video_number, (video_path, label, manipulation_source) in enumerate(videos, start=1):
        sampled, sample_audit = _sample_frames(video_path, num_frames)
        if sampled is None:
            exclusions.append({"path": str(video_path), **sample_audit})
            continue

        frames, fps = sampled
        full_scores, cropped_scores, detections = _frame_variant_probabilities(
            model, device, transform, frames
        )
        video_face_failures = sum(not detected for detected in detections)
        frame_records = []
        for (frame_index, _), full_probability, cropped_probability, detected in zip(
            frames, full_scores, cropped_scores, detections
        ):
            frame_records.append({
                "frame_index": frame_index,
                "timestamp_seconds": round(frame_index / fps, 4) if fps > 0 else 0.0,
                "prob_real_full_frame": round(full_probability, 6),
                "prob_real_face_crop": round(cropped_probability, 6),
                "face_detected": detected,
            })

        face_detection_attempts += len(frames)
        face_detection_failures += video_face_failures
        sampled_frame_count += len(frames)
        quality_fallback_videos += int(sample_audit["quality_fallback_used"])
        full_score = float(np.mean(full_scores))
        cropped_score = float(np.mean(cropped_scores))
        records.append({
            "path": str(video_path),
            "filename": video_path.name,
            "label": label,
            "label_name": "real" if label else "fake",
            "manipulation_source": manipulation_source,
            "source_component": video_component[video_path],
            "frames_used": len(frames),
            "face_detection_failures": video_face_failures,
            "full_frame": {
                "prob_real": full_score,
                "prediction": int(full_score >= 0.5),
            },
            "face_cropped": {
                "prob_real": cropped_score,
                "prediction": int(cropped_score >= 0.5),
            },
            "frame_results": frame_records,
            "sampling": sample_audit,
        })
        if video_number % 10 == 0:
            print(f"Evaluated {video_number}/{len(videos)} videos")

    if not records:
        raise RuntimeError("No videos were successfully evaluated.")

    full_records = [
        {"label": row["label"], "prediction": row["full_frame"]["prediction"]}
        for row in records
    ]
    cropped_records = [
        {"label": row["label"], "prediction": row["face_cropped"]["prediction"]}
        for row in records
    ]
    by_component = {}
    for component in sorted({row["source_component"] for row in records}):
        component_records = [row for row in records if row["source_component"] == component]
        by_component[component] = {
            "source_video_ids": components[component],
            "videos": len(component_records),
            "full_frame": _metrics_for_records([
                {"label": row["label"], "prediction": row["full_frame"]["prediction"]}
                for row in component_records
            ]),
            "face_cropped": _metrics_for_records([
                {"label": row["label"], "prediction": row["face_cropped"]["prediction"]}
                for row in component_records
            ]),
        }

    digest = hashlib.sha256()
    with open(model_path, "rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)

    return {
        "experiment": "FF++ source-component external validation; full-frame vs face-cropped",
        "checkpoint_path": str(model_path),
        "checkpoint_sha256": digest.hexdigest(),
        "training_domain": "140k still images (1-million-fake-faces and FlickrFacesHQ); no FF++ videos used to train this checkpoint",
        "device": str(device),
        "decision_threshold_p_real": 0.5,
        "positive_class": "fake (index 0)",
        "source_split_strategy": (
            "Construct connected components by linking each manipulated a_b video to original source IDs a and b. "
            "All components are assigned to the external validation cohort because best_model.pth was trained on the separate 140k still-image corpus; no FF++ component is used for fitting or threshold selection."
        ),
        "source_components": components,
        "class_counts": {
            "real_videos": sum(row["label"] == 1 for row in records),
            "fake_videos": sum(row["label"] == 0 for row in records),
            "total_evaluated": len(records),
        },
        "frame_sampling": {
            "requested_frames_per_video": num_frames,
            "sampling": "uniform over video duration; same decoded frames for both variants",
            "quality_filter": "same existing frame-quality test; fallback to decoded sampled frames if all are rejected",
            "horizontal_flip_tta": True,
            "frames_used_total": sampled_frame_count,
            "quality_fallback_videos": quality_fallback_videos,
        },
        "face_detection": {
            "detector": "existing OpenCV Haar face detector and 20% crop padding",
            "attempts": face_detection_attempts,
            "failures": face_detection_failures,
            "failure_rate": face_detection_failures / face_detection_attempts if face_detection_attempts else 0.0,
            "behavior_on_failure": "cropped variant falls back to the full frame, matching the existing helper",
        },
        "excluded_videos": exclusions,
        "fake_pairs_missing_original_video": missing_original_sources,
        "by_manipulation_source": {
            "Deepfakes": {
                "fake_videos": sum(row["manipulation_source"] == "Deepfakes" for row in records),
                "full_frame_fake_metrics": _metrics_for_records([
                    {"label": row["label"], "prediction": row["full_frame"]["prediction"]}
                    for row in records if row["manipulation_source"] == "Deepfakes"
                ]),
                "face_cropped_fake_metrics": _metrics_for_records([
                    {"label": row["label"], "prediction": row["face_cropped"]["prediction"]}
                    for row in records if row["manipulation_source"] == "Deepfakes"
                ]),
            }
        },
        "metrics": {
            "full_frame": _metrics_for_records(full_records),
            "face_cropped": _metrics_for_records(cropped_records),
        },
        "by_source_component": by_component,
        "videos": records,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "limitations": [
            "This experiment evaluates a still-image classifier on uniformly sampled video frames; it is not temporal deepfake detection.",
            "Only the available Deepfakes manipulation source is represented; results do not generalize to other manipulation methods or codecs.",
            "Source IDs are grouped to keep related original and manipulated files together; all groups remain external to the evaluated checkpoint's documented training data.",
            "A Haar detection failure falls back to the uncropped full frame, so the crop condition is not face-cropped for every sample.",
            "The binary 0.5 threshold is fixed and not tuned on this validation cohort.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", default=str(DEFAULT_REAL_DIR))
    parser.add_argument("--fake-dir", default=str(DEFAULT_FAKE_DIR))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--output", default=str(ROOT / "results/ffpp_crop_ab.json"))
    args = parser.parse_args()

    result = evaluate(args.real_dir, args.fake_dir, args.model, args.num_frames)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("FF++ source-grouped crop A/B validation")
    print("-" * 52)
    print(f"Videos: {result['class_counts']}")
    print(f"Source components: {len(result['source_components'])}")
    print(f"Frames used: {result['frame_sampling']['frames_used_total']}")
    print(f"Face detections failed: {result['face_detection']['failures']}/{result['face_detection']['attempts']}")
    print(f"Excluded videos: {len(result['excluded_videos'])}")
    for variant, metrics in result["metrics"].items():
        print(f"\n{variant.replace('_', ' ').title()}")
        for metric, value in metrics.items():
            if metric != "confusion_matrix_true_fake_real_pred_fake_real":
                print(f"  {metric}: {value:.4f}")
        print(f"  confusion matrix: {metrics['confusion_matrix_true_fake_real_pred_fake_real']}")
    print(f"Saved results: {output_path}")
    print(f"Elapsed seconds: {result['elapsed_seconds']}")


if __name__ == "__main__":
    main()