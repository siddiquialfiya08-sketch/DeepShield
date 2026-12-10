"""Extract face-focused frames from one or more real/fake video directories.

Example:
    python preprocess_face_video.py \
        --real-dir datasets/ffpp/original_sequences/youtube/c23/videos \
        --fake-dir datasets/ffpp/manipulated_sequences/Deepfakes/c23/videos \
        --fake-dir datasets/ffpp/manipulated_sequences/FaceSwap/c23/videos \
        --clean
"""

import argparse
import random
import re
import shutil
from pathlib import Path

import cv2


DEFAULT_REAL_DIR = r"datasets\ffpp\original_sequences\youtube\c23\videos"
DEFAULT_FAKE_DIR = r"datasets\ffpp\manipulated_sequences\Deepfakes\c23\videos"
DEFAULT_OUT_DIR = r"datasets\video_face_frames"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _safe_id(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value)


def _collect_videos(directories):
    videos = []
    for directory in directories:
        path = Path(directory)
        if not path.is_dir():
            raise FileNotFoundError(f"Video directory not found: {directory}")
        source = _safe_id(path.parent.parent.name or path.parent.name)
        for video_path in sorted(path.iterdir()):
            if video_path.is_file() and video_path.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append((video_path, source))
    return videos


def _split_videos(videos, seed):
    shuffled = list(videos)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    test_count = max(1, round(total * 0.15))
    valid_count = max(1, round(total * 0.15))
    train_end = max(1, total - test_count - valid_count)
    valid_end = train_end + valid_count
    return {
        "train": shuffled[:train_end],
        "valid": shuffled[train_end:valid_end],
        "test": shuffled[valid_end:],
    }


def _crop_largest_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50),
    )
    if len(faces) == 0:
        return frame

    x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
    margin = int(0.15 * max(width, height))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(frame.shape[1], x + width + margin)
    y2 = min(frame.shape[0], y + height + margin)
    return frame[y1:y2, x1:x2]


def _process_split(videos, label, split, output_dir, frames_per_video):
    out_dir = Path(output_dir) / split / label
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    for video_path, source in videos:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue

        frame_count = max(1, frames_per_video)
        if frame_count == 1:
            frame_indices = [0]
        else:
            frame_indices = [
                int(i * (total - 1) / (frame_count - 1))
                for i in range(frame_count)
            ]
        video_id = _safe_id(f"{source}_{video_path.stem}")
        for frame_num, frame_index in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = cap.read()
            if not success:
                continue
            frame = _crop_largest_face(frame)
            output = out_dir / f"{video_id}_f{frame_num:02d}.jpg"
            cv2.imwrite(str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cap.release()
        processed += 1
    print(f"{label.upper()} {split}: {processed} videos")


def process_dataset(real_dirs, fake_dirs, output_dir, frames_per_video, seed, clean):
    if clean and Path(output_dir).exists():
        shutil.rmtree(output_dir)

    for label, directories in (("real", real_dirs), ("fake", fake_dirs)):
        videos = _collect_videos(directories)
        if not videos:
            raise ValueError(f"No videos found for {label}.")
        splits = _split_videos(videos, seed)
        print(f"{label.upper()}: {len(videos)} videos from {len(directories)} director(y/ies)")
        for split, split_videos in splits.items():
            _process_split(split_videos, label, split, output_dir, frames_per_video)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", action="append", dest="real_dirs")
    parser.add_argument("--fake-dir", action="append", dest="fake_dirs")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--frames-per-video", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete old extracted frames first")
    args = parser.parse_args()

    real_dirs = args.real_dirs or [DEFAULT_REAL_DIR]
    fake_dirs = args.fake_dirs or [DEFAULT_FAKE_DIR]
    process_dataset(
        real_dirs,
        fake_dirs,
        args.output_dir,
        args.frames_per_video,
        args.seed,
        args.clean,
    )
    print("Face-crop video preprocessing complete.")


if __name__ == "__main__":
    main()
