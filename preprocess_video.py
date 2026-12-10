import cv2
import os
import shutil
import random

REAL_DIR = r"datasets\ffpp\original_sequences\youtube\c23\videos"
FAKE_DIR = r"datasets\ffpp\manipulated_sequences\Deepfakes\c23\videos"

OUT_DIR = r"datasets\video_frames"

# Number of frames extracted from each video
FRAMES_PER_VIDEO = 10

random.seed(42)

for label, source_dir in [("real", REAL_DIR), ("fake", FAKE_DIR)]:

    videos = [
        f for f in os.listdir(source_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov"))
    ]

    videos.sort()

    # Split by VIDEO, not by frame
    random.shuffle(videos)

    train_v = videos[:70]
    valid_v = videos[70:85]
    test_v = videos[85:100]

    splits = {
        "train": train_v,
        "valid": valid_v,
        "test": test_v
    }

    for split, split_videos in splits.items():

        output_dir = os.path.join(OUT_DIR, split, label)
        os.makedirs(output_dir, exist_ok=True)

        count = 0

        for video_name in split_videos:

            video_path = os.path.join(source_dir, video_name)

            cap = cv2.VideoCapture(video_path)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames <= 0:
                cap.release()
                continue

            # Select evenly spaced frames
            indices = [
                int(i * (total_frames - 1) / (FRAMES_PER_VIDEO - 1))
                for i in range(FRAMES_PER_VIDEO)
            ]

            for frame_idx in indices:

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame = cap.read()

                if not success:
                    continue

                filename = f"{os.path.splitext(video_name)[0]}_f{frame_idx}.jpg"

                cv2.imwrite(
                    os.path.join(output_dir, filename),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 90]
                )

                count += 1

            cap.release()

        print(f"{label.upper()} {split}: {count} frames")

print("\nPreprocessing complete!")
