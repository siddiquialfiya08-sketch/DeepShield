import os
import cv2
import torch
from torchvision import transforms
from PIL import Image

from model.cnn_model import DeepfakeCNN


# =============================
# SETTINGS
# =============================
VIDEO_PATH = None

# Analyze approximately 6 frames per second
SAMPLE_FPS = 6

# Frames above this are considered suspicious
SUSPICIOUS_THRESHOLD = 0.50

# Save suspicious frames here
OUTPUT_DIR = "results/suspicious_frames"


# =============================
# DEVICE
# =============================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# =============================
# LOAD MODEL
# =============================
model = DeepfakeCNN(use_frequency=False).to(device)

checkpoint = torch.load(
    "saved_models/best_model.pth",
    map_location=device
)

model.load_state_dict(checkpoint)
model.eval()

print("86.03% trained model loaded successfully!")


# =============================
# IMAGE TRANSFORMATION
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =============================
# FACE DETECTOR
# =============================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# =============================
# PREDICT FACE
# =============================
def predict_face(face):

    face_rgb = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(face_rgb)

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(image)

        real_probability = torch.sigmoid(
            output
        ).item()

    fake_probability = 1 - real_probability

    return fake_probability, real_probability


# =============================
# VIDEO ANALYSIS
# =============================
def analyze_video(video_path):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = total_frames / fps if fps > 0 else 0

    print("\n==============================")
    print("VIDEO INFORMATION")
    print("==============================")
    print(f"FPS            : {fps:.2f}")
    print(f"Total frames   : {total_frames}")
    print(f"Duration       : {duration:.2f} seconds")

    # Analyze approximately SAMPLE_FPS frames/second
    frame_interval = max(
        1,
        int(fps / SAMPLE_FPS)
    )

    results = []

    frame_number = 0

    print("\nAnalyzing video...\n")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        if frame_number % frame_interval != 0:
            continue

        # Detect faces
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        if len(faces) == 0:
            continue

        # Select largest face
        x, y, w, h = max(
            faces,
            key=lambda r: r[2] * r[3]
        )

        face_crop = frame[
            y:y+h,
            x:x+w
        ]

        fake_prob, real_prob = predict_face(
            face_crop
        )

        timestamp = frame_number / fps

        label = (
            "FAKE"
            if fake_prob >= 0.5
            else "REAL"
        )

        results.append({
            "frame": frame_number,
            "timestamp": timestamp,
            "fake": fake_prob,
            "real": real_prob,
            "face": face_crop.copy()
        })

        print(
            f"Frame {frame_number:4d} | "
            f"{timestamp:5.2f}s | "
            f"{label:4s} | "
            f"Fake: {fake_prob:.2%} | "
            f"Real: {real_prob:.2%}"
        )

    cap.release()

    if not results:

        print("\nNo faces detected.")
        return

    # =============================
    # STATISTICS
    # =============================

    fake_scores = [
        r["fake"] for r in results
    ]

    average_fake = sum(fake_scores) / len(fake_scores)

    average_real = 1 - average_fake

    # Highest fake scores
    top_frames = sorted(
        results,
        key=lambda r: r["fake"],
        reverse=True
    )

    suspicious = [
        r for r in results
        if r["fake"] >= SUSPICIOUS_THRESHOLD
    ]

    # =============================
    # SAVE TOP SUSPICIOUS FRAMES
    # =============================

    for index, result in enumerate(
        top_frames[:5],
        start=1
    ):

        filename = (
            f"suspicious_{index}_"
            f"{result['timestamp']:.2f}s_"
            f"fake_{result['fake']:.2f}.jpg"
        )

        filepath = os.path.join(
            OUTPUT_DIR,
            filename
        )

        cv2.imwrite(
            filepath,
            result["face"]
        )

    # =============================
    # FINAL RESULT
    # =============================

    # Use the strongest evidence as well
    highest_fake = top_frames[0]["fake"]

    if average_fake >= 0.5:

        overall_result = "FAKE"

    elif highest_fake >= 0.75:

        overall_result = "SUSPICIOUS"

    else:

        overall_result = "REAL"

    authenticity_score = (
        (1 - average_fake) * 100
    )

    # =============================
    # REPORT
    # =============================

    print("\n")
    print("=" * 60)
    print("DEEPFAKE VIDEO ANALYSIS")
    print("=" * 60)

    print(
        f"Frames analyzed      : {len(results)}"
    )

    print(
        f"Average fake score   : {average_fake:.2%}"
    )

    print(
        f"Average real score   : {average_real:.2%}"
    )

    print(
        f"Highest fake score   : {highest_fake:.2%}"
    )

    print(
        f"Overall result       : {overall_result}"
    )

    print(
        f"Authenticity score   : "
        f"{authenticity_score:.2f}%"
    )

    print(
        f"Suspicious frames    : "
        f"{len(suspicious)}"
    )

    print("\nTOP 5 MOST SUSPICIOUS FRAMES")
    print("-" * 60)

    for i, result in enumerate(
        top_frames[:5],
        start=1
    ):

        print(
            f"{i}. Frame {result['frame']} | "
            f"{result['timestamp']:.2f}s | "
            f"Fake: {result['fake']:.2%}"
        )

    print("\nSaved suspicious face crops:")
    print(OUTPUT_DIR)

    print("=" * 60)


# =============================
# MAIN
# =============================
if __name__ == "__main__":

    video_path = input(
        "\nEnter the path of your video: "
    ).strip('"')

    analyze_video(video_path)