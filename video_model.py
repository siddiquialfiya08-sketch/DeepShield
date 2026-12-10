import os
import re
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from model.cnn_model import DeepfakeCNN

DATA_DIR = r"datasets\video_frames"
CACHE_DIR = r"datasets\video_features"
MODEL_PATH = r"saved_models\best_86_03.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def get_video_samples(split):
    samples = []

    for label, label_id in [("fake", 0), ("real", 1)]:
        folder = os.path.join(DATA_DIR, split, label)

        files = [
            f for f in os.listdir(folder)
            if f.lower().endswith(".jpg")
        ]

        videos = {}

        for f in files:
            match = re.match(r"(.+)_f\d+\.jpg$", f)

            if match:
                video_id = match.group(1)
                videos.setdefault(video_id, []).append(f)

        for video_id, frames in videos.items():
            frames.sort(
                key=lambda x: int(
                    re.search(r"_f(\d+)\.jpg$", x).group(1)
                )
            )

            if len(frames) >= 12:
                samples.append(
                    (folder, frames[:12], label_id, video_id)
                )

    return samples


def crop_face(image):
    image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return image

    # Select largest detected face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    # Small margin around face
    margin = int(0.15 * max(w, h))

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(image.shape[1], x + w + margin)
    y2 = min(image.shape[0], y + h + margin)

    return image[y1:y2, x1:x2]


def load_backbone():
    model = DeepfakeCNN(use_frequency=False).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint)
    model.eval()

    # Freeze EfficientNet
    for param in model.backbone.parameters():
        param.requires_grad = False

    return model


def extract_features(model, samples, split):
    os.makedirs(CACHE_DIR, exist_ok=True)

    output_file = os.path.join(
        CACHE_DIR,
        f"{split}.pt"
    )

    if os.path.exists(output_file):
        print(f"{split}: cached features already exist.")
        return

    features = []
    labels = []
    video_ids = []

    print(f"\nExtracting {split} features...")
    print(f"Videos: {len(samples)}")

    with torch.no_grad():

        for index, (folder, frames, label, video_id) in enumerate(samples):

            sequence_features = []

            for frame_name in frames:

                path = os.path.join(folder, frame_name)

                image = Image.open(path).convert("RGB")

                image_np = __import__("numpy").array(image)
                face = crop_face(image_np)
                face_image = Image.fromarray(face)
                tensor = transform(face_image).unsqueeze(0).to(DEVICE)

                x = model.backbone.features(tensor)
                x = model.backbone.avgpool(x)
                x = torch.flatten(x, 1)

                sequence_features.append(x.squeeze(0).cpu())

            if len(sequence_features) < 8:
                continue

            sequence = torch.stack(sequence_features)
            features.append(sequence)
            labels.append(label)
            video_ids.append(video_id)

            if (index + 1) % 10 == 0:
                print(f"Processed {index + 1}/{len(samples)} videos")

    torch.save(
        {
            "features": torch.stack(features),
            "labels": torch.tensor(labels),
            "video_ids": video_ids,
        },
        output_file,
    )

    print(f"Saved: {output_file}")


class TemporalModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)

        # Average temporal representation
        pooled = output.mean(dim=1)

        return self.classifier(pooled).squeeze(1)


class FeatureDataset(Dataset):

    def __init__(self, path):
        data = torch.load(path)

        self.features = data["features"]
        self.labels = data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


def main():

    print("=" * 55)
    print("DEEPSHIELD VIDEO FEATURE PREPARATION")
    print("=" * 55)

    print("Device:", DEVICE)

    model = load_backbone()

    for split in ["train", "valid", "test"]:
        samples = get_video_samples(split)

        print(
            f"{split.upper()}: {len(samples)} videos"
        )

        extract_features(
            model,
            samples,
            split
        )

    print("\n" + "=" * 55)
    print("FEATURE PREPARATION COMPLETE")
    print("=" * 55)

    print("\nNext step:")
    print("Train the temporal model using the cached features.")


if __name__ == "__main__":
    main()
