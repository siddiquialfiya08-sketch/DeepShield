"""Evaluate the existing image checkpoint on a deduplicated, balanced test subset."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model.cnn_model import DeepfakeCNN


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "140k-faces/real_vs_fake/real-vs-fake/real_vs_fake/real-vs-fake"
CSV_ROOT = ROOT / "140k-faces/real_vs_fake/real-vs-fake"
NEAR_DUPLICATE_HAMMING_DISTANCE = 4


class BKTree:
    """A small Hamming-distance index used to screen perceptual-hash duplicates."""

    def __init__(self):
        self.root = None

    def add(self, value):
        if self.root is None:
            self.root = [value, {}]
            return
        node = self.root
        while True:
            distance = (node[0] ^ value).bit_count()
            if distance == 0:
                return
            child = node[1].get(distance)
            if child is None:
                node[1][distance] = [value, {}]
                return
            node = child

    def contains_within(self, value, radius):
        if self.root is None:
            return False
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = (node[0] ^ value).bit_count()
            if distance <= radius:
                return True
            lower, upper = distance - radius, distance + radius
            pending.extend(
                child for edge, child in node[1].items()
                if lower <= edge <= upper
            )
        return False


def difference_hash(path):
    """Return a 64-bit DCT perceptual hash for near-duplicate screening."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low_frequencies = cv2.dct(gray)[:8, :8].flatten()
    median = float(np.median(low_frequencies[1:]))
    value = 0
    for coefficient in low_frequencies:
        value = (value << 1) | int(coefficient > median)
    return value


def validate_csv_split_rows(rows, expected_split):
    expected_labels = {"fake": "0", "real": "1"}
    for row in rows:
        parts = row["path"].split("/")
        if (
            len(parts) < 3
            or parts[0] != expected_split
            or parts[1] != row["label_str"]
            or row["label_str"] not in expected_labels
            or row["label"] != expected_labels[row["label_str"]]
        ):
            raise ValueError(f"CSV split/label mismatch in {expected_split}: {row}")


def split_source_ids(csv_path, expected_split):
    with open(csv_path, newline="", encoding="utf-8") as source_file:
        rows = list(csv.DictReader(source_file))
    validate_csv_split_rows(rows, expected_split)
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate source IDs found within {csv_path}.")
    return set(ids), len(rows)


def collect_training_hashes(train_dataset, progress_interval=10000):
    tree = BKTree()
    invalid_images = 0
    for index, (path, _) in enumerate(train_dataset.samples, start=1):
        try:
            tree.add(difference_hash(path))
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            invalid_images += 1
        if index % progress_interval == 0:
            print(f"Training duplicate screen: {index:,}/{len(train_dataset):,}")
    return tree, invalid_images


def select_clean_balanced_subset(
    test_dataset,
    training_hashes,
    samples_per_class=1000,
    seed=42,
    radius=NEAR_DUPLICATE_HAMMING_DISTANCE,
):
    rng = random.Random(seed)
    class_indices = {label: [] for label in test_dataset.class_to_idx.values()}
    for index, (_, label) in enumerate(test_dataset.samples):
        class_indices[label].append(index)

    selected_indices = []
    selected_hashes = BKTree()
    excluded_train = 0
    excluded_test = 0
    invalid_test = 0
    for label in sorted(class_indices):
        candidates = list(class_indices[label])
        rng.shuffle(candidates)
        accepted = 0
        for index in candidates:
            path, _ = test_dataset.samples[index]
            try:
                image_hash = difference_hash(path)
            except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                invalid_test += 1
                continue
            if training_hashes.contains_within(image_hash, radius):
                excluded_train += 1
                continue
            if selected_hashes.contains_within(image_hash, radius):
                excluded_test += 1
                continue
            selected_hashes.add(image_hash)
            selected_indices.append(index)
            accepted += 1
            if accepted == samples_per_class:
                break
        if accepted != samples_per_class:
            raise ValueError(
                f"Only {accepted} clean samples found for class index {label}; "
                f"requested {samples_per_class}. Reduce --samples-per-class."
            )

    return selected_indices, {
        "excluded_near_duplicates_of_train": excluded_train,
        "excluded_near_duplicates_in_test_subset": excluded_test,
        "invalid_test_images": invalid_test,
        "hamming_distance_threshold": radius,
    }


def calculate_fake_positive_metrics(labels, predictions):
    """Compute binary metrics with Fake=positive; matrix rows/columns are Fake, Real."""
    matrix = [[0, 0], [0, 0]]
    for actual, predicted in zip(labels, predictions):
        matrix[int(actual)][int(predicted)] += 1

    true_fake = matrix[0][0]
    false_negative_fake = matrix[0][1]
    false_positive_fake = matrix[1][0]
    true_real = matrix[1][1]
    total = sum(sum(row) for row in matrix)

    precision = true_fake / (true_fake + false_positive_fake) if true_fake + false_positive_fake else 0.0
    recall = true_fake / (true_fake + false_negative_fake) if true_fake + false_negative_fake else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (true_fake + true_real) / total if total else 0.0,
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": f1,
        "false_positive_rate": false_positive_fake / (false_positive_fake + true_real)
        if false_positive_fake + true_real else 0.0,
        "false_negative_rate": false_negative_fake / (true_fake + false_negative_fake)
        if true_fake + false_negative_fake else 0.0,
        "confusion_matrix_true_fake_real_pred_fake_real": matrix,
    }


def evaluate(model_path, samples_per_class=1000, seed=42, batch_size=32, threshold=0.5):
    started = time.perf_counter()
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Configured image dataset not found: {DATASET_ROOT}")

    train_dataset = datasets.ImageFolder(str(DATASET_ROOT / "train"))
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_dataset = datasets.ImageFolder(str(DATASET_ROOT / "test"), transform=eval_transform)
    expected_mapping = {"fake": 0, "real": 1}
    if train_dataset.class_to_idx != expected_mapping or test_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Unexpected class mapping: train={train_dataset.class_to_idx}, "
            f"test={test_dataset.class_to_idx}; expected {expected_mapping}."
        )

    train_ids, train_csv_rows = split_source_ids(CSV_ROOT / "train.csv", "train")
    test_ids, test_csv_rows = split_source_ids(CSV_ROOT / "test.csv", "test")
    source_id_overlap = len(train_ids & test_ids)
    if source_id_overlap:
        raise ValueError(f"Train/test source-ID leakage detected: {source_id_overlap} shared IDs.")

    print(f"ImageFolder class mapping: {test_dataset.class_to_idx}")
    print(f"Train/Test CSV source IDs: {train_csv_rows:,}/{test_csv_rows:,}; overlap={source_id_overlap}")
    print(f"Indexing near-duplicate hashes for {len(train_dataset):,} training images...")
    training_hashes, invalid_train = collect_training_hashes(train_dataset)
    selected_indices, duplicate_screen = select_clean_balanced_subset(
        test_dataset,
        training_hashes,
        samples_per_class=samples_per_class,
        seed=seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = DeepfakeCNN().to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    loader = DataLoader(Subset(test_dataset, selected_indices), batch_size=batch_size, shuffle=False)
    labels = []
    predictions = []
    probabilities_real = []
    selected_records = []
    cursor = 0
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities = torch.sigmoid(model(images.to(device)).squeeze(1)).cpu().tolist()
            batch_targets = batch_labels.tolist()
            for target, probability in zip(batch_targets, probabilities):
                prediction = 0 if probability < threshold else 1
                labels.append(int(target))
                predictions.append(prediction)
                probabilities_real.append(float(probability))
                sample_index = selected_indices[cursor]
                selected_records.append({
                    "path": str(Path(test_dataset.samples[sample_index][0]).relative_to(ROOT)),
                    "label": "fake" if target == 0 else "real",
                    "prob_real": float(probability),
                    "prediction": "fake" if prediction == 0 else "real",
                })
                cursor += 1

    metrics = calculate_fake_positive_metrics(labels, predictions)
    per_class_counts = {
        "fake": sum(label == 0 for label in labels),
        "real": sum(label == 1 for label in labels),
    }
    checkpoint_digest = hashlib.sha256()
    with open(model_path, "rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)

    return {
        "model_path": str(Path(model_path)),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "dataset": str(DATASET_ROOT.relative_to(ROOT)),
        "source_id_train_test_overlap": source_id_overlap,
        "class_to_idx": test_dataset.class_to_idx,
        "threshold_p_real": threshold,
        "positive_class_for_precision_recall_f1": "fake (index 0)",
        "samples_per_class": per_class_counts,
        "total_samples": len(labels),
        "duplicate_screen": {
            **duplicate_screen,
            "training_images_scanned": len(train_dataset),
            "invalid_training_images": invalid_train,
            "selection_seed": seed,
        },
        "metrics": metrics,
        "selection": selected_records,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "saved_models/best_model.pth"))
    parser.add_argument("--samples-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5, help="Predict Real when P(Real) >= threshold")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    result = evaluate(args.model, args.samples_per_class, args.seed, args.batch_size, args.threshold)
    print("Balanced held-out image evaluation (Fake is positive)")
    print("-" * 56)
    print(f"Samples: {result['total_samples']} ({result['samples_per_class']})")
    for metric, value in result["metrics"].items():
        if metric != "confusion_matrix_true_fake_real_pred_fake_real":
            print(f"{metric}: {value:.4f}")
    print("Confusion matrix (rows=true Fake,Real; columns=predicted Fake,Real):")
    print(result["metrics"]["confusion_matrix_true_fake_real_pred_fake_real"])
    print(f"Duplicate exclusions: {result['duplicate_screen']}")
    print(f"Elapsed seconds: {result['elapsed_seconds']}")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()