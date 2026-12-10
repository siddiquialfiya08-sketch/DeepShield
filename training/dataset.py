import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "140k-faces" / "real_vs_fake" / "real-vs-fake" / "real_vs_fake" / "real-vs-fake"


def _balanced_subset(dataset, samples_per_class: int, seed: int = 42) -> Subset:
    """Create a balanced subset with the requested number of images per class."""
    rng = random.Random(seed)

    indices_by_class = {}

    for idx, label in enumerate(dataset.targets):
        indices_by_class.setdefault(label, []).append(idx)

    chosen = []

    for label, indices in sorted(indices_by_class.items()):
        k = min(samples_per_class, len(indices))
        chosen.extend(rng.sample(indices, k))

    rng.shuffle(chosen)

    return Subset(dataset, chosen)


def get_dataloaders(
    num_workers: int = 2,
    train_samples_per_class: int = 15000
):
    """Load a larger balanced training set and stronger augmentation for better generalization."""

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.15,
            hue=0.05,
        ),
        transforms.RandomResizedCrop(
            224,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.08), value=0),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(
        str(DATASET_PATH / "train"),
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        str(DATASET_PATH / "valid"),
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        str(DATASET_PATH / "test"),
        transform=eval_transform,
    )

    if train_samples_per_class is not None:
        available_per_class = min(
            len([idx for idx, label in enumerate(train_dataset.targets) if label == cls])
            for cls in set(train_dataset.targets)
        )
        effective_samples = min(train_samples_per_class, available_per_class)
        train_dataset = _balanced_subset(train_dataset, effective_samples)

        total = effective_samples * 2

        print(
            f"Using {effective_samples:,} samples/class "
            f"→ {total:,} training images total"
        )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )

    print("Classes:", train_dataset.dataset.classes if isinstance(train_dataset, Subset) else train_dataset.classes)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    print("Train:", len(train_loader.dataset))
    print("Valid:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))