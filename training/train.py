import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.cnn_model import DeepfakeCNN
from training.dataset import get_dataloaders
from training.early_stopping import EarlyStopping


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_pos_weight(train_loader, device):
    dataset = train_loader.dataset

    if hasattr(dataset, "indices"):
        all_targets = dataset.dataset.targets
        targets = [all_targets[i] for i in dataset.indices]
    else:
        targets = dataset.targets

    num_real = sum(1 for t in targets if t == 1)
    num_fake = len(targets) - num_real

    ratio = num_fake / num_real if num_real else 1.0

    print(
        f"Class counts — fake: {num_fake}, real: {num_real} "
        f"→ pos_weight: {ratio:.3f}"
    )

    return torch.tensor([ratio], dtype=torch.float, device=device)


def _unfreeze_more_layers(model):
    """
    Unfreeze the final three EfficientNet feature blocks.
    Blocks 6, 7 and 8 contain the deepest task-specific features.
    """
    for block in [model.backbone.features[6],
                  model.backbone.features[7],
                  model.backbone.features[8]]:
        for param in block.parameters():
            param.requires_grad = True

    print("Unfroze EfficientNet blocks 6, 7 & 8.")


def train(max_epochs=25, warmup_epochs=5, patience=6):

    device = _get_device()
    print(f"Using device: {device}")

    os.makedirs("saved_models", exist_ok=True)

    train_loader, val_loader, _ = get_dataloaders()

    model = DeepfakeCNN().to(device)

    resume_path = "saved_models/best_model.pth"
    resume_training = os.path.exists(resume_path)
    start_epoch = 0
    best_val_acc = 0.0
    phase = 1

    if resume_training:
        model.load_state_dict(torch.load(resume_path, map_location=device))
        _unfreeze_more_layers(model)
        start_epoch = warmup_epochs
        best_val_acc = 0.7489
        phase = 2
        print(
            f"Resuming from {resume_path} at epoch {start_epoch + 1} "
            f"with best validation accuracy {best_val_acc:.4f}."
        )

    pos_weight = _compute_pos_weight(train_loader, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Phase 1: classifier only
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    early_stopping = EarlyStopping(
        patience=patience,
        monitor="max"
    )

    if resume_training:
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-5,
            weight_decay=1e-4
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )

    epoch_bar = tqdm(
        range(start_epoch, max_epochs),
        desc="Training",
        unit="epoch"
    )

    for epoch in epoch_bar:

        # Phase 2
        if phase == 1 and epoch >= warmup_epochs:

            phase = 2

            print(
                f"\n--- Phase 2: unfreezing deeper EfficientNet layers "
                f"(epoch {epoch + 1}) ---"
            )

            _unfreeze_more_layers(model)

            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=1e-5,
                weight_decay=1e-4
            )

            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=2,
                min_lr=1e-6
            )

        # ---------------- TRAIN ----------------

        model.train()

        train_loss = 0.0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{max_epochs} [Train|Ph{phase}]",
            leave=False
        )

        for images, labels in train_bar:

            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss += loss.item()

            train_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss /= len(train_loader)

        # ---------------- VALIDATION ----------------

        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            val_bar = tqdm(
                val_loader,
                desc=f"Epoch {epoch + 1}/{max_epochs} [Val]",
                leave=False
            )

            for images, labels in val_bar:

                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

                predictions = (
                    outputs.sigmoid() >= 0.5
                ).float()

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

        val_loss /= len(val_loader)

        val_accuracy = (
            correct / total
            if total > 0
            else 0.0
        )

        # Save best model
        if val_accuracy > best_val_acc:

            best_val_acc = val_accuracy

            torch.save(
                model.state_dict(),
                "saved_models/best_model.pth"
            )

            print(
                f"  ✓ New best validation accuracy: "
                f"{best_val_acc:.4f}"
            )

        scheduler.step(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_accuracy:.4f}",
            lr=f"{current_lr:.2e}",
            phase=phase
        )

        print(
            f"Epoch {epoch + 1}/{max_epochs} "
            f"[Ph{phase}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f} "
            f"lr={current_lr:.2e}"
        )

        early_stopping(val_accuracy)

        if early_stopping.early_stop:

            print(
                f"Early stopping at epoch {epoch + 1} "
                f"best_val_acc={best_val_acc:.4f}"
            )

            break

    print(
        f"\nTraining complete. "
        f"Best val_acc={best_val_acc:.4f}"
    )


if __name__ == "__main__":
    train()