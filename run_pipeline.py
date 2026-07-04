#!/usr/bin/env python3
"""Brain MRI capstone training pipeline (ResNet-18 transfer learning)."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class Config:
    data_dir: Path
    project_root: Path
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 0
    head_epochs: int = 5
    finetune_epochs: int = 12
    lr: float = 1e-4
    patience: int = 3
    image_size: int = 224


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_images(data_dir: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label_idx, class_name in enumerate(CLASSES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}. See data/README.md for setup."
            )
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, label_idx))
    if not samples:
        raise FileNotFoundError(f"No images found under {data_dir}")
    return samples


def stratified_split(
    samples: list[tuple[Path, int]], seed: int
) -> tuple[list, list, list]:
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )
    train = list(zip(train_paths, train_labels))
    val = list(zip(val_paths, val_labels))
    test = list(zip(test_paths, test_labels))
    return train, val, test


def save_split_files(
    splits_dir: Path, train: list, val: list, test: list
) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        with open(splits_dir / f"{name}.txt", "w", encoding="utf-8") as f:
            for path, label in split:
                f.write(f"{path}\t{CLASSES[label]}\n")


class BrainMRIDataset(Dataset):
    def __init__(
        self, samples: list[tuple[Path, int]], transform: transforms.Compose
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return self.transform(image), label


def build_transforms(image_size: int) -> tuple[
    transforms.Compose, transforms.Compose
]:
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf


def build_model(num_classes: int = 4, freeze_backbone: bool = False) -> nn.Module:
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = not freeze_backbone
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        if is_train:
            optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        if is_train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
) -> dict:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    best_state = None
    best_val_loss = float("inf")
    stale_epochs = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate_model(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    report = classification_report(
        all_labels, all_preds, target_names=CLASSES, output_dict=True
    )
    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro"),
        "classification_report": report,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def plot_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def create_smoke_dataset(root: Path, per_class: int = 8) -> Path:
    """Create tiny synthetic dataset for pipeline verification only."""
    smoke_dir = root / "data" / "raw" / "smoke_test"
    rng = np.random.default_rng(42)
    for class_name in CLASSES:
        class_dir = smoke_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        offset = CLASSES.index(class_name) * 20
        for i in range(per_class):
            arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            arr[:, :, 0] = np.clip(arr[:, :, 0] + offset, 0, 255)
            Image.fromarray(arr).save(class_dir / f"{class_name}_{i:03d}.jpg")
    return smoke_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Brain MRI capstone pipeline")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to final_dataset_clean (default: data/raw/final_dataset_clean)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run on tiny synthetic data to verify the pipeline",
    )
    parser.add_argument(
        "--skip-frozen-baseline",
        action="store_true",
        help="Skip frozen-backbone baseline training",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    cfg = Config(
        data_dir=args.data_dir
        or project_root / "data" / "raw" / "final_dataset_clean",
        project_root=project_root,
    )

    if args.smoke_test:
        cfg.data_dir = create_smoke_dataset(project_root)
        cfg.head_epochs = 2
        cfg.finetune_epochs = 3
        cfg.batch_size = 8
        print(f"Smoke test mode: using {cfg.data_dir}")

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    samples = discover_images(cfg.data_dir)
    class_counts = {c: 0 for c in CLASSES}
    for _, label in samples:
        class_counts[CLASSES[label]] += 1
    print("Class counts:", class_counts)
    print(f"Total images: {len(samples)}")

    train, val, test = stratified_split(samples, cfg.seed)
    save_split_files(project_root / "splits", train, val, test)
    print(f"Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    train_tf, eval_tf = build_transforms(cfg.image_size)
    train_loader = DataLoader(
        BrainMRIDataset(train, train_tf),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        BrainMRIDataset(val, eval_tf),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        BrainMRIDataset(test, eval_tf),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    results_dir = project_root / "results"
    checkpoints_dir = project_root / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict = {
        "dataset": str(cfg.data_dir),
        "smoke_test": args.smoke_test,
        "class_counts": class_counts,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "device": str(device),
    }

    if not args.skip_frozen_baseline:
        print("\n=== Baseline A: frozen backbone, train head only ===")
        frozen_model = build_model(freeze_backbone=True).to(device)
        frozen_history = train_model(
            frozen_model,
            train_loader,
            val_loader,
            device,
            epochs=cfg.head_epochs,
            lr=cfg.lr,
            patience=cfg.patience,
        )
        frozen_eval = evaluate_model(frozen_model, test_loader, device)
        metrics["frozen_backbone"] = {
            "history": frozen_history,
            "test_accuracy": frozen_eval["accuracy"],
            "test_macro_f1": frozen_eval["macro_f1"],
            "classification_report": frozen_eval["classification_report"],
        }
        print(
            f"Frozen baseline test accuracy: {frozen_eval['accuracy']:.4f}, "
            f"macro-F1: {frozen_eval['macro_f1']:.4f}"
        )

    print("\n=== Main model B: full fine-tune ===")
    model = build_model(freeze_backbone=False).to(device)
    finetune_history = train_model(
        model,
        train_loader,
        val_loader,
        device,
        epochs=cfg.finetune_epochs,
        lr=cfg.lr,
        patience=cfg.patience,
    )
    checkpoint_path = checkpoints_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "image_size": cfg.image_size,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint: {checkpoint_path}")

    test_eval = evaluate_model(model, test_loader, device)
    metrics["finetune"] = {
        "history": finetune_history,
        "test_accuracy": test_eval["accuracy"],
        "test_macro_f1": test_eval["macro_f1"],
        "classification_report": test_eval["classification_report"],
    }
    print(
        f"Fine-tune test accuracy: {test_eval['accuracy']:.4f}, "
        f"macro-F1: {test_eval['macro_f1']:.4f}"
    )

    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrix(test_eval["y_true"], test_eval["y_pred"], cm_path)

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {cm_path}")


if __name__ == "__main__":
    main()
