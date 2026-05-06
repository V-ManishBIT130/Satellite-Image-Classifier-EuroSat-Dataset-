"""
train_pure_eurosat.py
====================
Train a pure EuroSAT ResNet50 classifier with a fixed 70/15/15 split.
"""

import pickle
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm


SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_CLASSES = 10
PATIENCE = 7

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


class TransformDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        return self.transform(image), label


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms():
    train_tf = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.0,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return train_tf, eval_tf


def load_or_create_split_indices(dataset_len, split_file, seed):
    if split_file.exists():
        with open(split_file, "rb") as f:
            data = pickle.load(f)
        if data.get("dataset_len") == dataset_len and data.get("seed") == seed:
            return data["indices"]

    gen = torch.Generator()
    gen.manual_seed(seed)
    indices = torch.randperm(dataset_len, generator=gen).tolist()
    with open(split_file, "wb") as f:
        pickle.dump(
            {
                "seed": seed,
                "dataset_len": dataset_len,
                "indices": indices,
            },
            f,
        )
    return indices


def evaluate(model, loader, device, criterion):
    model.eval()
    total = 0
    correct = 0
    loss_total = 0.0
    all_preds = []
    all_true = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            batch_size = labels.size(0)
            total += batch_size
            correct += (preds == labels).sum().item()
            loss_total += loss.item() * batch_size

            all_preds.extend(preds.cpu().numpy().tolist())
            all_true.extend(labels.cpu().numpy().tolist())

    avg_loss = loss_total / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc, all_true, all_preds


def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset_root = Path("./data/EuroSAT")
    if not dataset_root.exists():
        raise FileNotFoundError(
            "Expected dataset at ./data/EuroSAT/. "
            "Please extract EuroSAT so class folders are directly under this path."
        )

    base_dataset = datasets.ImageFolder(root=str(dataset_root), transform=None)
    class_names = base_dataset.classes
    if class_names != CLASS_NAMES:
        raise ValueError(f"Class order mismatch: {class_names}")
    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, found {len(class_names)}")

    split_file = Path("split_indices.pkl")
    indices = load_or_create_split_indices(len(base_dataset), split_file, SEED)

    train_n = int(0.70 * len(indices))
    val_n = int(0.15 * len(indices))
    test_n = len(indices) - train_n - val_n

    train_idx = indices[:train_n]
    val_idx = indices[train_n:train_n + val_n]
    test_idx = indices[train_n + val_n:]

    print(
        f"Split sizes - train: {len(train_idx)} | val: {len(val_idx)} | "
        f"test: {len(test_idx)}"
    )

    train_tf, eval_tf = build_transforms()
    train_ds = TransformDataset(Subset(base_dataset, train_idx), train_tf)
    val_ds = TransformDataset(Subset(base_dataset, val_idx), eval_tf)
    test_ds = TransformDataset(Subset(base_dataset, test_idx), eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(2048, NUM_CLASSES)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{EPOCHS} [Train]", leave=False)
        for images, labels in train_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            preds = outputs.argmax(dim=1)
            batch_size = labels.size(0)
            train_loss_total += loss.item() * batch_size
            train_correct += (preds == labels).sum().item()
            train_total += batch_size

            train_bar.set_postfix(
                loss=f"{train_loss_total / max(train_total, 1):.4f}",
                acc=f"{train_correct / max(train_total, 1):.4f}",
            )

        train_loss = train_loss_total / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_acc": best_val_acc,
                    "class_names": class_names,
                    "split_seed": SEED,
                },
                "eurosat_resnet50_pure_best.pth",
            )
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

    if not Path("eurosat_resnet50_pure_best.pth").exists():
        raise RuntimeError("No checkpoint saved. Training may have failed.")

    epochs_done = len(train_accs)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs_done + 1), train_accs, label="Train Accuracy")
    plt.plot(range(1, epochs_done + 1), val_accs, label="Val Accuracy")
    plt.axvline(x=best_epoch, linestyle="--", color="gray", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("EuroSAT Pure ResNet50 Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("accuracy_curve_pure.png", dpi=150)
    plt.close()
    print("Saved accuracy_curve_pure.png")

    checkpoint = torch.load(
        "eurosat_resnet50_pure_best.pth",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, test_acc, all_true, all_pred = evaluate(model, test_loader, device, criterion)

    print("\nClassification report:\n")
    print(
        classification_report(
            all_true,
            all_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        all_true,
        all_pred,
        labels=list(range(NUM_CLASSES)),
        normalize="true",
    )

    plt.figure(figsize=(12, 10))
    try:
        import seaborn as sns
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
    except ImportError:
        plt.imshow(cm, cmap="Blues", interpolation="nearest")
        plt.colorbar()
        plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        plt.yticks(range(len(class_names)), class_names)

    plt.title("EuroSAT Pure ResNet50 - Test Set Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("confusion_matrix_pure.png", dpi=150)
    plt.close()
    print("Saved confusion_matrix_pure.png")

    per_class_acc = (np.diag(cm) * 100.0).tolist()

    print("\n" + "=" * 50)
    print("EUROSAT PURE MODEL - FINAL RESULTS")
    print("=" * 50)
    print(f"Best Val Accuracy  : {best_val_acc * 100:.2f}% (epoch {best_epoch})")
    print(
        f"Test Set Accuracy  : {test_acc * 100:.2f}% "
        f"(on {len(test_idx)} held-out images)"
    )
    print("\nPer-class Test Accuracy:")
    for name, acc in zip(class_names, per_class_acc):
        print(f"  {name:<22}: {acc:.2f}%")
    print("=" * 50)
    print("Model saved: eurosat_resnet50_pure_best.pth")


if __name__ == "__main__":
    main()
