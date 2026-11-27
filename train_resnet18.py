"""
train_resnet18.py

Trains a 13-class ResNet-18 on the square crops made by build_square_dataset.py.

Reads:   squares_dataset/labels_*.csv  (path, label, split, ...)
Writes:  models/resnet18_squares.pt          best model (by validation accuracy)
         output/confusion_matrix.png         test-set confusion matrix
         output/training_log.csv             loss/accuracy per epoch

Usage (from D:\\ChessRecognition):
  py train_resnet18.py --epochs 10
"""

import argparse
import csv
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = [
    "empty",
    "white_pawn", "white_rook", "white_knight", "white_bishop", "white_queen", "white_king",
    "black_pawn", "black_rook", "black_knight", "black_bishop", "black_queen", "black_king",
]
CLASS_TO_INDEX = {c: i for i, c in enumerate(CLASSES)}
IMAGE_SIZE = 112
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class RandomRotate90:
    """Boards are warped in a random orientation, so any 90-degree turn is a valid square."""
    def __call__(self, img):
        k = np.random.randint(4)
        return img.rotate(90 * k) if k else img


def read_labels():
    rows = []
    for path in sorted(glob.glob(os.path.join("squares_dataset", "labels_*.csv"))):
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise FileNotFoundError("No squares_dataset/labels_*.csv found. Run build_square_dataset.py first.")
    return rows


class SquareDataset(Dataset):
    def __init__(self, rows, transform):
        self.items = [(r["path"], CLASS_TO_INDEX[r["label"]]) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def build_model(pretrained):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
                confusion[t, p] += 1
    return correct / max(total, 1), confusion


def save_confusion_png(confusion, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=60, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    peak = confusion.max() if confusion.max() > 0 else 1
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if confusion[i, j]:
                ax.text(j, i, str(confusion[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if confusion[i, j] > peak / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="start from random weights instead of ImageNet")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  <-- WARNING: no GPU found, training will be slow"))

    rows = read_labels()
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for s, r in by_split.items():
        print(f"{s}: {len(r)} squares")

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        RandomRotate90(),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.03),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    pin = device.type == "cuda"
    train_loader = DataLoader(SquareDataset(by_split["train"], train_tf), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=pin,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(SquareDataset(by_split["val"], eval_tf), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(SquareDataset(by_split["test"], eval_tf), batch_size=args.batch_size,
                             num_workers=args.workers, pin_memory=pin)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=max(1, len(train_loader)))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)
    model_path = os.path.join("models", "resnet18_squares.pt")
    log_path = os.path.join("output", "training_log.csv")
    best_val = -1.0

    with open(log_path, "w", newline="") as log_file:
        log = csv.writer(log_file)
        log.writerow(["epoch", "train_loss", "train_acc", "val_acc", "seconds"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            loss_sum, correct, total = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += loss.item() * y.numel()
                correct += (out.argmax(1) == y).sum().item()
                total += y.numel()

            val_acc, _ = evaluate(model, val_loader, device)
            seconds = time.time() - t0
            train_loss, train_acc = loss_sum / max(total, 1), correct / max(total, 1)
            print(f"Epoch {epoch}/{args.epochs}  loss {train_loss:.4f}  train acc {train_acc:.4f}  "
                  f"val acc {val_acc:.4f}  ({seconds:.0f}s)")
            log.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{val_acc:.4f}", f"{seconds:.0f}"])
            log_file.flush()

            if val_acc > best_val:
                best_val = val_acc
                torch.save({"model": model.state_dict(), "classes": CLASSES, "image_size": IMAGE_SIZE,
                            "mean": MEAN, "std": STD}, model_path)
                print(f"  saved best model -> {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_acc, confusion = evaluate(model, test_loader, device)

    print()
    print(f"Best val accuracy: {best_val:.4f}")
    print(f"Test accuracy:     {test_acc:.4f}")
    print("Per-class test accuracy:")
    for i, c in enumerate(CLASSES):
        n = confusion[i].sum()
        print(f"  {c:13s} {confusion[i, i] / n:.4f}  ({n} squares)" if n else f"  {c:13s} (no test squares)")

    png = os.path.join("output", "confusion_matrix.png")
    save_confusion_png(confusion, png, f"ResNet-18 test confusion matrix (acc {test_acc:.4f})")
    print(f"Confusion matrix: {png}")


if __name__ == "__main__":
    main()
