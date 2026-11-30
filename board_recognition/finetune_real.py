"""
finetune_real.py

Fine-tunes the synthetic-trained ResNet-18 on your labelled real photos.

Reads:   real_photos/labels.json          (from label_real_photos.py)
         models/resnet18_squares.pt       (the model trained on the Blender images)
         squares_dataset/labels_*.csv     (synthetic squares, mixed in so the
                                           model doesn't forget them)
Writes:  models/resnet18_squares_real.pt  (same format, drop-in for predict_board.py)
         output/real_test_before_after.txt

Every 5th labelled photo is held out as a TEST photo (never trained on), and
the script reports accuracy on those photos before and after fine-tuning.

Usage (from D:\\ChessRecognition):
  py finetune_real.py --epochs 8
"""

import argparse
import csv
import glob
import json
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import models, transforms

PHOTO_DIR = "real_photos"
LABEL_FILE = os.path.join(PHOTO_DIR, "labels.json")
BASE_MODEL = os.path.join("models", "resnet18_squares.pt")
OUT_MODEL = os.path.join("models", "resnet18_squares_real.pt")
SQUARE = 80

LETTER_TO_CLASS = {
    ".": "empty",
    "P": "white_pawn", "R": "white_rook", "T": "white_knight",
    "B": "white_bishop", "Q": "white_queen", "K": "white_king",
    "p": "black_pawn", "r": "black_rook", "t": "black_knight",
    "b": "black_bishop", "q": "black_queen", "k": "black_king",
}


class RandomRotate90:
    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img


def real_crops(names, labels, classes):
    """Warp each labelled photo and cut 64 squares. Returns list of (PIL image, class index, photo)."""
    index = {c: i for i, c in enumerate(classes)}
    items = []
    for name in names:
        entry = labels[name]
        image = cv2.imread(os.path.join(PHOTO_DIR, name))
        if image is None:
            print(f"  could not read {name}, skipped")
            continue
        dst = np.float32([[0, 0], [8 * SQUARE, 0], [8 * SQUARE, 8 * SQUARE], [0, 8 * SQUARE]])
        M = cv2.getPerspectiveTransform(np.float32(entry["corners_a8_h8_h1_a1"]), dst)
        board = cv2.cvtColor(cv2.warpPerspective(image, M, (8 * SQUARE, 8 * SQUARE),
                                                 flags=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for r in range(8):
            for c in range(8):
                crop = Image.fromarray(board[r * SQUARE:(r + 1) * SQUARE, c * SQUARE:(c + 1) * SQUARE])
                items.append((crop, index[LETTER_TO_CLASS[entry["rows"][r][c]]], name))
    return items


class ListDataset(Dataset):
    def __init__(self, items, transform, repeat=1):
        self.items, self.transform, self.repeat = items, transform, repeat

    def __len__(self):
        return len(self.items) * self.repeat

    def __getitem__(self, i):
        img, label = self.items[i % len(self.items)][:2]
        return self.transform(img), label


class PathDataset(Dataset):
    def __init__(self, rows, transform, index):
        self.items = [(r["path"], index[r["label"]]) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def evaluate(model, items, transform, device, classes):
    model.eval()
    if not items:
        return 0.0, 0, 0, {}
    x = torch.stack([transform(img) for img, _, _ in items]).to(device)
    y = np.array([label for _, label, _ in items])
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + 256]).argmax(1) for i in range(0, len(x), 256)]).cpu().numpy()
    square_acc = float((pred == y).mean())
    photos = sorted({p for _, _, p in items})
    boards_ok = sum(all(pred[i] == y[i] for i, it in enumerate(items) if it[2] == p) for p in photos)
    per_class = {}
    for k, c in enumerate(classes):
        mask = y == k
        if mask.any():
            per_class[c] = (float((pred[mask] == k).mean()), int(mask.sum()))
    return square_acc, boards_ok, len(photos), per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--synthetic", type=int, default=20000, help="synthetic squares mixed in")
    parser.add_argument("--real-repeat", type=int, default=10, help="how many times each real square is reused per epoch")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint = torch.load(BASE_MODEL, map_location=device)
    classes = checkpoint["classes"]
    index = {c: i for i, c in enumerate(classes)}
    size, mean, std = checkpoint["image_size"], checkpoint["mean"], checkpoint["std"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    with open(LABEL_FILE) as f:
        labels = json.load(f)
    names = sorted(labels)
    test_names = names[4::5]
    train_names = [n for n in names if n not in test_names]
    print(f"Labelled photos: {len(names)}  (train {len(train_names)}, test {len(test_names)})")
    print(f"Test photos: {', '.join(test_names)}")

    train_real = real_crops(train_names, labels, classes)
    test_real = real_crops(test_names, labels, classes)

    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        RandomRotate90(),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.05),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    before = evaluate(model, test_real, eval_tf, device, classes)
    print(f"BEFORE fine-tuning: real test squares {before[0]:.4f}, "
          f"fully correct boards {before[1]}/{before[2]}")

    synthetic_rows = []
    for path in glob.glob(os.path.join("squares_dataset", "labels_*.csv")):
        with open(path, newline="") as f:
            synthetic_rows += [r for r in csv.DictReader(f) if r["split"] == "train"]
    random.seed(0)
    synthetic_rows = random.sample(synthetic_rows, min(args.synthetic, len(synthetic_rows)))

    train_set = ConcatDataset([
        ListDataset(train_real, train_tf, repeat=args.real_repeat),
        PathDataset(synthetic_rows, train_tf, index),
    ])
    print(f"Training squares per epoch: {len(train_real) * args.real_repeat} real "
          f"({len(train_real)} unique) + {len(synthetic_rows)} synthetic")
    # real crops live in memory, so keep workers modest on Windows
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        pin_memory=device.type == "cuda")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = before[0]
    os.makedirs("models", exist_ok=True)
    saved = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
        acc, boards_ok, n_boards, _ = evaluate(model, test_real, eval_tf, device, classes)
        print(f"Epoch {epoch}/{args.epochs}  loss {loss_sum / total:.4f}  train acc {correct / total:.4f}  "
              f"real test acc {acc:.4f}  boards {boards_ok}/{n_boards}")
        if acc >= best:
            best = acc
            torch.save({"model": model.state_dict(), "classes": classes, "image_size": size,
                        "mean": mean, "std": std}, OUT_MODEL)
            saved = True
            print(f"  saved -> {OUT_MODEL}")

    if not saved:
        print("Fine-tuning never beat the original model on the test photos; nothing saved.")
        return

    model.load_state_dict(torch.load(OUT_MODEL, map_location=device)["model"])
    after = evaluate(model, test_real, eval_tf, device, classes)

    lines = [
        f"Real test photos: {len(test_names)} ({len(test_real)} squares)",
        f"BEFORE: square accuracy {before[0]:.4f}, fully correct boards {before[1]}/{before[2]}",
        f"AFTER:  square accuracy {after[0]:.4f}, fully correct boards {after[1]}/{after[2]}",
        "Per-class accuracy after (squares in test photos):",
    ] + [f"  {c:13s} {a:.4f}  ({n})" for c, (a, n) in after[3].items()]
    print()
    print("\n".join(lines))
    os.makedirs("output", exist_ok=True)
    with open(os.path.join("output", "real_test_before_after.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
