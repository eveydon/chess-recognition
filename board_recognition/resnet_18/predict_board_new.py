"""
predict_board.py

Full pipeline on one image:
  image -> board_locator (find 8x8 grid) -> warp -> 64 squares -> ResNet-18 -> board

Output uses the group notebook's format:
  rows[0] is rank 8 (black's back rank), rows[7] is rank 1, column 0 is file a.
  Letters: K Q R B T(knight) P for white, lowercase for black, "." for empty.

Two ways to use it:

1. From the terminal (prints the board and saves files):
     py predict_board.py --image real_photos\\IMG_5741.jpeg
     py predict_board.py --image real_photos\\IMG_5741.jpeg --flip
     py predict_board.py --img-id 8            (Kaggle dataset image)
   Saves:
     output/board_state.json        {"rows": [...8 strings...], "fen": "..."}
     output/prediction_<name>.png   top-down board with the predicted letters

2. From the webpage (import it):
     from predict_board import predict_board
     result = predict_board(frame_bgr, flip=False)
     if result is not None:
         rows, confidence, fen = result

Board orientation: a real chessboard always has a dark square at a1, which
leaves two possible orientations (180 degrees apart). The script assumes the
photo is taken from white's side (a1 nearest the photo's bottom-left). If the
camera is on black's side, use --flip (or flip=True from the webpage).
"""

import argparse
import json
import os
import sqlite3

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from board_locator import locate_board, SQUARE_SIZE, WARP_SIZE

DB_PATH = os.path.join("dataset", "dataset.db")
IMAGE_DIR = os.path.join("dataset", "data")
MODEL_PATH = os.path.join("models", "resnet18_squares_real.pt")
MAX_SIDE = 1600   # big phone photos are shrunk to this before finding the grid

# model class name -> notebook letter
NOTEBOOK_LETTER = {
    "empty": ".",
    "white_pawn": "P", "white_rook": "R", "white_knight": "T",
    "white_bishop": "B", "white_queen": "Q", "white_king": "K",
    "black_pawn": "p", "black_rook": "r", "black_knight": "t",
    "black_bishop": "b", "black_queen": "q", "black_king": "k",
}
# where each corner square must end up, in board units (x right, y down, 0..8)
TARGET = {"a8": (0.5, 0.5), "h8": (7.5, 0.5), "h1": (7.5, 7.5), "a1": (0.5, 7.5)}

_MODEL_CACHE = {}


def rotate_uv(u, v, k):
    """Quarter-turn k (clockwise) of board coordinates in the 0..8 square."""
    for _ in range(k % 4):
        u, v = 8 - v, u
    return u, v


def oriented_warp(image, corners, k):
    """Warp so that the result is in notebook orientation (a1 bottom-left)."""
    base = [(0, 0), (8, 0), (8, 8), (0, 8)]
    dst = np.float32([rotate_uv(u, v, k) for u, v in base]) * SQUARE_SIZE
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return cv2.warpPerspective(image, M, (WARP_SIZE, WARP_SIZE), flags=cv2.INTER_AREA)


def a1_dark_turns(image, corners):
    """The two quarter-turn values that put a dark square at a1 (bottom-left)."""
    gray = cv2.cvtColor(oriented_warp(image, corners, 0), cv2.COLOR_BGR2GRAY).astype(np.float32)
    S = SQUARE_SIZE
    m = np.array([[np.median(gray[r * S + 15:r * S + S - 15, c * S + 15:c * S + S - 15])
                   for c in range(8)] for r in range(8)])
    even = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0
    # with k=0 the bottom-left cell (row 7, col 0) is an odd cell
    odd_is_dark = np.median(m[~even]) < np.median(m[even])
    return [0, 2] if odd_is_dark else [1, 3]


def white_side_turn(image, corners, turns):
    """
    Of the two allowed turns, pick the one that puts a1 nearest the photo's
    bottom-left corner, i.e. assume the photo is taken from white's side.
    """
    h, w = image.shape[:2]
    base = [(0, 0), (8, 0), (8, 8), (0, 8)]
    best_k, best_score = turns[0], None
    for k in turns:
        rotated = [rotate_uv(u, v, k) for u, v in base]
        i = rotated.index((0, 8))            # which detected corner becomes a1
        x, y = corners[i]
        score = y / h - x / w                # bottom-left = big y, small x
        if best_score is None or score > best_score:
            best_k, best_score = k, score
    return best_k


def orientation_from_annotations(corners, annotations, allowed=(0, 1, 2, 3)):
    """Pick the allowed quarter turn that puts the annotated a1/a8/h8/h1 nearest their places."""
    M = cv2.getPerspectiveTransform(np.float32(corners),
                                    np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]))
    best_k, best_err = 0, None
    for k in allowed:
        err = 0.0
        for name, (x, y) in annotations.items():
            u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0]
            ru, rv = rotate_uv(u, v, k)
            tu, tv = TARGET[name]
            err += (ru - tu) ** 2 + (rv - tv) ** 2
        if best_err is None or err < best_err:
            best_k, best_err = k, err
    return best_k


def load_model(device):
    """Loads the model once and reuses it (important for the live webpage)."""
    key = (MODEL_PATH, str(device))
    if key not in _MODEL_CACHE:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        classes = checkpoint["classes"]
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        tf = transforms.Compose([
            transforms.Resize((checkpoint["image_size"], checkpoint["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ])
        _MODEL_CACHE[key] = (model, classes, tf)
    return _MODEL_CACHE[key]


def find_corners(image, rough_points=None):
    """locate_board on a shrunk copy of big photos; corners returned in full-size pixels."""
    h, w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        rough = None if rough_points is None else [(x * scale, y * scale) for x, y in rough_points]
        corners = locate_board(small, rough)
        return None if corners is None else corners / scale
    return locate_board(image, rough_points)


def to_fen(rows):
    fen_rows = []
    for row in rows:
        out, empties = "", 0
        for ch in row:
            if ch == ".":
                empties += 1
                continue
            if empties:
                out += str(empties)
                empties = 0
            out += {"T": "N", "t": "n"}.get(ch, ch)
        if empties:
            out += str(empties)
        fen_rows.append(out)
    return "/".join(fen_rows)


def classify(board_img):
    """board_img: 640x640 oriented warp. Returns (rows, confidence 8x8 array)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, tf = load_model(device)
    crops = []
    for r in range(8):
        for c in range(8):
            crop = board_img[r * SQUARE_SIZE:(r + 1) * SQUARE_SIZE, c * SQUARE_SIZE:(c + 1) * SQUARE_SIZE]
            crops.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(crops).to(device)), dim=1).cpu().numpy()
    pred = probs.argmax(1).reshape(8, 8)
    conf = probs.max(1).reshape(8, 8)
    rows = ["".join(NOTEBOOK_LETTER[classes[pred[r, c]]] for c in range(8)) for r in range(8)]
    return rows, conf


def predict_board(image, flip=False):
    """
    For the webpage.
    image: BGR numpy array (camera frame or cv2.imread)
    flip:  turn the board 180 degrees

    Returns (rows, confidence, fen), or None if no board is found:
      rows        8 strings, rank 8 first, e.g. ["rtbqkbtr", "pppppppp", ...]
      confidence  8x8 list of floats 0..1, same layout as rows
      fen         board part of FEN, e.g. "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    """
    corners = find_corners(image)
    if corners is None:
        return None
    turns = a1_dark_turns(image, corners)
    k = white_side_turn(image, corners, turns)
    if flip:
        k = [t for t in turns if t != k][0]
    rows, conf = classify(oriented_warp(image, corners, k))
    confidence = [[float(conf[r, c]) for c in range(8)] for r in range(8)]
    return rows, confidence, to_fen(rows)


def save_preview(board_img, rows, conf, path, min_confidence):
    preview = board_img.copy()
    for i in range(9):
        p = i * SQUARE_SIZE
        cv2.line(preview, (p, 0), (p, WARP_SIZE), (0, 255, 0), 1)
        cv2.line(preview, (0, p), (WARP_SIZE, p), (0, 255, 0), 1)
    for r in range(8):
        for c in range(8):
            ch = rows[r][c]
            color = (0, 255, 255) if conf[r, c] >= min_confidence else (0, 0, 255)
            if ch != ".":
                org = (c * SQUARE_SIZE + 6, r * SQUARE_SIZE + 30)
                cv2.putText(preview, ch, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
                cv2.putText(preview, ch, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(preview, str(8 - r), (WARP_SIZE - 18, r * SQUARE_SIZE + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    for c in range(8):
        cv2.putText(preview, "abcdefgh"[c], (c * SQUARE_SIZE + 62, WARP_SIZE - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    cv2.imwrite(path, preview)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-id", type=int, help="Kaggle dataset image number")
    parser.add_argument("--image", help="path to any board photo")
    parser.add_argument("--flip", action="store_true", help="turn the board 180 degrees")
    parser.add_argument("--min-confidence", type=float, default=0.6)
    args = parser.parse_args()

    if args.img_id is None and args.image is None:
        parser.error("give --image PATH or --img-id N")

    path = os.path.join(IMAGE_DIR, f"{args.img_id}.png") if args.img_id is not None else args.image
    name = str(args.img_id) if args.img_id is not None else os.path.splitext(os.path.basename(path))[0]
    image = cv2.imread(path)
    if image is None:
        print(f"Could not read image: {path}")
        return
    h, w = image.shape[:2]
    print(f"Image: {path} ({w}x{h})")
    print(f"Model: {MODEL_PATH}")

    annotations = None
    if args.img_id is not None:
        connection = sqlite3.connect(DB_PATH)
        ann = connection.execute("SELECT square, x, y FROM board WHERE img_id = ?", (args.img_id,)).fetchall()
        connection.close()
        annotations = {sq: (x * w, y * h) for sq, x, y in ann}

    corners = find_corners(image, list(annotations.values()) if annotations else None)
    if corners is None:
        print("Board not found in this image (the grid check rejected every candidate).")
        return

    turns = a1_dark_turns(image, corners)
    if annotations:
        k = orientation_from_annotations(corners, annotations, turns)
    else:
        k = white_side_turn(image, corners, turns)
        if args.flip:
            k = [t for t in turns if t != k][0]
    board_img = oriented_warp(image, corners, k)
    rows, conf = classify(board_img)
    fen = to_fen(rows)

    print()
    print("Predicted board (rank 8 at top, file a on the left):")
    print()
    for r, row in enumerate(rows):
        print(f"{8 - r}  " + " ".join(row))
    print("   " + " ".join("abcdefgh"))
    print()
    print(f"FEN: {fen}")

    unsure = [(f"{'abcdefgh'[c]}{8 - r}", rows[r][c], conf[r, c])
              for r in range(8) for c in range(8) if conf[r, c] < args.min_confidence]
    if unsure:
        print("Low-confidence squares:")
        for sq, ch, p in unsure:
            print(f"  {sq}: {ch} ({p:.2f})")

    os.makedirs("output", exist_ok=True)
    png = os.path.join("output", f"prediction_{name}.png")
    save_preview(board_img, rows, conf, png, args.min_confidence)
    with open(os.path.join("output", "board_state.json"), "w") as f:
        json.dump({"source": path, "rows": rows, "fen": fen}, f, indent=2)
    print()
    print(f"Saved {png} and {os.path.join('output', 'board_state.json')}")
    if not annotations:
        print("Assumed the photo is taken from white's side; use --flip if it's from black's side")


if __name__ == "__main__":
    main()
