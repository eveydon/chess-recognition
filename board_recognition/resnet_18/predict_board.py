"""
predict_board.py

Full pipeline on one image:
  image -> board_locator (find 8x8 grid) -> warp -> 64 squares -> ResNet-18 -> board

Output uses the group notebook's format:
  rows[0] is rank 8 (black's back rank), rows[7] is rank 1, column 0 is file a.
  Letters: K Q R B T(knight) P for white, lowercase for black, "." for empty.

Saves:
  output/board_state.json        {"rows": [...8 strings...], "fen": "..."}
  output/prediction_<name>.png   top-down board with the predicted letters drawn on

Board orientation: a real chessboard always has a dark square at a1, which
leaves two possible orientations (180 degrees apart). The picture alone can't
tell which side is white's, so:
  --img-id N : the dataset's a1/h8 annotations pick between the two
  --image P  : the first one is used; add --flip for the other one

Usage (from D:\\ChessRecognition):
  py predict_board.py --img-id 8
  py predict_board.py --image path\\to\\photo.png
  py predict_board.py --image path\\to\\photo.png --flip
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

from board_recognition.board_locator import locate_board, warp_board, SQUARE_SIZE, WARP_SIZE

DB_PATH = os.path.join("dataset", "dataset.db")
IMAGE_DIR = os.path.join("dataset", "data")
MODEL_PATH = os.path.join("board_recognition", "models", "resnet18_squares_real.pt")
ZOOM = 0.8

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


def rotate_uv(u, v, k):
    """Quarter-turn k (clockwise) of board coordinates in the 0..8 square."""
    for _ in range(k % 4):
        u, v = 8 - v, u
    return u, v


def a1_dark_turns(image, corners):
    """The two quarter-turn values that put a dark square at a1 (bottom-left)."""
    gray = cv2.cvtColor(oriented_warp(image, corners, 0), cv2.COLOR_BGR2GRAY).astype(np.float32)
    S = SQUARE_SIZE
    m = np.array([[np.median(gray[r * S + 15:r * S + S - 15, c * S + 15:c * S + S - 15])
                   for c in range(8)] for r in range(8)])
    even = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0
    # with k=0 the bottom-left cell (row 7, col 0) is an odd cell
    odd_is_dark = np.median(m[~even]) < np.median(m[even])
    # a quarter turn swaps which colour sits bottom-left
    return [0, 2] if odd_is_dark else [1, 3]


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
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    classes = checkpoint["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    tf = transforms.Compose([
        transforms.CenterCrop(int(SQUARE_SIZE * ZOOM)),
        transforms.Resize((checkpoint["image_size"], checkpoint["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
    ])
    return model, classes, tf


def oriented_warp(image, corners, k):
    """Warp so that the result is already in notebook orientation (a1 bottom-left)."""
    # corner i of `corners` is board point (0,0),(8,0),(8,8),(0,8); rotate those targets
    base = [(0, 0), (8, 0), (8, 8), (0, 8)]
    dst = np.float32([rotate_uv(u, v, k) for u, v in base]) * SQUARE_SIZE
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return cv2.warpPerspective(image, M, (WARP_SIZE, WARP_SIZE))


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


def predict_board(image, flip=False, return_probs=False):
    """
    image: BGR numpy array (camera frame or cv2.imread)
    flip:  turn the board 180 degrees

    Returns (rows, confidence, fen), or None if no board is found:
      rows        8 strings, rank 8 first, e.g. ["rtbqkbtr", "pppppppp", ...]
      confidence  8x8 list of floats 0..1, same layout as rows
      fen         board part of FEN, e.g. "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    """
    corners = locate_board(image)
    if corners is None:
        return None

    turns = a1_dark_turns(image, corners)
    k = turns[1] if flip else turns[0]
    board_img = oriented_warp(image, corners, k)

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
    confidence = [[float(conf[r, c]) for c in range(8)] for r in range(8)]
    fen = to_fen(rows)
    if return_probs:
        letters = [NOTEBOOK_LETTER[name] for name in classes]
        probs_grid = [[{letters[i]: float(probs[r * 8 + c, i]) for i in range(len(letters))}
                       for c in range(8)] for r in range(8)]
        return rows, confidence, fen, probs_grid
    return rows, confidence, fen
