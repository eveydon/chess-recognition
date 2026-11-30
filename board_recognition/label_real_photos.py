"""
label_real_photos.py

Prepares real chessboard photos for fine-tuning, using the positions you
already wrote in real_photos\\positions.txt (one line per photo):
    IMG_5713:b1k3r1/1p6/6n1/6P1/4p3/P6R/1P4B1/R3Q2K

For each photo:
  1. The 8x8 grid is found automatically (board_locator).
  2. Orientation (which corner is a1) is picked automatically: the script
     tries all 4 turns and keeps the one where the occupied squares best
     match the FEN.
  3. If either step is unsure, a window opens so you can fix it:
       ENTER = looks right    R = rotate 90 degrees
       M     = click the 4 corners of the 8x8 squares yourself
       S     = skip this photo
  4. Everything is saved to real_photos\\labels.json, and a check image with
     the FEN letters drawn on every board is saved to
     output\\real_label_check.png. Open it and make sure each letter sits on
     its piece.

Usage (from D:\\ChessRecognition):
  py label_real_photos.py             automatic, asks only when unsure
  py label_real_photos.py --review    show every photo in the window
  py label_real_photos.py --redo      ignore labels.json and start over
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np

from board_locator import locate_board

PHOTO_DIR = "real_photos"
POSITIONS_FILE = os.path.join(PHOTO_DIR, "positions.txt")
LABEL_FILE = os.path.join(PHOTO_DIR, "labels.json")
CHECK_IMAGE = os.path.join("output", "real_label_check.png")
VIEW = 640
MAX_SIDE = 1600          # photos are shrunk to this for grid detection
MIN_MARGIN = 5.0         # orientation score gap below which we ask you
WINDOW = "ENTER ok | R rotate | M click corners | S skip"


# ---------- positions ----------

def parse_fen(text):
    """FEN board part -> 8 strings in notebook letters (T/t knight, . empty), or None."""
    text = text.strip().split(" ")[0]
    ranks = text.split("/")
    if len(ranks) != 8:
        return None
    rows = []
    for rank in ranks:
        row = ""
        for ch in rank:
            if ch.isdigit():
                row += "." * int(ch)
            elif ch in "KQRBNPTkqrbnpt":
                row += {"N": "T", "n": "t"}.get(ch, ch)
            else:
                return None
        if len(row) != 8:
            return None
        rows.append(row)
    return rows


def read_positions():
    positions = {}
    with open(POSITIONS_FILE, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or ":" not in line:
                continue
            name, fen = line.split(":", 1)
            rows = parse_fen(fen)
            if rows is None:
                print(f"positions.txt line {line_no}: bad FEN for {name.strip()}, ignored")
                continue
            positions[os.path.splitext(name.strip())[0]] = rows
    return positions


# ---------- geometry ----------

def order_around(points):
    """4 points -> clockwise order starting at the top-left one (image space)."""
    pts = np.float32(points)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def oriented(corners, turns):
    """Clockwise corners -> [a8, h8, h1, a1] for the given quarter turn."""
    return np.roll(np.float32(corners), -turns, axis=0)


def warp(image, corners_a8_h8_h1_a1, size=VIEW):
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    M = cv2.getPerspectiveTransform(np.float32(corners_a8_h8_h1_a1), dst)
    return cv2.warpPerspective(image, M, (size, size), flags=cv2.INTER_AREA)


def detect_corners(image):
    h, w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else image
    corners = locate_board(small)
    return None if corners is None else order_around(corners / scale)


# ---------- orientation from the FEN ----------

def occupancy_map(image, corners_a8_h8_h1_a1):
    """How 'not like an empty square' each cell looks (bigger = more likely a piece)."""
    s = VIEW // 8
    board = warp(image, corners_a8_h8_h1_a1)
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    even = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0
    cells = [[gray[r * s + 20:r * s + 60, c * s + 20:c * s + 60] for c in range(8)] for r in range(8)]
    med = np.array([[np.median(x) for x in row] for row in cells])
    ref = np.where(even, np.median(med[even]), np.median(med[~even]))
    dev = np.array([[np.mean(np.abs(cells[r][c] - ref[r, c])) for c in range(8)] for r in range(8)])
    colour = np.array([[sat[r * s + 20:r * s + 60, c * s + 20:c * s + 60].mean()
                        for c in range(8)] for r in range(8)])
    return dev + 0.5 * colour


def best_turn(image, corners, rows):
    """Returns (turn, margin): the turn whose occupied squares best match the FEN."""
    occupied = np.array([[ch != "." for ch in row] for row in rows], dtype=np.float32)
    occupied -= occupied.mean()
    scores = []
    for t in range(4):
        occ = occupancy_map(image, oriented(corners, t))
        occ = (occ - occ.mean()) / (occ.std() + 1e-6)
        scores.append(float((occ * occupied).sum()))
    order = np.argsort(scores)[::-1]
    return int(order[0]), scores[order[0]] - scores[order[1]]


# ---------- drawing / window ----------

def draw_labels(image, corners_a8_h8_h1_a1, rows):
    board = warp(image, corners_a8_h8_h1_a1)
    s = VIEW // 8
    for k in range(9):
        cv2.line(board, (k * s, 0), (k * s, VIEW), (0, 255, 0), 1)
        cv2.line(board, (0, k * s), (VIEW, k * s), (0, 255, 0), 1)
    for r in range(8):
        for c in range(8):
            if c == 0 or r == 7:
                tag = ("abcdefgh"[c] if r == 7 else "") + (str(8 - r) if c == 0 else "")
                cv2.putText(board, tag, (c * s + 3, r * s + s - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (255, 0, 255), 1)
            ch = rows[r][c]
            if ch != ".":
                org = (c * s + 6, r * s + 28)
                cv2.putText(board, ch, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
                cv2.putText(board, ch, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return board


def click_corners(image):
    h, w = image.shape[:2]
    scale = min(1.0, 1000 / max(h, w))
    shown = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x / scale, y / scale))

    title = "click the 4 corners of the 8x8 squares (U undo, Q cancel)"
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while len(clicks) < 4:
        canvas = shown.copy()
        for x, y in clicks:
            cv2.circle(canvas, (int(x * scale), int(y * scale)), 6, (0, 0, 255), -1)
        cv2.imshow(title, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("u"), ord("U")) and clicks:
            clicks.pop()
        if key in (ord("q"), ord("Q")):
            cv2.destroyWindow(title)
            return None
    cv2.destroyWindow(title)
    return order_around(clicks)


def ask(image, corners, turn, rows):
    """Window loop. Returns (corners, turn) or None if skipped."""
    while True:
        if corners is None:
            corners = click_corners(image)
            if corners is None:
                return None
            turn, _ = best_turn(image, corners, rows)
        cv2.imshow(WINDOW, draw_labels(image, oriented(corners, turn), rows))
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10):
            cv2.destroyWindow(WINDOW)
            return corners, turn
        if key in (ord("r"), ord("R")):
            turn = (turn + 1) % 4
        elif key in (ord("m"), ord("M")):
            corners = None
        elif key in (ord("s"), ord("S")):
            cv2.destroyWindow(WINDOW)
            return None


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", action="store_true", help="show every photo in the window")
    parser.add_argument("--redo", action="store_true", help="ignore existing labels.json")
    args = parser.parse_args()

    positions = read_positions()
    photos = {}
    for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
        for p in glob.glob(os.path.join(PHOTO_DIR, f"*.{ext}")):
            photos[os.path.splitext(os.path.basename(p))[0]] = p

    labels = {}
    if os.path.exists(LABEL_FILE) and not args.redo:
        with open(LABEL_FILE) as f:
            labels = json.load(f)

    missing_photo = sorted(set(positions) - set(photos))
    missing_fen = sorted(set(photos) - set(positions))
    if missing_photo:
        print(f"In positions.txt but no photo: {', '.join(missing_photo)}")
    if missing_fen:
        print(f"Photo but no line in positions.txt (skipped): {', '.join(missing_fen)}")

    used_window = False
    for key in sorted(set(photos) & set(positions)):
        name = os.path.basename(photos[key])
        if name in labels:
            continue
        rows = positions[key]
        image = cv2.imread(photos[key])
        if image is None:
            print(f"{name}: could not read, skipped")
            continue

        corners = detect_corners(image)
        if corners is None:
            print(f"{name}: grid not found automatically -> click the corners")
            turn, margin = 0, 0.0
        else:
            turn, margin = best_turn(image, corners, rows)

        if corners is None or margin < MIN_MARGIN or args.review:
            if corners is not None and margin < MIN_MARGIN:
                print(f"{name}: orientation unsure (margin {margin:.1f}) -> check the window")
            used_window = True
            result = ask(image, corners, turn, rows)
            if result is None:
                print(f"{name}: skipped")
                continue
            corners, turn = result
            how = "checked by you"
        else:
            how = f"automatic (orientation margin {margin:.1f})"

        labels[name] = {
            "corners_a8_h8_h1_a1": [[float(x), float(y)] for x, y in oriented(corners, turn)],
            "rows": rows,
        }
        with open(LABEL_FILE, "w") as f:
            json.dump(labels, f, indent=2)
        print(f"{name}: saved, {how}")

    if used_window:
        cv2.destroyAllWindows()

    # contact sheet of every labelled board, letters drawn on
    tiles = []
    for name in sorted(labels):
        image = cv2.imread(os.path.join(PHOTO_DIR, name))
        if image is None:
            continue
        tile = cv2.resize(draw_labels(image, labels[name]["corners_a8_h8_h1_a1"], labels[name]["rows"]),
                          (320, 320))
        cv2.putText(tile, os.path.splitext(name)[0], (5, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(tile)
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        os.makedirs("output", exist_ok=True)
        cv2.imwrite(CHECK_IMAGE, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
        print(f"Check image: {CHECK_IMAGE}")
    print(f"{len(labels)} photos labelled in {LABEL_FILE}")


if __name__ == "__main__":
    main()
