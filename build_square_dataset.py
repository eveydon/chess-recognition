"""
build_square_dataset.py

Turns dataset images into labelled 80x80 square crops for ResNet-18 training.

For every image:
  1. board_locator finds the 8x8 playing grid (boards it can't find are skipped).
  2. Each piece box from dataset.db is turned into one point: the middle of the
     piece's base (bottom-centre of the box, moved up by 0.4 x box width).
     That point is projected through the homography onto the board, which
     tells us which of the 64 squares the piece stands on.
  3. Squares without a piece are "empty".
  4. The 64 crops are saved into
       squares_dataset/<split>/<class>/<img_id>_r<row>_c<col>.png
     split is by IMAGE (never the same board in train and test):
       img_id % 10 in 0..7 -> train, 8 -> val, 9 -> test
  5. Images where a piece lands off the board, or two pieces land on the same
     square, are skipped (that means the grid or the annotation is wrong).

Usage (from D:\\ChessRecognition):
  python build_square_dataset.py --start 0 --count 24 --previews 24
  python build_square_dataset.py --start 0 --count 10000 --workers 8
"""

import argparse
import csv
import os
import random
import sqlite3
import time
from multiprocessing import Pool

import cv2
import numpy as np

from board_locator import locate_board, warp_board, cut_squares, SQUARE_SIZE

DB_PATH = os.path.join("dataset", "dataset.db")
IMAGE_DIR = os.path.join("dataset", "data")
OUT_DIR = "squares_dataset"
PREVIEW_DIR = os.path.join("output", "label_previews")

CLASSES = [
    "empty",
    "white_pawn", "white_rook", "white_knight", "white_bishop", "white_queen", "white_king",
    "black_pawn", "black_rook", "black_knight", "black_bishop", "black_queen", "black_king",
]
SHORT = {
    "empty": "",
    "white_pawn": "P", "white_rook": "R", "white_knight": "N",
    "white_bishop": "B", "white_queen": "Q", "white_king": "K",
    "black_pawn": "p", "black_rook": "r", "black_knight": "n",
    "black_bishop": "b", "black_queen": "q", "black_king": "k",
}

BASE_LIFT = 0.4   # how far up from the box bottom the base centre is, in box widths


def normalize_piece_name(name):
    """'white_Bishop.001' -> 'white_bishop'"""
    return name.split(".")[0].lower()


def split_for(img_id):
    r = img_id % 10
    if r <= 7:
        return "train"
    return "val" if r == 8 else "test"


def process_image(job):
    img_id, empty_keep, make_preview = job
    cv2.setNumThreads(1)

    image = cv2.imread(os.path.join(IMAGE_DIR, f"{img_id}.png"))
    if image is None:
        return img_id, "missing", []
    h, w = image.shape[:2]

    connection = sqlite3.connect(DB_PATH)
    rough = connection.execute("SELECT x, y FROM board WHERE img_id = ?", (img_id,)).fetchall()
    pieces = connection.execute(
        "SELECT piece_name, xmin, ymin, xmax, ymax FROM piece WHERE img_id = ?", (img_id,)
    ).fetchall()
    connection.close()

    rough_px = [(x * w, y * h) for x, y in rough] if len(rough) == 4 else None
    corners = locate_board(image, rough_px)
    if corners is None:
        return img_id, "board_not_found", []

    # image pixels -> board units (0..8 across, 0..8 down)
    M = cv2.getPerspectiveTransform(
        np.float32(corners), np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]))

    labels = [["empty"] * 8 for _ in range(8)]
    for name, xmin, ymin, xmax, ymax in pieces:
        cls = normalize_piece_name(name)
        if cls not in CLASSES:
            return img_id, f"unknown_piece:{name}", []
        x0, y0, x1, y1 = xmin * w, ymin * h, xmax * w, ymax * h
        base = np.float32([[[(x0 + x1) / 2, y1 - BASE_LIFT * (x1 - x0)]]])
        u, v = cv2.perspectiveTransform(base, M)[0, 0]
        col, row = int(np.floor(u)), int(np.floor(v))
        if not (0 <= row < 8 and 0 <= col < 8):
            return img_id, "piece_off_board", []
        if labels[row][col] != "empty":
            return img_id, "two_pieces_one_square", []
        labels[row][col] = cls

    warped, _ = warp_board(image, corners)
    split = split_for(img_id)
    rng = random.Random(img_id)
    rows_out = []
    for row, col, crop in cut_squares(warped):
        cls = labels[row][col]
        if cls == "empty" and rng.random() > empty_keep:
            continue
        folder = os.path.join(OUT_DIR, split, cls)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{img_id}_r{row}_c{col}.png")
        cv2.imwrite(path, crop)
        rows_out.append((path, cls, split, img_id, row, col))

    if make_preview:
        preview = warped.copy()
        for k in range(9):
            p = k * SQUARE_SIZE
            cv2.line(preview, (p, 0), (p, 640), (0, 255, 0), 1)
            cv2.line(preview, (0, p), (640, p), (0, 255, 0), 1)
        for row in range(8):
            for col in range(8):
                text = SHORT[labels[row][col]]
                if text:
                    org = (col * SQUARE_SIZE + 6, row * SQUARE_SIZE + 30)
                    cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
                    cv2.putText(preview, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        os.makedirs(PREVIEW_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(PREVIEW_DIR, f"{img_id}.png"), preview)

    return img_id, "ok", rows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--empty-keep", type=float, default=0.3,
                        help="fraction of empty squares to save (they are ~70%% of all squares)")
    parser.add_argument("--previews", type=int, default=0,
                        help="save labelled previews for the first N images")
    args = parser.parse_args()

    ids = list(range(args.start, args.start + args.count))
    jobs = [(i, args.empty_keep, n < args.previews) for n, i in enumerate(ids)]

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, f"labels_{args.start}_{args.start + args.count - 1}.csv")
    status_counts = {}
    class_counts = {c: 0 for c in CLASSES}
    t0 = time.time()

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split", "img_id", "row", "col"])

        if args.workers > 1:
            pool = Pool(args.workers)
            results = pool.imap_unordered(process_image, jobs, chunksize=4)
        else:
            pool = None
            results = map(process_image, jobs)

        for done, (img_id, status, rows_out) in enumerate(results, 1):
            status_counts[status] = status_counts.get(status, 0) + 1
            for r in rows_out:
                writer.writerow(r)
                class_counts[r[1]] += 1
            if args.count <= 50:
                print(f"{img_id}: {status}")
            elif done % 100 == 0:
                rate = done / (time.time() - t0)
                left = (len(jobs) - done) / rate / 60
                print(f"{done}/{len(jobs)} images, about {left:.0f} min left")

        if pool is not None:
            pool.close()
            pool.join()

    print()
    print("Image results:")
    for status, n in sorted(status_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {status}: {n}")
    print("Saved squares per class:")
    for c in CLASSES:
        print(f"  {c}: {class_counts[c]}")
    print(f"Label file: {csv_path}")
    if args.previews:
        print(f"Previews: {PREVIEW_DIR}")
    print(f"Time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
