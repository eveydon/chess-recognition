"""
test_square_extraction.py

Runs board_locator.py on a range of dataset images and saves:
  output/previews/<id>.png        warped board with the 8x8 grid drawn on it
  output/squares/<id>/r<row>_c<col>.png   the 64 square crops (80x80)
  output/contact_sheet.png        all previews side by side for a quick check

Usage (from D:\\ChessRecognition):
  python test_square_extraction.py --start 0 --count 24
"""

import argparse
import os
import sqlite3
import time

import cv2
import numpy as np

from board_locator import locate_board, warp_board, cut_squares, SQUARE_SIZE, WARP_SIZE

DB_PATH = os.path.join("dataset", "dataset.db")
IMAGE_DIR = os.path.join("dataset", "data")
OUT_DIR = "output"


def rough_points(connection, img_id, width, height):
    rows = connection.execute(
        "SELECT x, y FROM board WHERE img_id = ?", (img_id,)
    ).fetchall()
    if len(rows) != 4:
        return None
    return [(x * width, y * height) for x, y in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "previews"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "squares"), exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    tiles = []
    found = 0
    failed_ids = []

    for img_id in range(args.start, args.start + args.count):
        path = os.path.join(IMAGE_DIR, f"{img_id}.png")
        image = cv2.imread(path)
        if image is None:
            print(f"{img_id}: image not found ({path})")
            continue

        h, w = image.shape[:2]
        t0 = time.time()
        corners = locate_board(image, rough_points(connection, img_id, w, h))
        seconds = time.time() - t0

        if corners is None:
            print(f"{img_id}: NOT FOUND ({seconds:.1f}s), skipped")
            failed_ids.append(img_id)
            preview = np.zeros((WARP_SIZE, WARP_SIZE, 3), np.uint8)
        else:
            found += 1
            warped, _ = warp_board(image, corners)

            square_dir = os.path.join(OUT_DIR, "squares", str(img_id))
            os.makedirs(square_dir, exist_ok=True)
            for row, col, crop in cut_squares(warped):
                cv2.imwrite(os.path.join(square_dir, f"r{row}_c{col}.png"), crop)

            preview = warped.copy()
            for k in range(9):
                p = k * SQUARE_SIZE
                cv2.line(preview, (p, 0), (p, WARP_SIZE), (0, 255, 0), 1)
                cv2.line(preview, (0, p), (WARP_SIZE, p), (0, 255, 0), 1)
            cv2.imwrite(os.path.join(OUT_DIR, "previews", f"{img_id}.png"), preview)
            print(f"{img_id}: found ({seconds:.1f}s), 64 squares saved")

        cv2.putText(preview, str(img_id), (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        tiles.append(cv2.resize(preview, (240, 240)))

    connection.close()

    if tiles:
        per_row = 6
        while len(tiles) % per_row:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])
        cv2.imwrite(os.path.join(OUT_DIR, "contact_sheet.png"), sheet)

    total = found + len(failed_ids)
    print()
    print(f"Boards found: {found} / {total}")
    print(f"Not found (skipped): {failed_ids}")
    print(f"Contact sheet: {os.path.join(OUT_DIR, 'contact_sheet.png')}")


if __name__ == "__main__":
    main()
