"""
board_locator.py

Finds the 8x8 playing grid of a chessboard in an image and cuts it into 64 squares.

How it works:
1. The dataset's a1/a8/h8/h1 annotations are only ROUGH (they are often in the
   border, sometimes off the board, and sometimes rotated). We only use them to
   crop a region around the board.
2. OpenCV's findChessboardCornersSB finds the inner corners of the checker
   pattern (as many as it can see between the pieces).
3. Those corners give a homography (perspective map) of the board plane, but we
   don't yet know WHERE in the 8x8 board the found corners are. So we test every
   possible 8x8 placement and keep the one with the strongest light/dark
   alternation. The plain border and the table do not alternate, so the true
   playing area wins.
"""

import cv2
import numpy as np

WARP_SIZE = 640                 # warped board is 640 x 640
SQUARE_SIZE = WARP_SIZE // 8    # each square is 80 x 80

_FLAGS = (cv2.CALIB_CB_EXHAUSTIVE
          | cv2.CALIB_CB_ACCURACY
          | cv2.CALIB_CB_LARGER)


def _roi_from_annotations(points, width, height, scale=0.8):
    """Square region around the rough annotation points."""
    cx, cy = points.mean(axis=0)
    half = max(np.ptp(points[:, 0]), np.ptp(points[:, 1])) * scale
    x0 = int(max(0, cx - half))
    y0 = int(max(0, cy - half))
    x1 = int(min(width, cx + half))
    y1 = int(min(height, cy + half))
    return x0, y0, x1, y1


def _detect_grids(gray):
    """
    Yields (corners Nx2, rows, cols) for every checker grid OpenCV finds,
    trying several pattern sizes. Corners are in row-major order.
    """
    seen = set()
    for pattern in [(7, 7), (5, 5), (4, 4), (3, 3)]:
        ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, pattern, _FLAGS)
        if not ok:
            continue
        rows, cols = meta.shape
        corners = corners.reshape(-1, 2)
        if corners.shape[0] != rows * cols or rows > 7 or cols > 7:
            continue
        key = (rows, cols, int(corners[0, 0]), int(corners[0, 1]))
        if key in seen:
            continue
        seen.add(key)
        yield corners, rows, cols


def _cell_means(gray, H_unit_to_img, u_range, v_range):
    """Mean brightness of the middle of every unit cell (u, v)."""
    samples = np.linspace(0.25, 0.75, 5)
    su, sv = np.meshgrid(samples, samples)
    su, sv = su.ravel(), sv.ravel()

    us = np.arange(*u_range)
    vs = np.arange(*v_range)
    means = np.full((len(vs), len(us)), np.nan, dtype=np.float32)

    for yi, v in enumerate(vs):
        for xi, u in enumerate(us):
            pts = np.stack([u + su, v + sv], axis=1).astype(np.float32)
            img_pts = cv2.perspectiveTransform(pts[None], H_unit_to_img)[0]
            x, y = img_pts[:, 0], img_pts[:, 1]
            inside = (x >= 0) & (y >= 0) & (x < gray.shape[1] - 1) & (y < gray.shape[0] - 1)
            if inside.sum() < len(x) * 0.8:
                continue
            vals = cv2.remap(gray, x[inside].reshape(1, -1), y[inside].reshape(1, -1),
                             cv2.INTER_LINEAR)
            means[yi, xi] = np.median(vals)
    return means


def _place_8x8(gray, corners, rows, cols):
    """
    corners: row-major grid of detected inner corners (rows x cols).
    Returns the homography that maps board coordinates (0..8, 0..8) to the image.
    """
    # Unit coordinates of the detected corners: corner (r, c) -> (c, r)
    grid_u, grid_v = np.meshgrid(np.arange(cols), np.arange(rows))
    unit_pts = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1).astype(np.float32)

    H_unit_to_img, _ = cv2.findHomography(unit_pts, corners.astype(np.float32), 0)
    if H_unit_to_img is None:
        return None

    # Every detected corner must be an INNER corner of the 8x8 board,
    # so the board's top-left (u0, v0) lies in [cols-8, -1] x [rows-8, -1].
    u_range = (cols - 8, 8)   # covers every candidate window
    v_range = (rows - 8, 8)
    means = _cell_means(gray, H_unit_to_img, u_range, v_range)

    best_score, best_uv = -1.0, None
    for u0 in range(cols - 8, 0):
        for v0 in range(rows - 8, 0):
            xi, yi = u0 - u_range[0], v0 - v_range[0]
            window = means[yi:yi + 8, xi:xi + 8]
            if window.shape != (8, 8):
                continue
            checker = np.where((np.add.outer(np.arange(8), np.arange(8)) % 2) == 0, 1.0, -1.0)
            valid = ~np.isnan(window)
            if valid.sum() < 48:
                continue
            score = abs(np.sum(np.where(valid, window, 0) * checker)) / valid.sum()
            if score > best_score:
                best_score, best_uv = score, (u0, v0)

    if best_uv is None:
        return None

    u0, v0 = best_uv
    shift = np.array([[1, 0, u0], [0, 1, v0], [0, 0, 1]], dtype=np.float64)
    return H_unit_to_img @ shift   # board coords (0..8) -> image


def _grid_line_score(image_bgr, corners):
    """
    Edge test: in a correct top-down warp, the 7 inner grid lines sit exactly at
    x = 80, 160, ... 560 (and the same for y), so the brightness gradient peaks
    there. A shifted, scaled or rotated grid loses those peaks.
    Returns the weaker of the column and row scores (about 8-50 when correct,
    under 4 when misaligned).
    """
    N, S = WARP_SIZE, SQUARE_SIZE
    dst = np.float32([[0, 0], [N, 0], [N, N], [0, N]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    g = cv2.cvtColor(cv2.warpPerspective(image_bgr, M, (N, N)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    scores = []
    for profile in (gx.mean(axis=0), gy.mean(axis=1)):
        on_line = np.array([profile[k * S - 2:k * S + 3].max() for k in range(1, 8)])
        off_line = np.array([np.median(profile[k * S + 15:k * S + 65]) for k in range(8)])
        # second-weakest line, so one line hidden by pieces does not fail the board
        scores.append(np.sort(on_line)[1] / (np.median(off_line) + 1e-6))
    return float(min(scores))


def check_board(image_bgr, corners):
    """
    Checks that `corners` really outline the 8x8 playing grid.
    Returns (passed, consistency, contrast, line_score).
      consistency: fraction of cells with the expected light/dark colour
      contrast:    brightness gap between the two square colours
      line_score:  how sharply the grid lines line up (see _grid_line_score)
    """
    S = 40
    dst = np.float32([[0, 0], [8 * S, 0], [8 * S, 8 * S], [0, 8 * S]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    g = cv2.cvtColor(cv2.warpPerspective(image_bgr, M, (8 * S, 8 * S)), cv2.COLOR_BGR2GRAY)
    m = np.array([[np.median(g[r * S + 10:r * S + 30, c * S + 10:c * S + 30])
                   for c in range(8)] for r in range(8)], dtype=np.float32)
    chk = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0
    a, b = m[chk], m[~chk]
    ma, mb = np.median(a), np.median(b)
    thr = (ma + mb) / 2
    sign = 1.0 if ma > mb else -1.0
    consistency = float((np.mean(sign * (a - thr) > 0) + np.mean(sign * (b - thr) < 0)) / 2)
    contrast = float(abs(ma - mb))
    line_score = _grid_line_score(image_bgr, corners)
    passed = consistency >= 0.70 and contrast >= 40 and line_score >= 5.0
    return passed, consistency, contrast, line_score


def locate_board(image_bgr, rough_points=None):
    """
    Finds the playing grid.

    image_bgr:    image from cv2.imread
    rough_points: optional Nx2 array of pixel points near the board
                  (the dataset annotations). Used only to crop.

    Returns the 4 playing-area corners in image pixels (4x2 float32,
    in the order board-corner (0,0), (8,0), (8,8), (0,8)), or None
    if no candidate passes check_board.
    """
    gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray_full.shape

    rois = []
    if rough_points is not None:
        rois.append(_roi_from_annotations(np.asarray(rough_points, np.float32), w, h))
    rois.append((0, 0, w, h))

    best, best_key = None, None
    for x0, y0, x1, y1 in rois:
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        for target_width in (700, 1100):
            scale = target_width / float(x1 - x0)
            crop = cv2.resize(gray_full[y0:y1, x0:x1],
                              (target_width, max(1, int(round((y1 - y0) * scale)))),
                              interpolation=cv2.INTER_CUBIC)

            for corners, rows, cols in _detect_grids(crop):
                H_board_to_crop = _place_8x8(crop, corners, rows, cols)
                if H_board_to_crop is None:
                    continue
                board = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
                crop_pts = cv2.perspectiveTransform(board[None], H_board_to_crop)[0]
                img_pts = (crop_pts / scale + np.float32([x0, y0])).astype(np.float32)

                passed, consistency, _, _ = check_board(image_bgr, img_pts)
                if not passed:
                    continue
                key = (rows * cols, consistency)
                if best_key is None or key > best_key:
                    best, best_key = img_pts, key
                if rows * cols == 49 and consistency >= 0.85:
                    return best
        if best is not None:
            return best
    return best


def warp_board(image_bgr, corners):
    """Top-down 640x640 view of the playing area only."""
    dst = np.float32([[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    warped = cv2.warpPerspective(image_bgr, M, (WARP_SIZE, WARP_SIZE))
    return warped, M


def cut_squares(warped):
    """Returns a list of 64 (row, col, crop) tuples, 80x80 each."""
    squares = []
    for row in range(8):
        for col in range(8):
            y1, x1 = row * SQUARE_SIZE, col * SQUARE_SIZE
            squares.append((row, col, warped[y1:y1 + SQUARE_SIZE, x1:x1 + SQUARE_SIZE].copy()))
    return squares
