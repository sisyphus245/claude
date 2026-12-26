#!/usr/bin/env python3
"""Turn a photo of an empty crossword into an editable one.

The script finds the grid in the photo, straightens it, crops away everything
else (clues, phone UI, keyboard, background), detects the black squares and the
numbering, and writes an editable crossword you can open in any browser.

Usage:
    python crossword_extract.py photo.jpg -o out_folder

Files written to the output folder:
    grid_cropped.png   the straightened grid only
    grid.json          the puzzle: size, black squares, numbered words
    crossword.html     editable crossword (letters, black squares, clues)
    debug_outline.jpg  the photo with the detected outline drawn on it
    debug_cells.png    the cropped grid with the detected black squares tinted

If the outline is found wrongly, give the four grid corners by hand, in photo
pixels, clockwise from top-left:
    --corners "x1,y1,x2,y2,x3,y3,x4,y4"
If the grid size is detected wrongly, pass --rows and --cols.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "crossword_template.html")
PLACEHOLDER = "/*PUZZLE_JSON*/null"
MAX_CANDIDATES = 8


def order_corners(pts):
    """Return the four corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([
        pts[np.argmin(s)],  # top-left: smallest x + y
        pts[np.argmin(d)],  # top-right: smallest y - x
        pts[np.argmax(s)],  # bottom-right: largest x + y
        pts[np.argmax(d)],  # bottom-left: largest y - x
    ], dtype=np.float32)


def quad_size(quad):
    """Average width and height of a quad (top-left, top-right, bottom-right, bottom-left)."""
    tl, tr, br, bl = quad
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return width, height


def find_grid_quads(gray):
    """Return square-ish outlines in the photo, largest first (original photo pixels)."""
    h, w = gray.shape
    scale = min(1.0, 1200 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    # Dark strokes (outline, grid lines, black squares) become foreground.
    dark = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 51, 10)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # RETR_LIST, not RETR_EXTERNAL: the grid can sit inside the phone's card outline,
    # in which case it is a hole in that outline and only shows up as an inner contour.
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.02 * small.shape[0] * small.shape[1]
    found = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
        else:
            quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
        quad = order_corners(quad)
        qw, qh = quad_size(quad)
        if qw > 0 and qh > 0 and 0.7 <= qw / qh <= 1.4:
            found.append((area, quad))

    found.sort(key=lambda item: item[0], reverse=True)
    return [quad / scale for _, quad in found[:MAX_CANDIDATES]]  # back to photo pixels


def flatten(img, quad, min_side=800):
    """Warp the quad to a flat, upright rectangle (at least min_side px on its short side)."""
    qw, qh = quad_size(quad)
    scale = max(1.0, min_side / min(qw, qh))
    w, h = int(round(qw * scale)), int(round(qh * scale))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(quad, dst)
    color = cv2.warpPerspective(img, matrix, (w, h), flags=cv2.INTER_CUBIC)
    return color, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)


def line_map(flat_gray):
    """Float image where thin dark lines are bright. Filled black squares and blank paper are not."""
    hat = cv2.morphologyEx(flat_gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    return hat.astype(np.float32)


def trim_ends(profile, frac=0.025):
    """Zero the first and last few percent, where the outer outline sits."""
    p = profile.copy()
    k = int(len(p) * frac)
    p[:k] = 0
    p[len(p) - k:] = 0
    return p


def best_line_count(profile, lo=3, hi=30):
    """Work out how many cells fit along one axis.

    Grid lines are the only thin dark structure, so their profile peaks at evenly
    spaced positions. The count whose evenly spaced positions catch the most of that
    structure wins. Returns (count, score); score is how strongly the lines line up
    (about 1 means no pattern, several means a clear grid).
    """
    n_px = len(profile)
    total = profile.sum()
    if total <= 0:
        return None, 0.0
    best_n, best_score = None, -1.0
    for n in range(lo, hi + 1):
        band = max(1.5, 0.1 * n_px / n)
        mask = np.zeros(n_px, dtype=bool)
        for k in range(1, n):
            centre = k * n_px / n
            mask[max(0, int(centre - band)):min(n_px, int(centre + band) + 1)] = True
        score = (profile[mask].sum() / total) / mask.mean()
        if score > best_score:
            best_n, best_score = n, score
    return best_n, best_score


def evaluate_quad(img, quad):
    """Flatten one candidate outline and measure how grid-like it is."""
    color, flat_gray = flatten(img, quad)
    lines = line_map(flat_gray)
    n_cols, s_cols = best_line_count(trim_ends(lines.mean(axis=0)))
    n_rows, s_rows = best_line_count(trim_ends(lines.mean(axis=1)))
    return {"quad": quad, "color": color, "flat_gray": flat_gray, "lines": lines,
            "cols": n_cols, "rows": n_rows, "score": s_cols * s_rows}


def classify_cells(gray, rows, cols):
    """Return a rows x cols boolean array: True where the cell is a black square."""
    paper = np.percentile(gray, 90)
    ink = np.percentile(gray, 5)
    threshold = (paper + ink) / 2
    h, w = gray.shape
    black = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
            x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
            # Look only at the middle of the cell, away from grid lines and the clue number.
            my, mx = int(0.25 * (y1 - y0)), int(0.25 * (x1 - x0))
            patch = gray[y0 + my:y1 - my, x0 + mx:x1 - mx]
            black[r, c] = np.median(patch) < threshold
    return black


def build_puzzle(black):
    """Number the grid the way crosswords do and list the words."""
    rows, cols = black.shape

    def is_black(r, c):
        return not (0 <= r < rows and 0 <= c < cols) or bool(black[r, c])

    def run_length(r, c, dr, dc):
        k = 0
        while not is_black(r + k * dr, c + k * dc):
            k += 1
        return k

    words = []
    number = 0
    for r in range(rows):
        for c in range(cols):
            if is_black(r, c):
                continue
            starts_across = is_black(r, c - 1) and not is_black(r, c + 1)
            starts_down = is_black(r - 1, c) and not is_black(r + 1, c)
            if not (starts_across or starts_down):
                continue
            number += 1
            if starts_across:
                words.append({"number": number, "direction": "across", "row": r, "col": c,
                              "length": run_length(r, c, 0, 1), "clue": ""})
            if starts_down:
                words.append({"number": number, "direction": "down", "row": r, "col": c,
                              "length": run_length(r, c, 1, 0), "clue": ""})

    grid = ["".join("#" if black[r, c] else "." for c in range(cols)) for r in range(rows)]
    return {"rows": rows, "cols": cols, "grid": grid, "words": words}


def analyse(img, rows=None, cols=None, corners=None):
    """Run the whole pipeline on a BGR image. Raises ValueError if it cannot find the grid."""
    if corners is not None:
        candidates = [order_corners(corners)]
    else:
        candidates = find_grid_quads(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if not candidates:
        raise ValueError("Could not find a square grid in the photo. "
                         "Retake it with the whole grid visible, or pass --corners.")

    # Several outlines can look square, e.g. the grid with a margin of paper around it.
    # The true grid is the one whose grid lines line up best with an even cell lattice.
    evaluated = [evaluate_quad(img, q) for q in candidates]
    evaluated = [e for e in evaluated if e["cols"] and e["rows"]]
    if not evaluated:
        raise ValueError("Could not work out the grid size. Pass --rows and --cols.")
    best = max(evaluated, key=lambda e: e["score"])

    rows = rows or best["rows"]
    cols = cols or best["cols"]
    black = classify_cells(best["flat_gray"], rows, cols)
    return {"quad": best["quad"], "color": best["color"], "black": black,
            "puzzle": build_puzzle(black)}


def draw_outline(img, quad, path):
    vis = img.copy()
    thickness = max(2, img.shape[1] // 300)
    cv2.polylines(vis, [quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), thickness)
    cv2.imwrite(path, vis)


def draw_cells(color, black, path):
    h, w = color.shape[:2]
    rows, cols = black.shape
    overlay = color.copy()
    for r in range(rows):
        for c in range(cols):
            if black[r, c]:
                x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
                y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 255), -1)
    vis = cv2.addWeighted(overlay, 0.35, color, 0.65, 0)
    cv2.imwrite(path, vis)


def main():
    ap = argparse.ArgumentParser(description="Turn a photo of an empty crossword into an editable one.")
    ap.add_argument("image", help="photo or screenshot of the empty grid")
    ap.add_argument("-o", "--out", default="crossword_out", help="output folder (default: crossword_out)")
    ap.add_argument("--rows", type=int, help="number of rows, if detection gets it wrong")
    ap.add_argument("--cols", type=int, help="number of columns, if detection gets it wrong")
    ap.add_argument("--corners", help="grid corners in photo pixels, clockwise from top-left: "
                                      "x1,y1,x2,y2,x3,y3,x4,y4")
    args = ap.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Could not read image: {args.image}")

    corners = None
    if args.corners:
        vals = [float(v) for v in args.corners.split(",")]
        if len(vals) != 8:
            sys.exit("--corners needs exactly 8 numbers: x1,y1,x2,y2,x3,y3,x4,y4")
        corners = np.array(vals, dtype=np.float32).reshape(4, 2)

    try:
        res = analyse(img, args.rows, args.cols, corners)
    except ValueError as e:
        sys.exit(str(e))

    puzzle = res["puzzle"]
    os.makedirs(args.out, exist_ok=True)

    def out(name):
        return os.path.join(args.out, name)

    cv2.imwrite(out("grid_cropped.png"), res["color"])
    draw_outline(img, res["quad"], out("debug_outline.jpg"))
    draw_cells(res["color"], res["black"], out("debug_cells.png"))
    with open(out("grid.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f, indent=2)
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace(PLACEHOLDER, json.dumps(puzzle))
    with open(out("crossword.html"), "w", encoding="utf-8") as f:
        f.write(html)

    n_black = int(res["black"].sum())
    print(f"Grid: {puzzle['rows']} rows x {puzzle['cols']} columns, "
          f"{n_black} black squares, {len(puzzle['words'])} words")
    print(f"Wrote {args.out}/grid_cropped.png, grid.json, crossword.html "
          f"(open crossword.html in a browser)")


if __name__ == "__main__":
    main()
