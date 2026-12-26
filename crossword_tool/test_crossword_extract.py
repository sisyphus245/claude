#!/usr/bin/env python3
"""Tests for crossword_extract.py.

Builds a synthetic photo of a 13x13 crossword (the pattern from the app
screenshot this tool was made for) on a dark background with extra UI around
it, skews and blurs it like a phone photo, then checks the tool recovers the
exact black squares and numbering.

Run:  python3 test_crossword_extract.py
"""

import json
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossword_extract as ce  # noqa: E402

PATTERN = [
    ".......#.....",
    "#.#.#.#.#.#.#",
    "......#......",
    "#.#.#.#.#.#.#",
    ".....#.......",
    "#.#.#.#.###.#",
    "##.........##",
    "#.###.#.#.#.#",
    ".......#.....",
    "#.#.#.#.#.#.#",
    "......#......",
    "#.#.#.#.#.#.#",
    ".....#.......",
]

# (number, row, col) of every numbered square, in reading order.
EXPECTED_NUMBERS = [
    (1, 0, 0), (2, 0, 1), (3, 0, 3), (4, 0, 5), (5, 0, 8), (6, 0, 9), (7, 0, 11),
    (8, 1, 7), (9, 2, 0), (10, 2, 7), (11, 4, 0), (12, 4, 6), (13, 5, 5),
    (14, 6, 2), (15, 6, 9), (16, 7, 1), (17, 7, 11), (18, 8, 0), (19, 8, 3),
    (20, 8, 8), (21, 9, 7), (22, 10, 0), (23, 10, 7), (24, 12, 0), (25, 12, 6),
]


def synthetic_photo(pattern, cell=50, seed=0):
    """Return a BGR 'photo' of the grid with distractions and perspective skew."""
    rng = np.random.default_rng(seed)
    rows, cols = len(pattern), len(pattern[0])
    m = 20  # margin inside the grid image
    gw, gh = cols * cell, rows * cell

    # The grid, drawn flat: white squares, black squares, thin grey lines, outer outline.
    grid = np.full((gh + 2 * m, gw + 2 * m), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if pattern[r][c] == "#":
                grid[m + r * cell:m + (r + 1) * cell, m + c * cell:m + (c + 1) * cell] = 0
    for i in range(rows + 1):
        y = m + i * cell
        grid[y - 1:y + 1, m:m + gw] = 90
    for j in range(cols + 1):
        x = m + j * cell
        grid[m:m + gh, x - 1:x + 1] = 90
    cv2.rectangle(grid, (m - 1, m - 1), (m + gw, m + gh), 0, 3)

    # Scene: dark screen with the grid, a clue bar and a keyboard-like block.
    canvas = np.full((1000, 1000), 60, np.uint8)
    ox, oy = 150, 40
    canvas[oy:oy + grid.shape[0], ox:ox + grid.shape[1]] = grid
    canvas[790:880, 150:850] = 255                      # clue bar (wide, not square)
    for k in range(3):                                  # keyboard rows
        for j in range(10):
            x = 160 + j * 68
            canvas[900 + k * 30:920 + k * 30, x:x + 60] = 230

    # Outline corners of the grid in canvas coordinates, then a skewed "camera" view.
    src = np.float32([
        [ox + m - 1, oy + m - 1], [ox + m + gw, oy + m - 1],
        [ox + m + gw, oy + m + gh], [ox + m - 1, oy + m + gh],
    ])
    dst = src + np.float32([[12, -8], [-10, 5], [-6, 14], [9, -6]])
    warp = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(canvas, warp, (1000, 1000), borderValue=60)

    photo = cv2.GaussianBlur(photo, (3, 3), 0).astype(np.float32)
    photo += rng.normal(0, 6, photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)


def test_recovers_grid_and_numbers():
    img = synthetic_photo(PATTERN)
    res = ce.analyse(img)
    puzzle = res["puzzle"]

    assert (puzzle["rows"], puzzle["cols"]) == (13, 13), (puzzle["rows"], puzzle["cols"])
    assert puzzle["grid"] == PATTERN, "\n".join(puzzle["grid"])
    numbers = sorted({(w["number"], w["row"], w["col"]) for w in puzzle["words"]})
    assert numbers == EXPECTED_NUMBERS, numbers
    print(f"ok: 13x13 grid, {len(EXPECTED_NUMBERS)} numbers, {len(puzzle['words'])} words")


def test_cli_writes_editable_outputs():
    img = synthetic_photo(PATTERN, seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        photo_path = os.path.join(tmp, "photo.png")
        cv2.imwrite(photo_path, img)
        out_dir = os.path.join(tmp, "out")
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crossword_extract.py")
        rc = os.system(f'"{sys.executable}" "{script}" "{photo_path}" -o "{out_dir}" > /dev/null')
        assert rc == 0, "CLI failed"

        for name in ["grid_cropped.png", "grid.json", "crossword.html", "debug_outline.jpg", "debug_cells.png"]:
            assert os.path.exists(os.path.join(out_dir, name)), name
        with open(os.path.join(out_dir, "grid.json")) as f:
            assert json.load(f)["grid"] == PATTERN
        with open(os.path.join(out_dir, "crossword.html"), encoding="utf-8") as f:
            html = f.read()
        assert "/*PUZZLE_JSON*/null" not in html, "placeholder was not replaced"
        cropped = cv2.imread(os.path.join(out_dir, "grid_cropped.png"))
        assert cropped.shape[0] > 0 and cropped.shape[1] > 0
        assert abs(cropped.shape[0] - cropped.shape[1]) < 0.05 * cropped.shape[0], "crop is not square"
    print("ok: CLI writes grid_cropped.png, grid.json, crossword.html and debug images")


def test_manual_corners_override():
    img = synthetic_photo(PATTERN, seed=2)
    quad = ce.analyse(img)["quad"]
    res = ce.analyse(img, corners=quad)
    assert res["puzzle"]["grid"] == PATTERN
    print("ok: --corners path gives the same grid")


if __name__ == "__main__":
    test_recovers_grid_and_numbers()
    test_cli_writes_editable_outputs()
    test_manual_corners_override()
    print("all tests passed")
