"""Render the before/after images in docs/images/ from synthetic test scenes (tests/scenes.py).

Run: .venv/bin/python tests/make_readme_images.py
Each row is one random scene with the hands up while vanished: the camera, the vanished output
without the hand features, and with them (raised-hand snapshot re-sync and hand-landmark cover).
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import simulate  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
SCENES = [   # seed, short description
    (15, "bright room, wrong snapshot, missed fingertips"),
    (12, "dark room, two hands, missed fingertips"),
    (6, "1080p, wrong snapshot behind the hand"),
]
COL_W = 420
HEADERS = ["Camera", "Vanished: without hand features", "Vanished: with hand features"]


def captioned(img, text):
    """The image with a dark caption bar under it."""
    bar = np.full((26, img.shape[1], 3), 40, np.uint8)
    cv2.putText(bar, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed, desc in SCENES:
        off, on = simulate(seed, False, keep=True), simulate(seed, True, keep=True)
        tiles = [off.frames["camera"], off.frames["output"], on.frames["output"]]
        h, w = tiles[0].shape[:2]
        size = (COL_W, round(h * COL_W / w))
        tiles = [cv2.resize(t, size, interpolation=cv2.INTER_AREA) for t in tiles]
        captions = [desc] + [f"error near hands {m['up_err']:.1f}, fingertips {m['tip']:.1f} (levels)"
                             for m in (off.metrics, on.metrics)]
        rows.append(np.hstack([captioned(t, c) for t, c in zip(tiles, captions)]))
        print(f"seed {seed}: up_err {off.metrics['up_err']:.1f} -> {on.metrics['up_err']:.1f}, "
              f"tip {off.metrics['tip']:.1f} -> {on.metrics['tip']:.1f}")
    header = np.full((34, COL_W * 3, 3), 40, np.uint8)
    for i, text in enumerate(HEADERS):
        cv2.putText(header, text, (i * COL_W + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    sep = np.full((4, COL_W * 3, 3), 40, np.uint8)
    grid = [header]
    for r in rows:
        grid += [r, sep]
    path = OUT / "raised-hands.jpg"
    cv2.imwrite(str(path), np.vstack(grid[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", path)


if __name__ == "__main__":
    main()
