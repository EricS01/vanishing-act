"""End-to-end smoke test of the app on a short synthetic video: models load, frames flow through
detection, a vanish and a return happen, and the recorded output has every frame. No camera,
window or virtual camera needed, so it runs the same on macOS, Windows and CI (~10 s).

    .venv/bin/python tests/test_app_smoke.py
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vanishing_act import app, ui  # noqa: E402

W, H, FPS, SECONDS = 640, 360, 15, 3


def make_video(path: Path) -> None:
    rng = np.random.default_rng(0)
    room = cv2.GaussianBlur(rng.integers(40, 200, (H, W, 3), dtype=np.uint8), (0, 0), 6)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(FPS * SECONDS):
        f = room.copy()
        cx = W // 2 + int(40 * np.sin(i / 8))  # a simple "person": head and shoulders, moving a little
        cv2.circle(f, (cx, 150), 55, (90, 120, 190), -1)
        cv2.ellipse(f, (cx, H), (150, 120), 0, 180, 360, (60, 60, 140), -1)
        out.write(f)
    out.release()


def main() -> None:
    assert isinstance(ui.font(20, "Semibold"), ui.ImageFont.FreeTypeFont), "no system font found"
    with tempfile.TemporaryDirectory() as d:
        src, rec = Path(d) / "in.mp4", Path(d) / "out.mp4"
        make_video(src)
        app.main(["--input", str(src), "--no-vcam", "--no-preview", "--record", str(rec),
                  "--toggle-at", "0.8", "2.0"])
        cap = cv2.VideoCapture(str(rec))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n >= FPS * SECONDS - 1, f"recorded {n} frames, expected {FPS * SECONDS}"
    print(f"app smoke test ok ({n} frames)")


if __name__ == "__main__":
    main()
