"""Randomized synthetic scenes (tests/scenes.py), run small: the hand features must help where
something is wrong and never hurt elsewhere, across rooms, lighting and hands unlike any one setup.
Run: .venv/bin/python tests/test_robustness.py   (the full batch: tests/scenes.py)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import simulate  # noqa: E402

SIZE = (640, 360)   # small for speed; tests/scenes.py runs the full batch at 640x480, 720p and 1080p
# A spread picked from a 30-seed scan at this size (each scene prints its own description):
# wrong snapshots near the hands, missed fingertips with 66-264 ms landmark lag, dark/mid/bright
# rooms, one or two hands, bounce light and shadows up to 27%.
SEEDS = [1, 16, 17, 20, 11]


def test_hand_features_across_scenes():
    """Per scene: never worse. Across scenes: clearly better around the hands."""
    up_off = up_on = 0.0
    for seed in SEEDS:
        off, run_on = simulate(seed, False, SIZE), simulate(seed, True, SIZE)
        off, on = off.metrics, run_on.metrics
        print(f"seed {seed}: {run_on.desc}\n   " + "  ".join(f"{k} {off[k]:.2f}->{on[k]:.2f}" for k in off))
        # Never worse once the hands are down, and no hand light baked into the snapshot.
        assert on["down_err"] <= off["down_err"] + 1.0, (seed, off, on)
        assert on["baked"] <= off["baked"] + 0.5, (seed, off, on)
        # Around the hands at most a small cost: covering the hands fills a little more of the room.
        assert on["up_err"] <= off["up_err"] + 3.0, (seed, off, on)
        # Fingertips the person detector misses are covered by the hand landmarks.
        assert on["tip_shows"] <= 0.05, (seed, off, on)
        up_off, up_on = up_off + off["up_err"], up_on + on["up_err"]
    print(f"error around the hands, all scenes: {up_off:.1f} -> {up_on:.1f}")
    assert up_on < 0.6 * up_off, (up_off, up_on)


if __name__ == "__main__":
    test_hand_features_across_scenes()
    print("ROBUSTNESS OK")
