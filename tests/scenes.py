"""Randomized synthetic scenes for checking the vanish fill on rooms, cameras and hands unlike any
one setup.

Each seed builds a scene:
- a random room: dark, mid or bright walls, colour tint, light gradient, furniture shapes, texture;
- a camera size of 640x480, 1280x720 or 1920x1080;
- a body, and 1-2 hands of random size moving along random paths, with landmarks that lag
  0-300 ms and jitter;
- maybe fingertips the person detector misses, and maybe something wrong in the background
  snapshot where a hand will go;
- auto-exposure that is still, wobbles, steps when the hands go up, or both;
- light the hands throw on the room (bounce or shadow, up to 30%), sensor noise, and maybe a
  non-linear camera tone curve.

Timeline, vanished throughout: 3 s hands down, then 2.5 s with the hands up and moving, then
1.5 s hands down again.

Metrics (mean absolute error in 0-255 levels; lower is better):
  up_err    fill around and behind the hands at the end of the hands-up phase, vs the room as lit now
  tip       error where fingertips were missed by the person detector (includes the hand's light)
  tip_shows fraction of those fingertip pixels that still look like skin rather than the room
  down_err  fill behind the body after the hands are lowered
  baked     background snapshot where the hands were, vs the true room (lighting baked in shows here)

Run the batch: .venv/bin/python tests/scenes.py [N] [--seed0 S] [--only-on] [--set NAME=VALUE ...]
  Each seed is run without ("off") and with ("on") the hand features: the raised-hand snapshot
  re-sync and the hand-landmark cover. --set overrides a constant in vanishing_act.background
  (for parameter sweeps), e.g. --set "HAND_COVER=0.12".
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import vanishing_act.background as B  # noqa: E402

T_DOWN, T_UP, T_AFTER = 90, 75, 45   # frames at 30 fps
SIZES = [(1280, 720), (1920, 1080), (640, 480), (1280, 720)]
SKIN = (95, 125, 175)


@dataclass
class Result:
    desc: str
    metrics: dict
    frames: dict = field(default_factory=dict)   # with keep=True: camera and output, hands up


def make_room(rng, W, H):
    level = rng.choice(["dark", "mid", "bright"])
    base = {"dark": rng.uniform(35, 80), "mid": rng.uniform(90, 160), "bright": rng.uniform(170, 232)}[level]
    tint = rng.uniform(0.8, 1.1, 3)
    gx = np.linspace(1 - rng.uniform(0, .3), 1 + rng.uniform(0, .3), W)[None, :, None]
    gy = np.linspace(1 + rng.uniform(-.15, .15), 1, H)[:, None, None]
    img = base * tint * gx * gy * np.ones((H, W, 3))
    for _ in range(rng.integers(3, 12)):   # furniture, frames, doors
        x, y = rng.integers(0, W), rng.integers(0, H)
        w, h = rng.integers(W // 30, W // 4), rng.integers(H // 30, H // 3)
        col = rng.uniform(0, 255, 3)
        if rng.random() < .5:
            cv2.rectangle(img, (x, y), (x + w, y + h), col.tolist(), -1)
        else:
            cv2.ellipse(img, (x, y), (w // 2, h // 2), rng.uniform(0, 180), 0, 360, col.tolist(), -1)
    tex = cv2.GaussianBlur(rng.normal(0, rng.uniform(0, 8), (H, W)).astype(np.float32), (0, 0), rng.uniform(1, 4))
    return np.clip(img + tex[..., None], 0, 255).astype(np.float32), level


def hand_shape(cx, cy, size, ang, W, H):
    """Palm, five fingers and forearm. Returns (mask, 21 landmarks inside it, fingertip segments, finger width)."""
    m = np.zeros((H, W), np.uint8)
    u = np.array([np.sin(ang), -np.cos(ang)])
    v = np.array([u[1], -u[0]])
    c = np.array([cx, cy])
    cv2.ellipse(m, (int(cx), int(cy)), (int(size * .28), int(size * .32)), np.degrees(ang), 0, 360, 1, -1)
    pts = [c - u * size * .3]
    tips = []
    for j, off in enumerate((-.3, -.12, 0.04, .2, .34)):
        base = c + u * size * .2 + v * size * off * (1.4 if j == 0 else 1)
        L = size * (0.42 if j in (1, 2, 3) else 0.32)
        tip = base + u * L
        cv2.line(m, tuple(base.astype(int)), tuple(tip.astype(int)), 1, max(2, int(size * .09)))
        pts += [base + u * L * f for f in (0, .35, .7, 1.0)]
        tips.append((base + u * L * .75, tip))
    forearm = c - u * size * 1.6
    cv2.line(m, tuple((c - u * size * .2).astype(int)), tuple(forearm.astype(int)), 1, int(size * .45))
    return m.astype(np.float32), np.array(pts), tips, int(size * .09)


def body_mask(cx, W, H):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (cx, int(H * .42)), (int(W * .09), int(H * .2)), 0, 0, 360, 1.0, -1)
    cv2.rectangle(m, (cx - int(W * .2), int(H * .6)), (cx + int(W * .2), H), 1.0, -1)
    return m


def simulate(seed: int, features: bool = True, size: tuple[int, int] | None = None, keep: bool = False) -> Result:
    """Run one scene. features: use the hand features (raised-hand re-sync and hand-landmark cover)."""
    rng = np.random.default_rng(seed)
    W, H = SIZES[rng.integers(0, len(SIZES))]
    if size is not None:
        W, H = size
    room, level = make_room(rng, W, H)
    body_cx = int(rng.uniform(.3, .7) * W)
    body = body_mask(body_cx, W, H)
    hands = []
    for _ in range(rng.integers(1, 3)):
        hand_size = rng.uniform(.12, .32) * W
        side = rng.choice([-1, 1])
        start = np.array([body_cx + side * rng.uniform(.1, .35) * W, rng.uniform(.25, .55) * H])
        hands.append(dict(size=hand_size, start=start, vel=rng.normal(0, .08 * W, 2), ang=rng.uniform(-.5, .5)))
    lag = int(rng.integers(0, 10))                    # landmark latency in frames (0-300 ms)
    missed_tip = rng.random() < .6
    dirty = rng.random() < .5
    exposure = rng.choice(["still", "wobble", "step", "wobble+step"])
    wob, step = rng.uniform(.02, .05), rng.choice([-1, 1]) * rng.uniform(.05, .12)
    light = rng.uniform(-.3, .3)                      # the hands' bounce light (+) or shadow (-) on the room
    reach = rng.uniform(.05, .2) * W
    noise = rng.uniform(1, 4)
    tone = rng.random() < .5
    if dirty:   # something wrong in the snapshot where the first hand will go
        h0 = hands[0]
        dirty_spec = (tuple(h0["start"].astype(int)), (int(h0["size"] * .4), int(h0["size"] * .9)),
                      rng.uniform(0, 180), rng.uniform(0, 255, 3).tolist())

    def hand_state(t_up):
        out = []
        for h in hands:
            c = np.clip(h["start"] + h["vel"] * t_up, [0.05 * W, 0.1 * H], [0.95 * W, 0.8 * H])
            out.append(hand_shape(c[0], c[1], h["size"], h["ang"], W, H))
        return out

    def gain(t, up):
        g = 1.0
        if "wobble" in exposure:
            g *= 1 + wob * np.sin(2 * np.pi * t / 1.3)
        if "step" in exposure and up:
            g *= 1 + step
        return g

    def lit_room(t, up, hand_m):
        img = room * gain(t, up)
        if up:
            dist = cv2.distanceTransform((hand_m < .5).astype(np.uint8), cv2.DIST_L2, 3)
            img = img * (1 + light * np.exp(-dist / reach))[..., None]
        if tone:
            x = np.clip(img, 0, 255) / 255
            img = 255 * (1 - np.exp(-1.6 * x)) / (1 - np.exp(-1.6))
        return np.clip(img, 0, 255)

    clean_ref = lit_room(0.0, False, None)   # the empty room as the camera saw it when the snapshot was taken
    snap = clean_ref.copy()
    if dirty:
        c, ax, an, col = dirty_spec
        cv2.ellipse(snap, c, ax, an, 0, 360, col, -1)
    bgm = B.BackgroundModel(W, H)
    bgm._capture(snap)

    t, dt = 0.0, 1 / 30
    hist, metrics, frames = [], {}, {}
    hands_seen = np.zeros((H, W), bool)
    for i in range(T_DOWN + T_UP + T_AFTER):
        up = T_DOWN <= i < T_DOWN + T_UP
        state = hand_state((i - T_DOWN) * dt) if up else []
        hand_m = np.zeros((H, W), np.float32)
        for m, *_ in state:
            hand_m = np.maximum(hand_m, m)
        truth = lit_room(t, up, hand_m)
        frame = truth + rng.normal(0, noise, truth.shape)
        frame[body > .5] = (50, 45, 40)
        frame[hand_m > .5] = SKIN
        seg = np.maximum(body, hand_m)               # what the person detector reports
        tip_px = np.zeros((H, W), bool)
        if up and missed_tip:                        # it misses the outer part of three fingers
            for _, _, tips, thick in state:
                for a, b in tips[1:4]:
                    tm = np.zeros((H, W), np.uint8)
                    cv2.line(tm, tuple(a.astype(int)), tuple(b.astype(int)), 1, thick)
                    tip_px |= tm > 0
            seg[tip_px] = 0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        hist.append([pts + rng.normal(0, .01 * W, pts.shape) for _, pts, _, _ in state])
        lms = hist[max(0, len(hist) - 1 - lag)] if (features and up) else None
        bgm.update(frame, seg, t, hands=lms or None)
        if up:
            hands_seen |= hand_m > .5
        if i in (T_DOWN + T_UP - 1, T_DOWN + T_UP + T_AFTER - 1):
            vm = B.vanish_mask(seg, W, lms or None)
            out = B.composite(frame, bgm.fill(frame, vm), vm)
            err = np.abs(out.astype(np.float32) - truth).mean(2)
            if up:
                near = cv2.dilate((hand_m > .5).astype(np.uint8), np.ones((int(W * .06) | 1,) * 2, np.uint8)) > 0
                metrics["up_err"] = float(err[near & (B.vanish_mask(seg, W) > .5)].mean())
                metrics["tip"] = float(err[tip_px].mean()) if tip_px.any() else 0.0
                skin_like = np.abs(out.astype(np.float32) - SKIN).mean(2) < err
                metrics["tip_shows"] = float(skin_like[tip_px].mean()) if tip_px.any() else 0.0
                if keep:
                    frames.update(camera=frame, output=out)
            else:
                metrics["down_err"] = float(err[body > .5].mean())
                zone = cv2.dilate(hands_seen.astype(np.uint8), np.ones((int(W * .1) | 1,) * 2, np.uint8)) > 0
                metrics["baked"] = float(np.abs(bgm.ref - clean_ref).mean(2)[zone].mean())
        t += dt
    desc = (f"{W}x{H} {level:6s} hands={len(hands)} lag={lag * 33:3d}ms missed_tip={'Y' if missed_tip else 'n'} "
            f"wrong_snapshot={'Y' if dirty else 'n'} exposure={exposure:11s} hand_light={light:+.2f} "
            f"noise={noise:.1f} tone_curve={'Y' if tone else 'n'}")
    return Result(desc, metrics, frames)


KEYS = ["up_err", "tip", "tip_shows", "down_err", "baked"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Randomized synthetic scenes: hand features off vs on.")
    ap.add_argument("n", type=int, nargs="?", default=24)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--only-on", action="store_true", help="run with the hand features only (parameter sweeps)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    for kv in args.set:
        name, value = kv.split("=", 1)
        setattr(B, name, eval(value))   # a constant from vanishing_act.background, e.g. (0.5, 0.04)
    rows, t0 = [], time.time()
    for s in range(args.seed0, args.seed0 + args.n):
        on = simulate(s, True)
        off = on if args.only_on else simulate(s, False)
        rows.append((s, off.metrics, on.metrics))
        print(f"[{s:3d}] {on.desc}\n      " + "  ".join(
            f"{k} {off.metrics[k]:5.1f}->{on.metrics[k]:5.1f}" for k in KEYS), flush=True)
    print(f"\n{args.n} scenes in {time.time() - t0:.0f} s   (off -> on)")
    for k in KEYS:
        a, b = np.array([r[1][k] for r in rows]), np.array([r[2][k] for r in rows])
        worse = [(r[0], round(r[2][k] - r[1][k], 1)) for r in rows if r[2][k] > r[1][k] + 1.5]
        print(f"{k:8s} median {np.median(a):5.1f} -> {np.median(b):5.1f}   worst {a.max():5.1f} -> {b.max():5.1f}"
              f"   worse by >1.5 in: {worse or 'none'}")


if __name__ == "__main__":
    main()
