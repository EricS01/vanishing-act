"""Procedural anime-style smoke poof (original artwork, drawn every frame).

Look: chunky cel-shaded cloud puffs (white tops, light-gray undersides, soft gray
outline), a quick white shock ring, and a few small puffs flung outward.

Timeline (seconds):
  0.00-0.11  puffs balloon out with a little overshoot, ring flashes
  SWAP_T     the person is swapped (vanish or reappear) while fully covered
  ~0.3-0.9   puffs drift apart, shrink and fade
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SWAP_T = 0.09
GROW_T = 0.11
FADE_T = 0.45

BASE = np.array([212, 211, 208], np.float32)   # BGR light gray, very slightly warm
LIGHT = np.array([252, 252, 251], np.float32)
LINE = np.array([150, 148, 145], np.float32)


@dataclass
class Puff:
    x: float
    y: float
    r: float          # full radius
    delay: float
    vx: float         # drift, per second
    vy: float
    fade_at: float    # local time when fading starts
    drag: float       # 0 = constant velocity, higher = slows down fast


def _ease_out_back(x: float, overshoot: float = 1.6) -> float:
    x = min(max(x, 0.0), 1.0) - 1.0
    return 1.0 + x * x * ((overshoot + 1.0) * x + overshoot)


class SmokePoof:
    def __init__(self, center: tuple[float, float], size: float, frame_w: int, frame_h: int, seed: int | None = None):
        self.w, self.h = frame_w, frame_h
        self.scale = 0.375  # render at reduced resolution, then upscale (shapes are soft, so this is invisible)
        self.cx, self.cy = center
        self.size = float(np.clip(size, 0.35 * frame_h, 1.05 * frame_h))
        rng = np.random.default_rng(seed)
        self.puffs = self._layout(rng)
        self.duration = max(p.delay + p.fade_at + FADE_T for p in self.puffs)

    def _layout(self, rng: np.random.Generator) -> list[Puff]:
        S, cx, cy = self.size, self.cx, self.cy
        puffs: list[Puff] = []
        # Big core puffs that hide the body.
        for _ in range(7):
            ox, oy = rng.normal(0, 0.13 * S, 2)
            d = np.hypot(ox, oy) + 1e-3
            puffs.append(Puff(cx + ox, cy + oy, rng.uniform(0.21, 0.29) * S, rng.uniform(0.0, 0.025),
                              ox / d * 0.10 * S, oy / d * 0.10 * S - 0.06 * S, rng.uniform(0.28, 0.40), 1.5))
        # A ring of medium puffs around the edge.
        n = 12
        for i in range(n):
            a = 2 * np.pi * i / n + rng.uniform(-0.2, 0.2)
            dist = rng.uniform(0.30, 0.44) * S
            ux, uy = np.cos(a), np.sin(a)
            puffs.append(Puff(cx + ux * dist, cy + uy * dist, rng.uniform(0.11, 0.17) * S, rng.uniform(0.01, 0.05),
                              ux * 0.30 * S, uy * 0.30 * S - 0.05 * S, rng.uniform(0.24, 0.36), 2.5))
        # Small puffs flung outward.
        for _ in range(8):
            a = rng.uniform(0, 2 * np.pi)
            ux, uy = np.cos(a), np.sin(a)
            speed = rng.uniform(1.0, 1.5) * S
            puffs.append(Puff(cx + ux * 0.32 * S, cy + uy * 0.32 * S, rng.uniform(0.035, 0.065) * S,
                              rng.uniform(0.05, 0.09), ux * speed, uy * speed, rng.uniform(0.15, 0.25), 5.0))
        return puffs

    def done(self, t: float) -> bool:
        return t >= self.duration

    def _puff_state(self, p: Puff, t: float):
        lt = t - p.delay
        if lt <= 0:
            return None
        grow = _ease_out_back(lt / GROW_T)
        # Exponentially decelerating drift.
        travel = (1.0 - np.exp(-p.drag * lt)) / p.drag
        x, y = p.x + p.vx * travel, p.y + p.vy * travel
        f = np.clip((lt - p.fade_at) / FADE_T, 0.0, 1.0)
        r = p.r * grow * (1.0 + 0.06 * np.sin(lt * 9.0 + p.x)) * (1.0 - 0.8 * f ** 0.8)
        alpha = 1.0 - f ** 3
        if r < 1 or alpha <= 0.01:
            return None
        return x, y, r, alpha

    def render(self, frame: np.ndarray, t: float) -> np.ndarray:
        """Draw the poof over frame (BGR uint8) at local time t seconds. Returns a new frame."""
        if t < 0 or self.done(t):
            return frame
        s = self.scale
        hw, hh = int(self.w * s), int(self.h * s)
        body = np.zeros((hh, hw), np.uint8)
        light = np.zeros((hh, hw), np.uint8)
        tmp = np.zeros((hh, hw), np.uint8)

        def stamp(layer: np.ndarray, x: float, y: float, r: float, a: float) -> None:
            x0, y0 = max(int(x - r - 2), 0), max(int(y - r - 2), 0)
            x1, y1 = min(int(x + r + 3), hw), min(int(y + r + 3), hh)
            if x1 <= x0 or y1 <= y0:
                return
            roi = tmp[y0:y1, x0:x1]
            roi[:] = 0
            cv2.circle(roi, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), int(round(r * 4)),
                       int(255 * a), -1, cv2.LINE_AA, shift=2)
            np.maximum(layer[y0:y1, x0:x1], roi, out=layer[y0:y1, x0:x1])

        for p in self.puffs:
            st = self._puff_state(p, t)
            if st is None:
                continue
            x, y, r, a = st[0] * s, st[1] * s, st[2] * s, st[3]
            stamp(body, x, y, r, a)
            # Lit part: the same puff nudged up-left and a bit smaller (light from the top-left).
            stamp(light, x - 0.14 * r, y - 0.18 * r, 0.80 * r, a)

        body_f = body.astype(np.float32) / 255.0
        light_f = np.minimum(light.astype(np.float32) / 255.0, body_f)
        # Soft outline: a thin band just outside the cloud.
        k = max(3, int(self.h * s * 0.008)) | 1
        grown = cv2.dilate(body_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        outline = np.clip(grown - body_f, 0, 1) * 0.85

        alpha = np.maximum(body_f, outline)
        lit = light_f / np.maximum(body_f, 1e-4)
        line_w = outline / np.maximum(alpha, 1e-4)
        color = BASE * (1 - lit)[..., None] + LIGHT * lit[..., None]
        color = color * (1 - line_w)[..., None] + LINE * line_w[..., None]

        # Shock ring in the first instant.
        if t < 0.16:
            ring = np.zeros((hh, hw), np.float32)
            q = t / 0.16
            rr = (0.25 + 0.55 * (1 - (1 - q) ** 2)) * self.size * s
            thick = max(1, int((1 - q) * 0.018 * self.size * s))
            cv2.circle(ring, (int(self.cx * s), int(self.cy * s)), int(rr), 0.9 * (1 - q), thick, cv2.LINE_AA)
            color = color * (1 - ring)[..., None] + LIGHT * ring[..., None]
            alpha = np.maximum(alpha, ring)

        # Upscale and blend only inside the area the effect touches.
        bx, by, bw, bh = cv2.boundingRect((alpha > 0.003).astype(np.uint8))
        if bw == 0 or bh == 0:
            return frame
        pad = 2
        x0, x1 = max(bx - pad, 0), min(bx + bw + pad, hw)
        y0, y1 = max(by - pad, 0), min(by + bh + pad, hh)
        X0, Y0 = int(x0 / s), int(y0 / s)
        X1, Y1 = min(int(x1 / s), self.w), min(int(y1 / s), self.h)
        size = (X1 - X0, Y1 - Y0)
        col_big = cv2.resize(np.clip(color[y0:y1, x0:x1], 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
        a_big = cv2.resize(alpha[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)
        out = frame.copy()
        out[Y0:Y1, X0:X1] = cv2.blendLinear(col_big, frame[Y0:Y1, X0:X1], a_big, 1.0 - a_big)
        return out


def poof_placement(person: np.ndarray, frame_w: int, frame_h: int) -> tuple[tuple[float, float], float]:
    """Center and size for a poof covering the person (falls back to frame center)."""
    m = person > 0.5
    if m.mean() < 0.002:
        return (frame_w / 2, frame_h * 0.55), frame_h * 0.7
    ys, xs = np.nonzero(m)
    x0, x1 = np.percentile(xs, [2, 98])
    y0, y1 = np.percentile(ys, [2, 98])
    cx, cy = float(xs.mean()), float(ys.mean())
    size = max(x1 - x0, (y1 - y0)) * 0.85
    return (cx, cy), float(size)
