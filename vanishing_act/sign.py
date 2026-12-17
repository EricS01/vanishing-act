"""Cross hand sign detection (index+middle fingers of both hands crossed in a +) from MediaPipe hand landmarks.

The sign: each hand points its index + middle fingers out together (ring and
pinky curled), and the two "blades" cross each other at roughly a right angle,
forming a "+".

When the hands cross, the back hand is partly hidden, so MediaPipe guesses
some of its landmarks. The checks below are deliberately lenient and produce
soft scores so one bad landmark does not break detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WRIST = 0
INDEX = (5, 6, 7, 8)    # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)

@dataclass
class SignConfig:
    min_cross_angle: float = 50.0     # degrees away from parallel (90 = a perfect "+")
    max_cross_gap: float = 0.55       # max distance between the two blades, in hand sizes
    min_extended: float = 0.55        # index/middle "straightness" score needed on both hands
    min_curled: float = 0.35          # average ring/pinky curl score over both hands


@dataclass
class HandShape:
    extended: float      # 0..1, how clearly index+middle are straight and out
    curled: float        # 0..1, how clearly ring+pinky are folded
    base: np.ndarray     # 2D point between index and middle knuckles (pixels)
    tip: np.ndarray      # 2D point between index and middle fingertips (pixels)
    size: float          # wrist to middle knuckle distance (pixels)


@dataclass
class SignResult:
    ok: bool = False
    score: float = 0.0
    hands: int = 0
    details: dict = field(default_factory=dict)


def _ramp(x: float, lo: float, hi: float) -> float:
    """0 at lo, 1 at hi, linear in between (works for lo > hi too)."""
    if hi == lo:
        return float(x >= hi)
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _bend_deg(p: np.ndarray, a: int, b: int, c: int) -> float:
    """Bend angle at joint b in degrees (0 = perfectly straight)."""
    v1 = p[b] - p[a]
    v2 = p[c] - p[b]
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / n, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def _finger_straightness(p: np.ndarray, finger: tuple[int, int, int, int]) -> float:
    mcp, pip, dip, tip = finger
    bend = _bend_deg(p, mcp, pip, dip) + _bend_deg(p, pip, dip, tip)
    reach = np.linalg.norm(p[tip] - p[WRIST]) / max(np.linalg.norm(p[pip] - p[WRIST]), 1e-6)
    return min(_ramp(bend, 90.0, 35.0), _ramp(reach, 1.0, 1.25))


def _finger_curl(p: np.ndarray, finger: tuple[int, int, int, int]) -> float:
    mcp, pip, dip, tip = finger
    bend = _bend_deg(p, mcp, pip, dip) + _bend_deg(p, pip, dip, tip)
    reach = np.linalg.norm(p[tip] - p[WRIST]) / max(np.linalg.norm(p[pip] - p[WRIST]), 1e-6)
    return max(_ramp(bend, 50.0, 120.0), _ramp(reach, 1.15, 0.9))


def analyze_hand(landmarks, width: int, height: int) -> HandShape:
    """landmarks: sequence of 21 objects with .x .y .z (normalized, MediaPipe style)."""
    # 3D points in pixel-ish units (MediaPipe z uses roughly the same scale as x).
    p3 = np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks], np.float32)
    p2 = p3[:, :2]
    extended = min(_finger_straightness(p3, INDEX), _finger_straightness(p3, MIDDLE))
    curled = 0.5 * (_finger_curl(p3, RING) + _finger_curl(p3, PINKY))
    base = 0.5 * (p2[INDEX[0]] + p2[MIDDLE[0]])
    tip = 0.5 * (p2[INDEX[3]] + p2[MIDDLE[3]])
    size = float(np.linalg.norm(p2[MIDDLE[0]] - p2[WRIST]))
    return HandShape(extended, curled, base, tip, max(size, 1.0))


def _segment_distance(a0, a1, b0, b1) -> float:
    """Shortest distance between 2D segments a0-a1 and b0-b1."""

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1, d2 = cross(b0, b1, a0), cross(b0, b1, a1)
    d3, d4 = cross(a0, a1, b0), cross(a0, a1, b1)
    if (d1 * d2 < 0) and (d3 * d4 < 0):
        return 0.0  # proper intersection

    def point_seg(p, s0, s1):
        v = s1 - s0
        t = np.clip(np.dot(p - s0, v) / max(np.dot(v, v), 1e-6), 0.0, 1.0)
        return float(np.linalg.norm(p - (s0 + t * v)))

    return min(point_seg(a0, b0, b1), point_seg(a1, b0, b1), point_seg(b0, a0, a1), point_seg(b1, a0, a1))


def evaluate_sign(hands: list[HandShape], cfg: SignConfig | None = None) -> SignResult:
    cfg = cfg or SignConfig()
    res = SignResult(hands=len(hands))
    if len(hands) < 2:
        return res
    a, b = hands[0], hands[1]

    va, vb = a.tip - a.base, b.tip - b.base
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < 1e-3 or nb < 1e-3:
        return res
    # Angle away from parallel, 0..90 (direction of each blade does not matter for a "+").
    perp = float(np.degrees(np.arccos(np.clip(abs(np.dot(va, vb)) / (na * nb), 0.0, 1.0))))

    hand_size = 0.5 * (a.size + b.size)
    # Extend each blade backwards a little: the crossing point often sits at the knuckles.
    a0, b0 = a.base - 0.35 * va, b.base - 0.35 * vb
    gap = _segment_distance(a0, a.tip, b0, b.tip) / hand_size

    extended = min(a.extended, b.extended)
    curled = 0.5 * (a.curled + b.curled)

    checks = {
        "extended": extended >= cfg.min_extended,
        "curled": curled >= cfg.min_curled,
        "angle": perp >= cfg.min_cross_angle,
        "crossing": gap <= cfg.max_cross_gap,
    }
    res.ok = all(checks.values())
    res.score = float(
        np.mean([
            _ramp(extended, 0.0, cfg.min_extended),
            _ramp(curled, 0.0, cfg.min_curled),
            _ramp(perp, 0.0, cfg.min_cross_angle),
            _ramp(gap, cfg.max_cross_gap * 2, cfg.max_cross_gap),
        ])
    )
    res.details = {
        "extended": round(extended, 2),
        "curled": round(curled, 2),
        "angle": round(perp, 1),
        "gap": round(gap, 2),
        **{f"{k}_ok": v for k, v in checks.items()},
    }
    return res


class SignTrigger:
    """Turns per-frame sign detections into single trigger events.

    - The sign must be held for `hold_s` (brief detection dropouts are tolerated).
    - After triggering, the sign must be released for `release_s`, and at least
      `cooldown_s` must pass, before it can trigger again. Holding the sign
      therefore never toggles twice.
    """

    def __init__(self, hold_s: float = 0.35, release_s: float = 0.4, cooldown_s: float = 1.2, dropout_s: float = 0.15):
        self.hold_s, self.release_s, self.cooldown_s, self.dropout_s = hold_s, release_s, cooldown_s, dropout_s
        self.armed = True
        self.hold_start: float | None = None
        self.last_seen: float | None = None
        self.last_trigger = -1e9

    def progress(self, t: float) -> float:
        if not self.armed or self.hold_start is None:
            return 0.0
        return float(np.clip((t - self.hold_start) / self.hold_s, 0.0, 1.0))

    def update(self, detected: bool, t: float) -> bool:
        if detected:
            if self.hold_start is None or (self.last_seen is not None and t - self.last_seen > self.dropout_s):
                self.hold_start = t
            self.last_seen = t
        elif self.last_seen is not None and t - self.last_seen > self.dropout_s:
            self.hold_start = None

        if not self.armed:
            released_long_enough = self.last_seen is None or t - self.last_seen >= self.release_s
            if released_long_enough and t - self.last_trigger >= self.cooldown_s:
                self.armed = True
                self.hold_start = None
            return False

        if self.hold_start is not None and t - self.hold_start >= self.hold_s:
            self.armed = False
            self.last_trigger = t
            self.hold_start = None
            return True
        return False
