"""Peace sign detection (index + middle fingers up in a V) from MediaPipe hand landmarks.

The sign, with either hand: index and middle fingers straight and spread into a V, ring and
pinky folded, pointing roughly up. The checks produce soft scores, so one wobbly landmark
does not break detection; the trigger then needs the sign held for a moment.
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
    min_extended: float = 0.55   # index/middle "straightness" score needed
    min_curled: float = 0.45     # ring/pinky curl score needed (one hand: a bit stricter than two)
    min_spread: float = 12.0     # degrees between index and middle: a V, not two fingers together...
    max_spread: float = 75.0     # ...nor fingers splayed sideways
    max_tilt: float = 60.0       # degrees the V may lean away from straight up


@dataclass
class HandShape:
    extended: float      # 0..1, how clearly index+middle are straight and out
    curled: float        # 0..1, how clearly ring+pinky are folded
    spread: float        # degrees between the index and middle fingers
    tilt: float          # degrees the V leans away from straight up (image up)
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


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    n = np.linalg.norm(u) * np.linalg.norm(v)
    if n < 1e-6:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / n, -1.0, 1.0))))


def analyze_hand(landmarks, width: int, height: int) -> HandShape:
    """landmarks: sequence of 21 objects with .x .y .z (normalized, MediaPipe style)."""
    # 3D points in pixel-ish units (MediaPipe z uses roughly the same scale as x).
    p3 = np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks], np.float32)
    p2 = p3[:, :2]
    extended = min(_finger_straightness(p3, INDEX), _finger_straightness(p3, MIDDLE))
    curled = 0.5 * (_finger_curl(p3, RING) + _finger_curl(p3, PINKY))
    index_dir = p2[INDEX[3]] - p2[INDEX[0]]
    middle_dir = p2[MIDDLE[3]] - p2[MIDDLE[0]]
    spread = _angle_deg(index_dir, middle_dir)
    v_dir = index_dir / max(np.linalg.norm(index_dir), 1e-6) + middle_dir / max(np.linalg.norm(middle_dir), 1e-6)
    tilt = _angle_deg(v_dir, np.array([0.0, -1.0]))
    size = float(np.linalg.norm(p2[MIDDLE[0]] - p2[WRIST]))
    return HandShape(extended, curled, spread, tilt, max(size, 1.0))


def _check(h: HandShape, cfg: SignConfig) -> tuple[dict, float]:
    checks = {
        "extended": h.extended >= cfg.min_extended,
        "curled": h.curled >= cfg.min_curled,
        "spread": cfg.min_spread <= h.spread <= cfg.max_spread,
        "upright": h.tilt <= cfg.max_tilt,
    }
    score = float(np.mean([
        _ramp(h.extended, 0.0, cfg.min_extended),
        _ramp(h.curled, 0.0, cfg.min_curled),
        min(_ramp(h.spread, 0.0, cfg.min_spread), _ramp(h.spread, cfg.max_spread * 1.5, cfg.max_spread)),
        _ramp(h.tilt, 180.0, cfg.max_tilt),
    ]))
    return checks, score


def evaluate_sign(hands: list[HandShape], cfg: SignConfig | None = None) -> SignResult:
    """The sign counts if either hand makes it; details describe the closest hand."""
    cfg = cfg or SignConfig()
    res = SignResult(hands=len(hands))
    best = None
    for h in hands:
        checks, score = _check(h, cfg)
        ok = all(checks.values())
        if best is None or (ok, score) > (best[0], best[1]):
            best = (ok, score, checks, h)
    if best is None:
        return res
    res.ok, res.score, checks, h = best
    res.details = {
        "extended": round(h.extended, 2),
        "curled": round(h.curled, 2),
        "spread": round(h.spread, 1),
        "tilt": round(h.tilt, 1),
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
