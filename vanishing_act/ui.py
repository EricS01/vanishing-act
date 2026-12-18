"""Preview-window overlay: status chip, room setup card, sign progress, toasts and key hints.

Only the person running the app sees this; the call gets the clean video. Widgets are drawn
with Pillow (the system font, anti-aliased, rounded corners), cached, then alpha-blended onto
the frame, so a typical frame costs about a millisecond.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SS = 2  # widgets are drawn at 2x and scaled down, for smooth edges

# Colors (RGB).
INK = (245, 245, 247)
MUTED = (174, 174, 178)
PANEL = (22, 22, 26)
GREEN = (52, 199, 89)
VIOLET = (175, 82, 222)
AMBER = (255, 179, 64)
TRACK = (72, 72, 78)

# The running figure on the progress bars. A PNG with transparency, facing right, can replace the
# built-in one: put it at custom/runner.png (git-ignored) or pass --runner.
CUSTOM_RUNNER = Path(__file__).resolve().parent.parent / "custom" / "runner.png"
runner_path: Path | None = CUSTOM_RUNNER if CUSTOM_RUNNER.exists() else None

FONT_FILES = ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc",
              "/System/Library/Fonts/Helvetica.ttc"]


@lru_cache(maxsize=32)
def font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    for path in FONT_FILES:
        try:
            f = ImageFont.truetype(path, size)
        except OSError:
            continue
        try:
            f.set_variation_by_name(weight)
        except Exception:  # noqa: BLE001 - not a variable font: keep its default weight
            pass
        return f
    return ImageFont.load_default(size)


def _text_w(text: str, f) -> int:
    return int(np.ceil(f.getlength(text)))


def _finish(img: Image.Image) -> np.ndarray:
    """2x RGBA drawing -> 1x BGRA float array, alpha in 0..1."""
    w, h = img.size
    img = img.resize((max(1, w // SS), max(1, h // SS)), Image.LANCZOS)
    a = np.asarray(img, np.float32) / 255.0
    return a[..., [2, 1, 0, 3]].copy()


def blend(dst: np.ndarray, patch: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """Alpha-blend a BGRA patch onto a BGR uint8 image in place, clipped to the image."""
    H, W = dst.shape[:2]
    h, w = patch.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    p = patch[y0 - y:y1 - y, x0 - x:x1 - x]
    a = p[..., 3:4] * opacity
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (roi * (1 - a) + p[..., :3] * 255.0 * a).astype(np.uint8)


def _canvas(w: int, h: int):
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _panel(d: ImageDraw.ImageDraw, w: int, h: int, r: int, alpha: int = 168) -> None:
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), r * SS, fill=PANEL + (alpha,))


@lru_cache(maxsize=64)
def status_chip(vanished: bool, still_room: bool, s: float) -> np.ndarray:
    """'You're visible' / 'You're vanished' with a colored dot, plus the room mode."""
    big, small = font(round(19 * s), "Semibold"), font(round(15 * s), "Medium")
    title = "You're vanished" if vanished else "You're visible"
    sub = "Still room" if still_room else "Live room"
    pad, dot, gap = round(16 * s), round(10 * s), round(10 * s)
    sep = round(14 * s)
    w = pad + dot + gap + _text_w(title, big) + sep * 2 + 1 + _text_w(sub, small) + pad
    h = round(44 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, h // 2)
    x = pad
    color = VIOLET if vanished else GREEN
    d.ellipse(((x) * SS, (h - dot) // 2 * SS, (x + dot) * SS, ((h - dot) // 2 + dot) * SS), fill=color + (255,))
    x += dot + gap
    d.text((x * SS, h // 2 * SS), title, font=font(round(19 * s) * SS, "Semibold"), fill=INK + (255,), anchor="lm")
    x += _text_w(title, big) + sep
    d.line((x * SS, round(h * 0.3) * SS, x * SS, round(h * 0.7) * SS), fill=MUTED + (110,), width=SS)
    x += sep + 1
    d.text((x * SS, h // 2 * SS), sub, font=font(round(15 * s) * SS, "Medium"), fill=MUTED + (255,), anchor="lm")
    return _finish(img)


@lru_cache(maxsize=128)
def setup_card(pct: int, s: float) -> np.ndarray:
    """First-run card: ask the person to step out of view so the empty room can be captured.
    The runner rides the progress bar."""
    run = runner(round(58 * s))
    w, h = round(460 * s), round(100 * s) + run.height // SS + round(26 * s)
    pad = round(26 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, round(20 * s), 200)
    d.text((pad * SS, round(38 * s) * SS), "Step out of view for a second", font=font(round(24 * s) * SS, "Semibold"),
           fill=INK + (255,), anchor="lm")
    d.text((pad * SS, round(72 * s) * SS), "The app needs one look at your room without you in it.",
           font=font(round(15 * s) * SS, "Regular"), fill=MUTED + (255,), anchor="lm")
    bx0, bx1 = pad, w - pad - round(52 * s)
    bh = round(8 * s)
    by = h - round(26 * s) - bh
    d.rounded_rectangle((bx0 * SS, by * SS, bx1 * SS, (by + bh) * SS), bh * SS // 2, fill=TRACK + (255,))
    fx = bx0 + round((bx1 - bx0) * pct / 100)
    if fx > bx0 + bh:
        d.rounded_rectangle((bx0 * SS, by * SS, fx * SS, (by + bh) * SS), bh * SS // 2, fill=AMBER + (255,))
    d.text(((w - pad) * SS, (by + bh // 2) * SS), f"{pct}%", font=font(round(15 * s) * SS, "Semibold"),
           fill=INK + (255,), anchor="rm")
    _ride(img, run, fx, by - round(2 * s), bx0, bx1)
    return _finish(img)


@lru_cache(maxsize=256)
def hold_pill(vanished: bool, pct: int, s: float) -> np.ndarray:
    """Shown while the hand sign is being held: fills up until the poof, with the runner on top."""
    label = "Coming back…" if vanished else "Vanishing…"
    f = font(round(17 * s), "Semibold")
    pad = round(22 * s)
    run = runner(round(54 * s))
    top = run.height // SS + round(2 * s)  # room above the pill for the runner
    w, ph = max(round(240 * s), _text_w(label, f) + 2 * pad), round(44 * s)
    h = top + ph
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    pill = Image.new("RGBA", (w * SS, ph * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(pill)
    _panel(d, w, ph, ph // 2)
    fx = round(w * pct / 100)
    if fx > 0:
        fill = Image.new("RGBA", pill.size, (0, 0, 0, 0))
        ImageDraw.Draw(fill).rounded_rectangle((0, 0, w * SS - 1, ph * SS - 1), ph * SS // 2,
                                               fill=(VIOLET if not vanished else GREEN) + (215,))
        pill.alpha_composite(fill.crop((0, 0, fx * SS, ph * SS)), (0, 0))
        d = ImageDraw.Draw(pill)
    d.text((w // 2 * SS, ph // 2 * SS), label, font=font(round(17 * s) * SS, "Semibold"), fill=INK + (255,), anchor="mm")
    img.alpha_composite(pill, (0, top * SS))
    _ride(img, run, fx, top - round(1 * s), round(ph * 0.3), w - round(ph * 0.3))
    return _finish(img)


@lru_cache(maxsize=32)
def toast(text: str, s: float) -> np.ndarray:
    f = font(round(16 * s), "Medium")
    pad = round(18 * s)
    w, h = _text_w(text, f) + 2 * pad, round(38 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, h // 2, 190)
    d.text((w // 2 * SS, h // 2 * SS), text, font=font(round(16 * s) * SS, "Medium"), fill=INK + (255,), anchor="mm")
    return _finish(img)


@lru_cache(maxsize=8)
def key_hints(items: tuple[tuple[str, str], ...], s: float) -> np.ndarray:
    """A row of keycaps with labels, e.g. (('V', 'Vanish'), ('Q', 'Quit'))."""
    lf, kf = font(round(14 * s), "Medium"), font(round(13 * s), "Semibold")
    pad, cap, gap, item_gap = round(14 * s), round(22 * s), round(7 * s), round(18 * s)
    w = pad * 2 + sum(cap + gap + _text_w(label, lf) for _, label in items) + item_gap * (len(items) - 1)
    h = round(38 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, h // 2, 150)
    x = pad
    y0 = (h - cap) // 2
    for key, label in items:
        d.rounded_rectangle((x * SS, y0 * SS, (x + cap) * SS, (y0 + cap) * SS), round(6 * s) * SS,
                            fill=(235, 235, 240, 235))
        d.text(((x + cap / 2) * SS, (y0 + cap / 2) * SS), key, font=font(round(13 * s) * SS, "Semibold"),
               fill=(28, 28, 30, 255), anchor="mm")
        x += cap + gap
        d.text((x * SS, h // 2 * SS), label, font=font(round(14 * s) * SS, "Medium"), fill=INK + (235,), anchor="lm")
        x += _text_w(label, lf) + item_gap
    return _finish(img)


@lru_cache(maxsize=4)
def preview_note(s: float) -> np.ndarray:
    text = "Preview · labels are only visible to you"
    f = font(round(13 * s), "Medium")
    pad = round(12 * s)
    w, h = _text_w(text, f) + 2 * pad, round(28 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, h // 2, 165)
    d.text((w // 2 * SS, h // 2 * SS), text, font=font(round(13 * s) * SS, "Medium"), fill=(205, 205, 210, 255), anchor="mm")
    return _finish(img)


def text_panel(lines: list[str], s: float) -> np.ndarray:
    """Plain multi-line panel for the developer overlay (not cached: values change every frame)."""
    f = font(round(14 * s), "Regular")
    pad, lh = round(12 * s), round(21 * s)
    w = max(_text_w(t, f) for t in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad - round(4 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, round(12 * s), 185)
    for i, t in enumerate(lines):
        d.text((pad * SS, (pad + i * lh) * SS), t, font=font(round(14 * s) * SS, "Regular"), fill=INK + (255,))
    return _finish(img)


class Toasts:
    """One short message at a time, fading out."""

    SHOW_S, FADE_S = 2.0, 0.5

    def __init__(self):
        self.text, self.t0 = "", -1e9

    def show(self, text: str, t: float) -> None:
        self.text, self.t0 = text, t

    def opacity(self, t: float) -> float:
        age = t - self.t0
        if age < self.SHOW_S:
            return 1.0
        return max(0.0, 1.0 - (age - self.SHOW_S) / self.FADE_S)


def _step_badge(d: ImageDraw.ImageDraw, x: float, cy: float, r: float, n: int, state: str, s: float) -> None:
    """Numbered circle for the getting-started guide: 'done' (green check), 'now' (white) or 'next' (outline)."""
    box = ((x) * SS, (cy - r) * SS, (x + 2 * r) * SS, (cy + r) * SS)
    if state == "done":
        d.ellipse(box, fill=GREEN + (255,))
        pts = [(x + r * 0.55, cy + r * 0.02), (x + r * 0.88, cy + r * 0.36), (x + r * 1.48, cy - r * 0.34)]
        d.line([(px * SS, py * SS) for px, py in pts], fill=(255, 255, 255, 255), width=max(2, round(2.2 * s * SS)),
               joint="curve")
    elif state == "now":
        d.ellipse(box, fill=(235, 235, 240, 255))
        d.text(((x + r) * SS, cy * SS), str(n), font=font(round(12 * s) * SS, "Bold"), fill=(28, 28, 30, 255), anchor="mm")
    else:
        d.ellipse(box, outline=MUTED + (200,), width=max(1, round(1.5 * s * SS)))
        d.text(((x + r) * SS, cy * SS), str(n), font=font(round(12 * s) * SS, "Semibold"), fill=MUTED + (255,), anchor="mm")


@lru_cache(maxsize=8)
def getting_started(synced: bool, s: float) -> np.ndarray:
    """Subtle two-step guide: capture the empty room first, then make the sign."""
    steps = [("Empty room captured · B to retake" if synced else "Step out of view to capture your empty room",
              "done" if synced else "now"),
             ("Make the cross sign to vanish" if synced else "Then make the cross sign to vanish",
              "now" if synced else "next")]
    f = font(round(14 * s), "Medium")
    pad, r, gap, step_gap = round(14 * s), round(9 * s), round(8 * s), round(22 * s)
    w = pad * 2 + sum(2 * r + gap + _text_w(t, f) for t, _ in steps) + step_gap
    h = round(36 * s)
    img, d = _canvas(w, h)
    _panel(d, w, h, h // 2, 130)
    x = pad
    for i, (text, state) in enumerate(steps, 1):
        _step_badge(d, x, h / 2, r, i, state, s)
        x += 2 * r + gap
        color = INK + (235,) if state == "now" else MUTED + (255,)
        d.text((x * SS, h // 2 * SS), text, font=font(round(14 * s) * SS, "Medium"), fill=color, anchor="lm")
        x += _text_w(text, f) + step_gap
    return _finish(img)


def _ride(img: Image.Image, run: Image.Image, x: float, ground: float, lo: float, hi: float) -> None:
    """Put the runner on a bar: its leading edge at x (clamped to lo..hi), feet on `ground` (1x px)."""
    rw = run.width / SS
    left = min(max(x, lo), hi) - rw * 0.8
    img.alpha_composite(run, (round(left * SS), round((ground - run.height / SS) * SS)))


@lru_cache(maxsize=8)
def runner(height: int) -> Image.Image:
    """The running figure at `height` px (drawn at 2x), facing right."""
    hh = height * SS
    if runner_path is not None:
        try:
            im = Image.open(runner_path).convert("RGBA")
            box = im.getbbox()
            if box:
                im = im.crop(box)
            return im.resize((max(1, round(im.width * hh / im.height)), hh), Image.LANCZOS)
        except OSError:
            pass
    return _default_runner(hh)


def _default_runner(hh: int) -> Image.Image:
    """Built-in figure: a spiky-haired ninja in orange, mid-sprint, headband tails flying.
    Flat colors with a dark outline and a white sticker edge, so it reads on any background."""
    k = hh / 120  # designed in a 100 x 120 box, facing right
    pad = 4 * k
    W, H = round(100 * k + 2 * pad), round(hh + 2 * pad)
    fig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(fig)
    P = lambda *pts: [(x * k + pad, y * k + pad) for x, y in pts]  # noqa: E731

    def limb(pts, width, color):
        pts = P(*pts)
        d.line(pts, fill=color, width=round(width * k), joint="curve")
        r = width * k / 2
        for x, y in pts:
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def dot(x, y, r, color):
        (cx, cy), = P((x, y))
        d.ellipse((cx - r * k, cy - r * k, cx + r * k, cy + r * k), fill=color)

    orange, orange_dk = (255, 140, 38, 255), (224, 104, 24, 255)
    dark, skin, band = (44, 44, 54, 255), (246, 196, 156, 255), VIOLET + (255,)

    limb([(56, 21), (40, 12), (22, 15)], 5, band)                       # headband tails, behind
    limb([(56, 24), (42, 28), (27, 36)], 5, band)
    limb([(60, 41), (45, 50), (31, 47)], 8, orange_dk)                  # back arm
    dot(29, 47, 4.2, skin)
    limb([(48, 66), (37, 85), (19, 90)], 11, orange_dk)                 # back leg
    limb([(19, 90), (10, 92)], 8, dark)                                 # back shoe
    limb([(50, 66), (61, 38)], 17, orange)                              # torso
    limb([(57, 36), (65, 35)], 6, dark)                                 # collar
    limb([(50, 66), (68, 79), (65, 99)], 11, orange)                    # front leg
    limb([(65, 101), (76, 104)], 8, dark)                               # front shoe
    limb([(62, 42), (75, 54), (87, 46)], 8, orange)                     # front arm
    dot(89, 45, 4.2, skin)
    dot(70, 25, 12.5, skin)                                             # head
    hair = [(83, 17), (82, 9), (76, 11), (75, 1), (68, 8), (62, 0), (60, 9), (51, 5), (54, 14),
            (45, 15), (53, 21), (47, 27), (56, 29), (58, 35), (63, 28), (66, 20), (74, 18)]
    d.polygon(P(*hair), fill=dark)                                      # spiky hair
    d.polygon(P((58, 17), (83, 18), (83, 23), (58, 23)), fill=band)     # headband
    dot(77, 26, 1.7, dark)                                              # eye

    # Dark outline, then a white sticker edge around everything.
    a = np.asarray(fig)[..., 3]
    ring = lambda r: cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))  # noqa: E731
    o1, o2 = max(1, round(1.6 * k)), max(2, round(3.6 * k))
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = 255
    out[..., 3] = ring(o2)
    edge = Image.new("RGBA", (W, H), dark[:3] + (0,))
    edge.putalpha(Image.fromarray(ring(o1)))
    img = Image.fromarray(out)
    img.alpha_composite(edge)
    img.alpha_composite(fig)
    return img
