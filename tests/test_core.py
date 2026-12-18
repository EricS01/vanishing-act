"""Offline tests with synthetic data. Run: .venv/bin/python tests/test_core.py"""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vanishing_act.background import BackgroundModel, composite, vanish_mask  # noqa: E402
from vanishing_act.sign import SignTrigger, analyze_hand, evaluate_sign  # noqa: E402

W, H = 1280, 720


def make_hand(wrist, u, size=100.0, curl_ring=True, curl_index=False, v_deg=30.0):
    """Synthetic 21-point hand pointing along u: index+middle out, spread v_deg apart, ring+pinky curled."""
    u = np.array(u, float) / np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    w = np.array(wrist, float)
    pts = [np.r_[w, 0.0]]
    # Thumb, tucked across the palm.
    for k in range(1, 5):
        pts.append(np.r_[w + size * (0.3 * k * 0.5 * u + 0.35 * v), -0.05 * size])
    half = np.radians(v_deg / 2)
    for spread, curled, turn in ((0.3, curl_index, half), (0.1, curl_index, -half),
                                 (-0.1, curl_ring, 0.0), (-0.3, curl_ring, 0.0)):
        mcp = w + size * (1.0 * u + spread * v)
        d = np.cos(turn) * u + np.sin(turn) * v   # index leans one way, middle the other: a V
        if curled:
            pip = mcp + size * 0.35 * d
            dip = pip + size * (-0.08 * d)
            tip = dip + size * (-0.3 * d)
            z = [0.0, 0.0, -0.25 * size, -0.2 * size]
        else:
            pip, dip, tip = mcp + size * 0.45 * d, mcp + size * 0.75 * d, mcp + size * 1.0 * d
            z = [0.0, 0.0, 0.0, 0.0]
        for p, zz in zip((mcp, pip, dip, tip), z):
            pts.append(np.r_[p, zz])
    return [SimpleNamespace(x=p[0] / W, y=p[1] / H, z=p[2] / W) for p in pts]


def shapes(*hands):
    return [analyze_hand(h, W, H) for h in hands]


def test_sign():
    peace = make_hand((640, 560), (0, -1))
    r = evaluate_sign(shapes(peace))
    assert r.ok, r.details
    # Leaning a little, either way, still counts.
    assert evaluate_sign(shapes(make_hand((640, 560), (0.5, -1)))).ok
    assert evaluate_sign(shapes(make_hand((640, 560), (-0.5, -1)))).ok
    # Two fingers held together (no V): no.
    r = evaluate_sign(shapes(make_hand((640, 560), (0, -1), v_deg=0)))
    assert not r.ok and not r.details["spread_ok"], r.details
    # Pointing sideways or down: no.
    r = evaluate_sign(shapes(make_hand((640, 560), (1, 0))))
    assert not r.ok and not r.details["upright_ok"], r.details
    assert not evaluate_sign(shapes(make_hand((640, 300), (0, 1)))).ok
    # Open hand (ring and pinky out too): no.
    r = evaluate_sign(shapes(make_hand((640, 560), (0, -1), curl_ring=False)))
    assert not r.ok and not r.details["curled_ok"], r.details
    # Fist: no.
    r = evaluate_sign(shapes(make_hand((640, 560), (0, -1), curl_index=True)))
    assert not r.ok and not r.details["extended_ok"], r.details
    # Either hand works: an open hand next to a peace sign still counts.
    assert evaluate_sign(shapes(make_hand((400, 560), (0, -1), curl_ring=False), peace)).ok
    # No hands: no.
    assert not evaluate_sign([]).ok
    print("sign detection ok")


def test_trigger():
    tr = SignTrigger(hold_s=0.35, release_s=0.4, cooldown_s=1.2)
    fires = []
    t = 0.0
    dt = 1 / 30

    def run(detected, seconds, dropout_every=0):
        nonlocal t
        n = int(seconds / dt)
        for i in range(n):
            d = detected and not (dropout_every and i % dropout_every == 0)
            if tr.update(d, t):
                fires.append(round(t, 2))
            t += dt

    run(True, 0.2)
    assert fires == [], "fired too early"
    run(True, 3.0, dropout_every=7)  # keep holding with flickery detection
    assert len(fires) == 1, fires
    run(False, 1.5)
    run(True, 0.6)
    assert len(fires) == 2, fires
    run(False, 0.1)                   # too short a release, then sign again
    run(True, 0.6)
    assert len(fires) == 2, fires
    print("trigger logic ok:", fires)


def room(gain=1.0):
    img = (np.linspace(90, 200, W)[None, :, None] * np.array([0.8, 0.9, 1.0]) * np.ones((H, 1, 1)))
    cv2.rectangle(img, (100, 150), (400, 190), (40, 70, 120), -1)
    cv2.circle(img, (640, 300), 60, (30, 140, 60), -1)     # something that will be behind the person
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def person_mask(cx=640):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (cx, 300), (120, 150), 0, 0, 360, 1.0, -1)
    cv2.rectangle(m, (cx - 260, 430), (cx + 260, H), 1.0, -1)
    return m


def with_person(img, m):
    out = img.copy()
    out[m > 0.5] = (60, 50, 45)
    return out


def test_background():
    bgm = BackgroundModel(W, H)
    t = 0.0
    # Empty room for a second: snapshot captured automatically.
    for _ in range(30):
        bgm.update(room(), np.zeros((H, W), np.float32), t)
        t += 1 / 30
    assert bgm.has_ref
    # Person sits down; then the lights get 30% brighter.
    m = person_mask()
    for i in range(150):
        g = 1.0 if i < 30 else 1.3
        bgm.update(with_person(room(g), m), m, t)
        t += 1 / 30
    est = bgm.estimate()
    truth = room(1.3).astype(np.float32)
    behind = m > 0.5
    err_behind = np.abs(est - truth)[behind].mean()
    no_gain_err = np.abs(room(1.0).astype(np.float32) - truth)[behind].mean()
    print(f"behind-person error {err_behind:.1f} (would be {no_gain_err:.1f} without lighting correction)")
    assert err_behind < no_gain_err * 0.35
    out = composite(with_person(room(1.3), m), est, vanish_mask(m, W))
    full_err = np.abs(out.astype(np.float32) - truth).mean()
    assert full_err < 4, full_err
    print(f"vanish composite mean error {full_err:.2f}")


def with_halo(img, m, boost=0.18, reach=90.0):
    """Like a webcam's local tone mapping: the room right around you is brightened."""
    outside = (m < 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    gain = 1.0 + boost * np.exp(-dist / reach)
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def test_no_outline_from_tone_mapping():
    """Sitting in front of a tone-mapping camera must not leave a you-shaped seam in the fill."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    for _ in range(30):
        bgm.update(room(), np.zeros((H, W), np.float32), t)
        t += 1 / 30
    m = person_mask()
    for _ in range(300):  # 10 s: the snapshot clean-up passes over the whole image 10 times
        bgm.update(with_person(with_halo(room(), m), m), m, t)
        t += 1 / 30
    vm = vanish_mask(m, W)
    frame = with_person(with_halo(room(), m), m)
    out = composite(frame, bgm.fill(frame, vm), vm).astype(np.float32)
    ratio = ((out + 1) / (room().astype(np.float32) + 1)).mean(2)
    k = np.ones((11, 11), np.uint8)
    inner = (vm > 0.95) & (cv2.erode((vm > 0.95).astype(np.uint8), k) == 0)    # just inside the fill
    ring = (vm < 0.05) & (cv2.dilate((vm > 0.05).astype(np.uint8), k) > 0)     # just outside it
    step = abs(float(ratio[ring].mean() - ratio[inner].mean()))
    drift = float(np.abs(bgm.ref - room().astype(np.float32))[ring].mean())
    print(f"edge brightness step {step * 100:.1f}% (was ~11%), snapshot drift around you {drift:.1f}")
    assert drift < 1.5, drift
    assert step < 0.015, step


def camera_tone(img, a):
    """A real camera's exposure change: not a power law, and white balance moves too."""
    x = img.astype(np.float32) / 255
    k = 0.3 + 2.2 * a                                  # tone curve bends more as exposure rises
    y = (1 - np.exp(-k * x)) / (1 - np.exp(-k))
    y = y * np.array([1.0 - 0.06 * a, 1.0, 1.0 + 0.04 * a], np.float32)   # white balance shifts
    return np.clip(y * 255, 0, 255).astype(np.uint8)


def test_snapshot_stays_clean_while_walking_in():
    """Walking in (trails in the live view) while auto-exposure ramps must not smear the snapshot."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    for _ in range(30):
        bgm.update(room(), np.zeros((H, W), np.float32), t)
        t += 1 / 30
    steps = 60
    for i in range(steps + 240):   # 2 s walking in from the right, then 8 s sitting
        k = min(i, steps) / steps
        m = person_mask(int(1500 - 860 * k))
        a = min(1.0, i / 45)   # auto-exposure ramps over 1.5 s as a dark shirt fills the frame
        bgm.update(with_person(with_halo(camera_tone(room(), a), m), m), m, t)
        t += 1 / 30
    err = np.abs(bgm.ref - room().astype(np.float32)).max(2)
    far = cv2.dilate((person_mask() > 0.5).astype(np.uint8), np.ones((121, 121), np.uint8)) == 0
    band_err = max(float(err[y:y + 24][far[y:y + 24]].mean()) for y in range(0, H, 24) if far[y:y + 24].any())
    print(f"snapshot after walking in: worst row band off by {band_err:.1f}")
    assert band_err < 3, band_err


def test_no_capture_while_something_moves():
    """Coming back in: the first blurry frames of an arm at the edge, before the person detector
    sees it, must not end up in the snapshot."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    empty = np.zeros((H, W), np.float32)
    for _ in range(45):   # empty room for 1.5 s: captured
        bgm.update(room(), empty, t)
        t += 1 / 30
    for i in range(6):    # arm swings in at the left edge, not detected as a person yet
        img = room()
        cv2.ellipse(img, (-40 + 15 * i, 450), (80, 220), 10, 0, 360, (40, 35, 30), -1)
        bgm.update(img, empty, t)
        t += 1 / 30
    m = person_mask()
    for _ in range(3):    # now the person is detected
        bgm.update(with_person(room(), m), m, t)
        t += 1 / 30
    err = float(np.abs(bgm.ref - room().astype(np.float32))[:, :160].mean())
    print(f"snapshot at the edge after coming back in: off by {err:.1f}")
    assert err < 1, err


def test_cleans_arm_with_real_camera():
    """Arm in the snapshot is cleaned even with uneven lighting, a tone curve and sensor noise."""
    bgm = BackgroundModel(W, H)
    rng = np.random.default_rng(1)
    dirty = room()
    cv2.ellipse(dirty, (40, 450), (80, 220), 10, 0, 360, (40, 35, 30), -1)
    bgm._capture(dirty.astype(np.float32))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 1.0 + 0.12 * np.exp(-((xx - 200) ** 2 + (yy - 200) ** 2) / (2 * 300.0 ** 2))  # a lamp on the left
    m = person_mask()
    t = 0.0
    for _ in range(240):  # 8 s sitting
        img = np.clip(room().astype(np.float32) * light[..., None] * rng.normal(1, 0.004), 0, 255)
        img = camera_tone(img.astype(np.uint8), 0.6).astype(np.float32) + rng.normal(0, 2.5, (H, W, 3))
        img = with_person(np.clip(img, 0, 255).astype(np.uint8), m)
        bgm.update(img, m, t)
        t += 1 / 30
    err = np.abs(bgm.ref - room().astype(np.float32)).max(2)
    arm = err[250:650, 0:110].mean()
    far = cv2.dilate((m > 0.5).astype(np.uint8), np.ones((241, 241), np.uint8)) == 0
    far[200:700, 0:160] = False
    rest = max(float(err[y:y + 24][far[y:y + 24]].mean()) for y in range(0, H, 24) if far[y:y + 24].any())
    print(f"arm area left in snapshot {arm:.1f}, worst row band elsewhere {rest:.1f}")
    assert arm < 8, arm
    assert rest < 3, rest


def test_snapshot_cleans_real_changes():
    """Something wrong in the snapshot (an arm, a moved chair) is still cleaned once it is in view."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    dirty = room()
    cv2.rectangle(dirty, (900, 250), (1100, 450), (50, 60, 70), -1)
    bgm._capture(dirty.astype(np.float32))
    for _ in range(120):
        bgm.update(room(), np.zeros((H, W), np.float32) + (np.arange(W)[None, :] < 50) * 1.0, t)
        t += 1 / 30
    err = float(np.abs(bgm.ref - room().astype(np.float32))[250:450, 900:1100].mean())
    print(f"leftover in cleaned snapshot area {err:.1f}")
    assert err < 4, err


def test_raised_hand_resyncs_snapshot():
    """Vanished, a hand goes up over a spot where the snapshot is wrong (an arm left in it, never
    cleaned because auto-exposure keeps moving). The fill around and behind the hand must match the
    room, including after the exposure shift the raised hand causes. A fingertip the person
    detector misses must vanish too (the hand landmarks cover it) and never end up in the snapshot."""
    dirty = room()
    cv2.ellipse(dirty, (60, 400), (90, 260), 10, 0, 360, (40, 35, 30), -1)   # arm left in the snapshot
    body = person_mask()
    hand_m = np.zeros((H, W), np.float32)
    cv2.ellipse(hand_m, (190, 330), (110, 150), 0, 0, 360, 1.0, -1)
    cv2.rectangle(hand_m, (140, 460), (240, H), 1.0, -1)                      # forearm
    hand_up = np.maximum(body, hand_m)
    finger = ((178, 40), (202, 175))     # a fingertip the person detector misses (in frame, not in the mask)
    ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    landmarks = np.c_[190 + 110 * np.cos(ang), 330 + 150 * np.sin(ang)]
    landmarks = np.vstack([landmarks, [[190, 40]]])          # the fingertip's landmark: 21 points

    def gain(t, up):
        return (1.0 + 0.04 * np.sin(2 * np.pi * t / 1.3)) * (1.08 if up else 1.0)   # AE never quite still

    def frame_at(t, up, rng):
        img = room().astype(np.float32) * gain(t, up) + rng.normal(0, 2.0, (H, W, 3))
        img = np.clip(img, 0, 255).astype(np.uint8)
        img[(hand_up if up else body) > 0.5] = (60, 50, 45)
        if up:
            img[(hand_m > 0.5)] = (100, 130, 180)                                    # skin
            cv2.rectangle(img, finger[0], finger[1], (100, 130, 180), -1)
        return img

    results = {}
    for use_hands in (False, True):
        bgm = BackgroundModel(W, H)
        bgm._capture(dirty.astype(np.float32))
        rng = np.random.default_rng(3)
        t = 0.0
        for i in range(150):            # 3 s hands down, then 2 s with the hand up
            up = i >= 90
            bgm.update(frame_at(t, up, rng), hand_up if up else body, t,
                       hands=[landmarks] if (up and use_hands) else None)
            t += 1 / 30
        frame = frame_at(t, True, rng)
        vm = vanish_mask(hand_up, W, [landmarks] if use_hands else None)
        out = composite(frame, bgm.fill(frame, vm), vm).astype(np.float32)
        truth = np.clip(room().astype(np.float32) * gain(t, True), 0, 255)
        e = np.abs(out - truth).mean(2)
        area = (vanish_mask(hand_up, W) > 0.5)
        area[:, 420:] = False           # the hand and the room around it
        tip_shows = float(e[finger[0][1]:finger[1][1], finger[0][0]:finger[1][0]].mean())
        results[use_hands] = (float(e[area].mean()), tip_shows, bgm)
    err_before, tip_shows_before, bgm_before = results[False]
    err, tip_shows, bgm = results[True]
    left_arm = float(np.abs(bgm_before.ref - room().astype(np.float32))[250:600, 0:120].mean())
    tip = float(np.abs(bgm.ref - room().astype(np.float32))[45:150, 180:200].mean())
    far = float(np.abs(bgm.ref - bgm_before.ref)[:, 640:].max())
    print(f"raised hand: fill error around/behind it {err:.1f} (without re-sync {err_before:.1f}, arm left in "
          f"snapshot {left_arm:.0f}); missed fingertip in output {tip_shows:.1f} (was {tip_shows_before:.0f}), "
          f"in snapshot {tip:.1f}; change away from hand {far:.2f}")
    assert left_arm > 30, "test setup: the global clean-up should not have removed the arm"
    assert err < 6, err
    assert err < err_before * 0.35, (err, err_before)
    assert tip_shows_before > 30, "test setup: the fingertip should show without the hand landmarks"
    assert tip_shows < 6, tip_shows
    assert tip < 6, tip
    assert far < 0.5, far


def test_no_capture_from_camera_startup():
    """Cameras often send black frames while starting: nobody is detected there, but that is no room."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    black = np.zeros((H, W, 3), np.uint8)
    for _ in range(3):
        bgm.update(black, np.zeros((H, W), np.float32), t)
        t += 1 / 30
    m = person_mask()
    for _ in range(60):  # then 2 s of someone sitting there
        bgm.update(with_person(room(), m), m, t)
        t += 1 / 30
    assert not bgm.has_ref, "captured a room while someone was sitting in it"
    for _ in range(30):  # they step out: now the real room is captured
        bgm.update(room(), np.zeros((H, W), np.float32), t)
        t += 1 / 30
    assert bgm.has_ref
    err = np.abs(bgm.ref - room().astype(np.float32))[m > 0.5].mean()
    assert err < 2, err


def test_no_capture_while_walking_out():
    """Walking out sweeps across the room, so every spot gets seen while part of you is still at the
    frame edge, where the detector is only faintly sure. That must not count as the empty room: in
    the real recording this captured a body part, and the person came straight back in."""
    bgm = BackgroundModel(W, H)
    t = 0.0

    def step(cx, faint_edge=0):
        nonlocal t
        m = person_mask(cx)
        det = m.copy()
        if faint_edge:                     # right at the edge the detector is barely sure (below the
            det[:, :faint_edge] *= 0.12    # level where learning stops, so the body gets learned)
        bgm.update(with_person(room(), m), det, t)
        t += 1 / 30

    def dirty():
        err = np.abs(bgm.ref - room().astype(np.float32)).max(2)
        return float((err > 30).mean())

    for _ in range(30):                    # sitting on the left, over the bottom-left corner
        step(200)
    for cx in range(200, -40, -20):        # walking out to the left...
        step(cx, faint_edge=120 if cx < 120 else 0)
    for _ in range(12):                    # ...pausing half out at the edge (0.4 s)...
        step(-40, faint_edge=240)
    for cx in range(-40, 680, 40):         # ...and straight back in
        step(cx)
    assert not bgm.has_ref or dirty() < 0.001, f"captured part of the person: {dirty():.3f} of the room wrong"
    for _ in range(45):                    # now really out for 1.5 s
        bgm.update(room(), np.zeros((H, W), np.float32), t)
        t += 1 / 30
    assert bgm.has_ref and dirty() < 0.001, dirty()


def test_background_by_moving():
    """No empty frame ever: shifting left and right still completes the background."""
    bgm = BackgroundModel(W, H)
    t = 0.0
    sweep = list(range(300, 1000, 20)) + list(range(1000, 300, -20))
    for i in range(len(sweep) * 3):        # up to ~7 s of shifting side to side
        m = person_mask(sweep[i % len(sweep)])
        bgm.update(with_person(room(), m), m, t)
        t += 1 / 30
        if bgm.has_ref:
            break
    print(f"coverage after moving: {bgm.coverage:.3f}, snapshot after {t:.1f} s: {bgm.has_ref}")
    assert bgm.has_ref
    est = bgm.estimate()
    m = person_mask(640)
    err = np.abs(est - room().astype(np.float32))[m > 0.5].mean()
    assert err < 6, err


def test_camera_tracking():
    bgm = BackgroundModel(W, H, track_camera=True)
    big = cv2.resize(room(), (W + 80, H + 80))
    rng = np.random.default_rng(0)
    big = np.clip(big.astype(np.int16) + rng.integers(-25, 25, big.shape[:2] + (1,), dtype=np.int16), 0, 255).astype(np.uint8)
    big = cv2.GaussianBlur(big, (5, 5), 0)  # texture so there is something to track
    view = lambda dx: big[40:40 + H, 40 + dx:40 + dx + W].copy()
    t = 0.0
    empty = np.zeros((H, W), np.float32)
    for _ in range(25):
        bgm.update(view(0), empty, t)
        t += 1 / 30
    m = person_mask()
    for dx in range(0, 25, 2):          # camera pans while the person sits there
        bgm.update(with_person(view(dx), m), m, t)
        t += 1 / 30
    est = bgm.estimate()
    truth = view(24).astype(np.float32)
    behind = (m > 0.5)
    behind[:, :40] = False
    err = np.abs(est - truth)[behind].mean()
    print(f"after a 24px pan, behind-person error {err:.1f}")
    assert err < 12, err


if __name__ == "__main__":
    test_sign()
    test_trigger()
    test_background()
    test_no_outline_from_tone_mapping()
    test_snapshot_stays_clean_while_walking_in()
    test_snapshot_cleans_real_changes()
    test_no_capture_while_something_moves()
    test_cleans_arm_with_real_camera()
    test_raised_hand_resyncs_snapshot()
    test_no_capture_from_camera_startup()
    test_no_capture_while_walking_out()
    test_background_by_moving()
    test_camera_tracking()
    print("ALL OK")
