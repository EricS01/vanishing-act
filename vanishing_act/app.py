"""Vanishing Act: hold up a peace sign to vanish from your video call in a smoke poof, again to come back.

Real camera -> hand sign + person detection -> live background fill + smoke -> virtual camera -> Zoom
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .background import BackgroundModel, composite, vanish_mask
from .sign import SignConfig, SignTrigger, analyze_hand, evaluate_sign
from .smoke import SWAP_T, SmokePoof, poof_placement
from . import ui

MODELS = Path(__file__).resolve().parent.parent / "models"
ANALYSIS_W = 640  # detection runs on a downscaled copy for speed
WINDOW = "Vanishing Act"
WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0, usually the built-in camera)")
    ap.add_argument("--input", help="use a video file instead of a camera (for testing)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-vcam", action="store_true", help="do not send to the virtual camera")
    ap.add_argument("--no-preview", action="store_true", help="no preview window")
    ap.add_argument("--track-camera", action="store_true", help="EXPERIMENTAL: follow small camera movements")
    ap.add_argument("--live-bg", action="store_true",
                    help="while vanished, show the live room instead of a still picture of it")
    ap.add_argument("--static-bg", action="store_true", help=argparse.SUPPRESS)  # the default now; kept for old commands
    ap.add_argument("--hold", type=float, default=0.3, help="seconds the sign must be held (default 0.3)")
    ap.add_argument("--dev", action="store_true",
                    help="developer tools: D debug overlay, G lighting correction, S save diagnostics, "
                         "and a recording around each room capture (diagnostics/capture-*.npz)")
    ap.add_argument("--debug", action="store_true", help="developer tools, with the debug overlay on from the start")
    ap.add_argument("--record", help="also save the output video to this .mp4 file")
    ap.add_argument("--max-seconds", type=float, help="stop after this long (for testing)")
    ap.add_argument("--toggle-at", type=float, nargs="*", default=[],
                    help="(testing) force a vanish/appear toggle at these times in seconds")
    return ap.parse_args(argv)


class Detectors:
    """Person segmentation runs in step with each frame; hand tracking runs asynchronously
    (MediaPipe live-stream mode) so it never slows the video down."""

    def __init__(self, sync_hands: bool = False):
        self.sync_hands = sync_hands  # video files: process every frame in order
        self.hands_result = None
        self.hands_ts = -1
        hands_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=(MODELS / "hand_landmarker.task").read_bytes()),
            running_mode=vision.RunningMode.VIDEO if sync_hands else vision.RunningMode.LIVE_STREAM,
            result_callback=None if sync_hands else self._on_hands,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.hands = vision.HandLandmarker.create_from_options(hands_opts)
        seg_opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=(MODELS / "selfie_segmenter.tflite").read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        )
        self.seg = vision.ImageSegmenter.create_from_options(seg_opts)
        self.last_ts = -1
        self.person_small: np.ndarray | None = None

    def _on_hands(self, result, image, ts_ms):
        self.hands_result, self.hands_ts = result, ts_ms

    def latest_hands(self, t: float):
        """Most recent hand landmarks, or [] if the result is too old to trust."""
        if self.hands_result is None or t * 1000 - self.hands_ts > 300:
            return []
        return self.hands_result.hand_landmarks

    def run(self, frame_small_bgr: np.ndarray, t: float) -> np.ndarray:
        """Returns the person probability mask (float32, analysis resolution)."""
        ts = max(int(t * 1000), self.last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self.last_ts = ts
        rgb = cv2.cvtColor(frame_small_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.sync_hands:
            self._on_hands(self.hands.detect_for_video(image, ts), image, ts)
        else:
            self.hands.detect_async(image, ts)
        seg = self.seg.segment_for_video(image, ts)
        person = np.squeeze(seg.confidence_masks[0].numpy_view()).astype(np.float32)
        # Light temporal smoothing to stop the edge from flickering.
        if self.person_small is not None and self.person_small.shape == person.shape:
            person = 0.6 * person + 0.4 * self.person_small
        self.person_small = person
        return person

    def close(self):
        self.hands.close()
        self.seg.close()


CAMERA_HELP = (
    "Check Settings > Privacy & security > Camera: 'Camera access' and 'Let desktop apps access your camera'\n"
    "must be on, and close other apps that use the camera. To try another camera, add --camera 1."
    if WINDOWS else
    "Check System Settings > Privacy & Security > Camera for the app you launched this from (e.g. Terminal)."
)


def _open_camera(index: int, api: int, args):
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        return cap
    if api == getattr(cv2, "CAP_DSHOW", None):
        # Most webcams only give 720p at full frame rate as MJPG over DirectShow.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    return cap


def open_source(args):
    if args.input:
        cap = cv2.VideoCapture(args.input)
    elif MAC:
        cap = _open_camera(args.camera, cv2.CAP_AVFOUNDATION, args)
    elif WINDOWS:
        # DirectShow opens quickly; Media Foundation (OpenCV's default) can take many seconds. Fall back to it.
        cap = _open_camera(args.camera, cv2.CAP_DSHOW, args)
        if not cap.isOpened():
            cap = _open_camera(args.camera, cv2.CAP_MSMF, args)
    else:
        cap = _open_camera(args.camera, cv2.CAP_ANY, args)
    if not cap.isOpened():
        if args.input:
            sys.exit(f"Could not open {args.input}.")
        sys.exit(f"Could not open camera {args.camera}. {CAMERA_HELP}")
    return cap


VCAM_HELP_MAC = (
    "Fixes on macOS:\n"
    "  1. Open OBS once, click 'Start Virtual Camera', approve it in System Settings >\n"
    "     General > Login Items & Extensions > Camera Extensions, then click 'Stop Virtual Camera'\n"
    "     and quit OBS.\n"
    "  2. Make sure OBS's own virtual camera is not running while this app runs.\n"
)
VCAM_HELP_WINDOWS = (
    "Fixes on Windows:\n"
    "  1. Install OBS from https://obsproject.com (it includes the virtual camera).\n"
    "  2. Open OBS once, click 'Start Virtual Camera', then 'Stop Virtual Camera', and quit OBS.\n"
    "  3. Make sure OBS's own virtual camera is not running while this app runs.\n"
)


def open_vcam(w: int, h: int, fps: int):
    import pyvirtualcam

    try:
        cam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR)
    except Exception as e:  # noqa: BLE001 - show the user what went wrong and how to fix it
        sys.exit(
            "Could not start the virtual camera:\n"
            f"  {e}\n\n"
            + (VCAM_HELP_WINDOWS if WINDOWS else VCAM_HELP_MAC)
            + "Or run with --no-vcam to just see the preview."
        )
    print(f"Virtual camera started: {cam.device}  (pick it as your camera in Zoom)")
    return cam


USER_KEYS = (("V", "Vanish"), ("B", "Retake room"), ("F", "Still / live room"), ("M", "Mirror"),
             ("H", "Hide tips"), ("U", "Hide all"), ("Q", "Quit"))
DEV_KEYS = (("D", "Debug"), ("G", "Light fix"), ("S", "Save diag"))


def draw_overlay(img, info: dict, hands_px: list[np.ndarray], debug: bool, toasts: ui.Toasts | None = None,
                 t: float = 0.0):
    """Preview-only overlay. img is already mirrored when info['mirror'] is set."""
    h, w = img.shape[:2]
    s = round(h / 720, 2)
    m = round(20 * s)
    mirror = info["mirror"]

    def draw_toast(top):
        if toasts is not None and toasts.text and toasts.opacity(t) > 0:
            tp = ui.toast(toasts.text, s)
            ui.blend(img, tp, (w - tp.shape[1]) // 2, top, toasts.opacity(t))

    if not info.get("hud", True):  # everything hidden: only a brief message, e.g. how to bring it back
        draw_toast(m)
        return

    def fx(x):
        return w - 1 - x if mirror else x

    if debug:
        for pts in hands_px:
            for a, b in HAND_EDGES:
                cv2.line(img, (int(fx(pts[a][0])), int(pts[a][1])), (int(fx(pts[b][0])), int(pts[b][1])),
                         (255, 255, 255), 2, cv2.LINE_AA)
            for i in (8, 12):
                cv2.circle(img, (int(fx(pts[i][0])), int(pts[i][1])), 6, (222, 82, 175), -1, cv2.LINE_AA)

    chip = ui.status_chip(info["vanished"], info["static_bg"], s)
    ui.blend(img, chip, m, m)
    note = ui.preview_note(s)
    ui.blend(img, note, w - m - note.shape[1], m + (chip.shape[0] - note.shape[0]) // 2)

    if debug:
        lines = [f"hands {info['sign'].hands}   score {info['sign'].score:.2f}   {info['fps']:.0f} fps"]
        d = info["sign"].details
        if d:
            lines.append(f"fingers out {d['extended']:.2f}{'' if d['extended_ok'] else '  ×'}    "
                         f"others curled {d['curled']:.2f}{'' if d['curled_ok'] else '  ×'}")
            lines.append(f"V spread {d['spread']:.0f}°{'' if d['spread_ok'] else '  ×'}    "
                         f"lean {d['tilt']:.0f}°{'' if d['upright_ok'] else '  ×'}")
        ui.blend(img, ui.text_panel(lines, s), m, m + chip.shape[0] + round(12 * s))

    if not info["bg_ready"]:
        card = ui.setup_card(int(info["coverage"] * 100), s)
        ui.blend(img, card, (w - card.shape[1]) // 2, (h - card.shape[0]) // 2)

    bottom = h - m
    if info.get("show_hints", True):
        hints = ui.key_hints(USER_KEYS + (DEV_KEYS if info.get("dev") else ()), s)
    else:
        hints = ui.key_hints((("H", "Show tips"),), s)
    if hints.shape[1] > w - 2 * m:  # narrow window: just the essentials
        hints = ui.key_hints((("V", "Vanish"), ("H", "Hide tips"), ("Q", "Quit")), s)
    ui.blend(img, hints, (w - hints.shape[1]) // 2, bottom - hints.shape[0])
    bottom -= hints.shape[0] + round(14 * s)

    p = info["hold_progress"]
    if p > 0:
        pill = ui.hold_pill(info["vanished"], int(min(p, 1.0) * 100), s)
        ui.blend(img, pill, (w - pill.shape[1]) // 2, bottom - pill.shape[0])
    elif info.get("guide") and info.get("show_hints", True):
        # Until the first vanish: capture the empty room first, then make the sign.
        guide = ui.getting_started(info["bg_ready"], s)
        if guide.shape[1] <= w - 2 * m:
            ui.blend(img, guide, (w - guide.shape[1]) // 2, bottom - guide.shape[0])

    draw_toast(m + chip.shape[0] + round(14 * s))


class CaptureRecorder:
    """--dev: saves the frames around each first room capture (before and after), so an early or
    wrong capture can be looked at frame by frame. Written to diagnostics/capture-<time>.npz."""

    BEFORE, AFTER = 60, 90

    def __init__(self):
        self.buf: list[tuple] = []
        self.after = -1

    def add(self, frame, person, n_hands: int, bgm: BackgroundModel, t: float) -> None:
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        p = cv2.resize(person, (320, 180), interpolation=cv2.INTER_AREA)
        self.buf.append((small, (p * 255).astype(np.uint8), n_hands, bgm.n_captures, bgm.has_ref, t))
        if bgm.just_captured and self.after < 0:
            self.after = self.AFTER
            self.ref = bgm.ref.copy()
        elif self.after < 0:
            self.buf = self.buf[-self.BEFORE:]
        if self.after >= 0:
            self.after -= 1
            if self.after < 0:
                self._write()

    def _write(self) -> None:
        d = Path(__file__).resolve().parent.parent / "diagnostics"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"capture-{time.strftime('%Y%m%d-%H%M%S')}.npz"
        frames, persons, hands, caps, has_ref, ts = zip(*self.buf)
        np.savez_compressed(path, frames=np.array(frames), persons=np.array(persons), hands=np.array(hands),
                            captures=np.array(caps), has_ref=np.array(has_ref), t=np.array(ts),
                            ref=np.clip(self.ref, 0, 255).astype(np.uint8))
        print("Saved capture recording to", path)
        self.buf = []


def save_diagnostics(frame, out, person, bgm: BackgroundModel, vmask: np.ndarray, hands_px=()) -> Path:
    """Dump what the vanish fill is built from, plus brightness numbers, for troubleshooting."""
    d = Path(__file__).resolve().parent.parent / "diagnostics" / time.strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    est = bgm.fill(frame, vmask)
    res_big = cv2.resize(bgm.residual, (bgm.w, bgm.h), interpolation=cv2.INTER_LINEAR)
    imgs = {
        "1_camera": frame, "2_output": out,
        "3_snapshot": bgm.ref, "4_live_bg": bgm.bg, "5_fill_estimate": est,
        "6_person_mask": person * 255, "7_vanish_mask": vmask * 255, "8_fresh": bgm.fresh * 255,
        "9_correction_x128": np.clip(res_big * 128, 0, 255),
    }
    for name, img in imgs.items():
        cv2.imwrite(str(d / f"{name}.png"), np.clip(img, 0, 255).astype(np.uint8))
    np.save(d / "hands.npy", np.array(hands_px, np.float32).reshape(-1, 21, 2))  # landmarks in pixels, for replays

    # Brightness just inside vs just outside the filled area (a mismatch here = visible "shadow").
    inside = (vmask > 0.95)
    ring = (cv2.dilate((vmask > 0.05).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & (vmask < 0.05)
    lines = []
    def stat(label, img, m):
        if m.any():
            v = img[m].reshape(-1, 3).mean(0)
            lines.append(f"{label:38s} B {v[0]:6.1f}  G {v[1]:6.1f}  R {v[2]:6.1f}")
    stat("live camera, ring around you", frame.astype(np.float32), ring)
    stat("snapshot, same ring", bgm.ref, ring)
    stat("fill estimate, ring", est, ring)
    stat("snapshot, behind you", bgm.ref, inside)
    stat("fill estimate, behind you", est, inside)
    g = bgm.residual.reshape(-1, 3)
    gains = np.exp(bgm.log_gain)
    lines.append(f"exposure curve: gamma {bgm.gamma:.2f}  gain B {gains[0]:.2f} G {gains[1]:.2f} R {gains[2]:.2f}"
                 f"   (snapshot 128 -> {bgm.curve[128].round().astype(int).tolist()})")
    lines.append(f"edge correction min/mean/max  {g.min():.2f} / {g.mean():.2f} / {g.max():.2f}   use_gain={bgm.use_gain}")
    lines.append(f"fresh mean behind you {bgm.fresh[inside].mean() if inside.any() else float('nan'):.2f}")
    lines.append(f"hands now {len(hands_px)}; snapshot re-synced around hands so far: {bgm.hands_synced} px (1/4 res)")
    (d / "stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return d


def main(argv=None):
    args = parse_args(argv)
    cap = open_source(args)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera opened but returned no frames. If you were just asked for camera access, allow it and run "
                 f"again. Otherwise: {CAMERA_HELP}")
    H, W = frame.shape[:2]
    fps_src = cap.get(cv2.CAP_PROP_FPS) or args.fps
    fps_out = int(round(min(max(fps_src, 10), 60)))
    print(f"Input: {W}x{H} @ {fps_src:.0f} fps")

    small_w = ANALYSIS_W
    small_h = int(round(H * small_w / W))
    det = Detectors(sync_hands=bool(args.input))
    bgm = BackgroundModel(W, H, track_camera=args.track_camera)
    trigger = SignTrigger(hold_s=args.hold)
    sign_cfg = SignConfig()
    vcam = None if args.no_vcam else open_vcam(W, H, fps_out)
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))

    vanished = False
    poof: SmokePoof | None = None
    poof_start = 0.0
    swapped = True
    dev = args.dev or args.debug
    debug = args.debug
    mirror = True
    show_hints = True
    hud = True
    guide = True  # the getting-started guide, until the first vanish
    toasts = ui.Toasts()
    recorder = CaptureRecorder() if dev else None
    static_bg = not args.live_bg
    still: np.ndarray | None = None  # static mode: the picture Zoom sees while vanished, frozen at the vanish
    toggles = sorted(args.toggle_at)
    fps_ema = float(fps_out)
    t_start = time.monotonic()
    frame_idx = 0
    last_tick = time.monotonic()

    print("Running. Hold up a peace sign (index and middle fingers in a V) to vanish/appear.")
    try:
        while True:
            if frame_idx > 0:
                ok, frame = cap.read()
                if not ok:
                    break
            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H))
            # For video files use the file's own clock so timing matches the footage.
            t = frame_idx / fps_out if args.input else time.monotonic() - t_start
            frame_idx += 1
            if args.max_seconds and t > args.max_seconds:
                break

            small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
            person_small = det.run(small, t)
            person = cv2.resize(person_small, (W, H), interpolation=cv2.INTER_LINEAR)

            shapes, hands_px = [], []
            for lms in det.latest_hands(t):
                shapes.append(analyze_hand(lms, W, H))
                hands_px.append(np.array([[lm.x * W, lm.y * H] for lm in lms]))
            sign = evaluate_sign(shapes, sign_cfg)

            # Raised hands re-sync the snapshot around them (like B, just there), automatically.
            bgm.update(frame, person, t, hands=hands_px)
            if recorder is not None:
                recorder.add(frame, person, len(hands_px), bgm, t)
            if bgm.just_captured:
                print("Background captured.")
                toasts.show("Got your empty room. You're ready to vanish", t)

            fire = trigger.update(sign.ok, t)
            while toggles and t >= toggles[0]:
                toggles.pop(0)
                fire = True
            if fire and poof is None:
                center, size = poof_placement(person, W, H)
                poof = SmokePoof(center, size, W, H)
                poof_start, swapped = t, False
                print("Poof!", "appearing" if vanished else "vanishing")

            if poof is not None and not swapped and t - poof_start >= SWAP_T:
                vanished, swapped = not vanished, True
                guide = False
                still = None

            out = frame
            if vanished and still is not None:
                out = still
            elif vanished:
                vmask = vanish_mask(person, W, hands_px)
                out = composite(frame, bgm.fill(frame, vmask), vmask)
                if static_bg:
                    # Freeze the first vanished frame (it's under the smoke, so the switch is invisible).
                    still = out
            if poof is not None:
                out = poof.render(out, t - poof_start)
                if poof.done(t - poof_start):
                    poof = None

            if vcam is not None:
                vcam.send(out)
            if writer is not None:
                writer.write(out)

            now = time.monotonic()
            fps_ema = 0.9 * fps_ema + 0.1 / max(now - last_tick, 1e-3)
            last_tick = now

            if not args.no_preview:
                view = cv2.flip(out, 1) if mirror else out.copy()
                draw_overlay(view, {
                    "mirror": mirror, "vanished": vanished, "bg_ready": bgm.has_ref, "coverage": bgm.coverage,
                    "static_bg": static_bg, "sign": sign, "fps": fps_ema, "hold_progress": trigger.progress(t),
                    "show_hints": show_hints, "dev": dev, "hud": hud, "guide": guide,
                }, hands_px, debug, toasts, t)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                # On Windows, closing the window with its X would otherwise just reopen it on the next frame.
                if WINDOWS and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("v") and poof is None:
                    toggles.insert(0, t)
                elif key == ord("b"):
                    bgm.reset()
                    if recorder is not None:
                        recorder.after = -1
                    print("Background reset: step out of frame for a moment to re-capture it.")
                    toasts.show("Retaking your room: step out of view for a second", t)
                elif key == ord("f"):
                    static_bg, still = not static_bg, None
                    print("Background while vanished:", "static (still picture)" if static_bg else "live")
                    toasts.show("Still room while you're vanished" if static_bg else "Live room while you're vanished", t)
                elif key == ord("m"):
                    mirror = not mirror
                    toasts.show("Preview mirrored" if mirror else "Preview not mirrored", t)
                elif key == ord("h"):
                    show_hints = not show_hints
                elif key == ord("u"):
                    hud = not hud
                    toasts.show("Labels hidden. Press U to show them" if not hud else "Labels shown", t)
                elif dev and key == ord("d"):
                    debug = not debug
                elif dev and key == ord("g"):
                    bgm.use_gain = not bgm.use_gain
                    print("Lighting correction", "ON" if bgm.use_gain else "OFF")
                    toasts.show(f"Lighting correction {'on' if bgm.use_gain else 'off'}", t)
                elif dev and key == ord("s"):
                    vm = vanish_mask(person, W, hands_px)
                    print("Saved diagnostics to", save_diagnostics(frame, out, person, bgm, vm, hands_px))
                    toasts.show("Diagnostics saved", t)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        det.close()
        if vcam is not None:
            vcam.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    main()
