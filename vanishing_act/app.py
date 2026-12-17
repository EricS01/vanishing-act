"""Vanishing Act: make the cross sign to vanish from your video call in a smoke poof, make it again to come back.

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

MODELS = Path(__file__).resolve().parent.parent / "models"
ANALYSIS_W = 640  # detection runs on a downscaled copy for speed
WINDOW = "Vanishing Act (preview - Zoom does not see this overlay)"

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
    ap.add_argument("--static-bg", action="store_true",
                    help="while vanished, show a still picture of the empty room instead of the live room")
    ap.add_argument("--hold", type=float, default=0.35, help="seconds the sign must be held (default 0.35)")
    ap.add_argument("--debug", action="store_true", help="start with the debug overlay on")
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
            base_options=BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO if sync_hands else vision.RunningMode.LIVE_STREAM,
            result_callback=None if sync_hands else self._on_hands,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.hands = vision.HandLandmarker.create_from_options(hands_opts)
        seg_opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODELS / "selfie_segmenter.tflite")),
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


def open_source(args):
    if args.input:
        cap = cv2.VideoCapture(args.input)
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        src = args.input or f"camera {args.camera}"
        sys.exit(f"Could not open {src}. On macOS, check System Settings > Privacy & Security > Camera "
                 f"for the app you launched this from (e.g. Terminal).")
    return cap


def open_vcam(w: int, h: int, fps: int):
    import pyvirtualcam

    try:
        cam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR)
    except Exception as e:  # noqa: BLE001 - show the user what went wrong and how to fix it
        sys.exit(
            "Could not start the virtual camera:\n"
            f"  {e}\n\n"
            "Fixes on macOS:\n"
            "  1. Open OBS once, click 'Start Virtual Camera', approve it in System Settings >\n"
            "     General > Login Items & Extensions > Camera Extensions, then click 'Stop Virtual Camera'\n"
            "     and quit OBS.\n"
            "  2. Make sure OBS's own virtual camera is not running while this app runs.\n"
            "Or run with --no-vcam to just see the preview."
        )
    print(f"Virtual camera started: {cam.device}  (pick it as your camera in Zoom)")
    return cam


def draw_overlay(img, info: dict, hands_px: list[np.ndarray], debug: bool):
    """Preview-only overlay. img is already mirrored when info['mirror'] is set."""
    h, w = img.shape[:2]
    mirror = info["mirror"]

    def fx(x):
        return w - 1 - x if mirror else x

    if debug:
        for pts in hands_px:
            for a, b in HAND_EDGES:
                cv2.line(img, (int(fx(pts[a][0])), int(pts[a][1])), (int(fx(pts[b][0])), int(pts[b][1])), (0, 255, 255), 2)
            for i in (8, 12):
                cv2.circle(img, (int(fx(pts[i][0])), int(pts[i][1])), 6, (0, 140, 255), -1)

    lines = [
        ("VANISHED" if info["vanished"] else "visible", (80, 220, 80) if info["vanished"] else (220, 220, 220)),
        (f"background: {'static (still picture)' if info['static_bg'] else 'live'}", (220, 220, 220)),
    ]
    if not info["bg_ready"]:
        lines.append((f"Background {info['coverage'] * 100:.0f}% - step out of frame for a moment (or shift side to side)",
                      (60, 180, 255)))
    if debug:
        d = info["sign"].details
        lines.append((f"hands {info['sign'].hands}  score {info['sign'].score:.2f}  fps {info['fps']:.0f}", (255, 255, 255)))
        if d:
            lines.append((f"fingers out {d['extended']:.2f}{'' if d['extended_ok'] else ' X'}   "
                          f"others curled {d['curled']:.2f}{'' if d['curled_ok'] else ' X'}", (255, 255, 255)))
            lines.append((f"cross angle {d['angle']:.0f}{'' if d['angle_ok'] else ' X'}   "
                          f"gap {d['gap']:.2f}{'' if d['crossing_ok'] else ' X'}", (255, 255, 255)))
    lines.append(("keys: Q quit  V toggle  F static/live bg  B re-learn bg  D debug  M mirror  G light fix  S save diag", (190, 190, 190)))

    y = 34
    for text, color in lines:
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 30

    # Hold-progress bar while the sign is being held.
    p = info["hold_progress"]
    if p > 0:
        cv2.rectangle(img, (14, h - 30), (14 + int((w - 28) * p), h - 14), (0, 200, 255), -1)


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
        sys.exit("Camera opened but returned no frames. If macOS just asked for camera access, allow it and run again.")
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
    debug = args.debug
    mirror = True
    static_bg = args.static_bg
    still: np.ndarray | None = None  # static mode: the picture Zoom sees while vanished, frozen at the vanish
    toggles = sorted(args.toggle_at)
    fps_ema = float(fps_out)
    t_start = time.monotonic()
    frame_idx = 0
    last_tick = time.monotonic()

    print("Running. Make the cross sign (index+middle fingers of both hands crossed in a +) to vanish/appear.")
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
            if bgm.just_captured:
                print("Background captured.")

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
                }, hands_px, debug)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("v") and poof is None:
                    toggles.insert(0, t)
                elif key == ord("b"):
                    bgm.reset()
                    print("Background reset: step out of frame for a moment to re-capture it.")
                elif key == ord("f"):
                    static_bg, still = not static_bg, None
                    print("Background while vanished:", "static (still picture)" if static_bg else "live")
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("m"):
                    mirror = not mirror
                elif key == ord("g"):
                    bgm.use_gain = not bgm.use_gain
                    print("Lighting correction", "ON" if bgm.use_gain else "OFF")
                elif key == ord("s"):
                    vm = vanish_mask(person, W, hands_px)
                    print("Saved diagnostics to", save_diagnostics(frame, out, person, bgm, vm, hands_px))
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
