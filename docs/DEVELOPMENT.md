# Vanishing Act: technical notes

For people working on the code. The [README](../README.md) covers installing and using the app.

```
laptop camera → hand sign + person detection → live background fill + disappearing effect → OBS Virtual Camera → your call
```

Runs on an Apple silicon Mac with macOS 15 or newer (MediaPipe ships no Intel macOS wheel, and
OpenCV's macOS wheels need macOS 15) and on x64 Windows 10 (1803+) or 11 (pyvirtualcam has no
Windows on ARM wheel). Both use the OBS Virtual Camera through pyvirtualcam.

`./run.sh` runs `./setup.sh` by itself when `.venv` or the models are missing (or the venv's Python
no longer starts). Setup uses [uv](https://docs.astral.sh/uv/): the one on your `PATH`, otherwise
it downloads the latest release into `.tools/`. It creates `.venv` with uv's own Python 3.12 (the
tested version; installed under `~/.local/share/uv/python`, never a system or Homebrew Python),
installs `requirements.txt` with a cache in `.tools/cache` that it clears afterward, and downloads the
two MediaPipe models into `models/`. To use your own Python 3.10–3.14 instead (all dependencies have
wheels for these), delete `.venv` and run `PYTHON=/path/to/python3 ./setup.sh`.

On Windows, `start-windows.bat` and `setup-windows.bat` do the same (they need the `curl` and `tar`
that ship with Windows 10 1803+; managed Python goes under `%APPDATA%\uv\python`). The `.bat`
files are committed with CRLF line endings and marked `-text` in `.gitattributes`: cmd misparses
labels in LF-only batch files. Windows-specific code: DirectShow camera capture (MJPG requested,
Media Foundation as fallback), Segoe UI fonts in `ui.py`, and closing the preview with its X quits.
Models are loaded from bytes rather than paths, since MediaPipe on Windows can fail on non-ASCII paths.

## All options

| Option | What it does |
| --- | --- |
| `--dev` | developer keys in the preview: **D** debug overlay, **G** lighting correction on/off, **S** save diagnostics; also records the frames around each room capture to `diagnostics/capture-*.npz` |
| `--debug` | same as `--dev`, with the debug overlay on from the start |
| `--live-bg` | while vanished, show the live room instead of the default still picture (`--static-bg` is accepted and ignored) |
| `--hold 1` | require holding the sign longer (fewer accidental triggers; default 0.3) |
| `--no-vcam` | preview only, no virtual camera |
| `--no-preview` | no preview window |
| `--camera 1` | use a different camera |
| `--width`, `--height`, `--fps` | requested camera format (default 1280x720 at 30) |
| `--track-camera` | **experimental**: follow small camera bumps and slow pans |
| `--record out.mp4` | also save what the call sees |
| `--input file.mp4` | use a video file instead of a camera |
| `--max-seconds N`, `--toggle-at T ...` | testing: stop after N seconds; force toggles at these times |

With `--dev`, **S** in the preview saves diagnostics (camera frames and numbers) into `diagnostics/`, which git ignores.

## How "live" works

Everything you're not covering is the real, live camera. The area behind you comes from
the background snapshot, brightened or dimmed to match the room's current lighting, and
any part of the room you've uncovered recently uses its latest live view. So lamps, daylight
changes and people walking behind you all look right; something that changes *exactly
behind where you sit* while you're vanished won't show until you move.

### Static background (default)

By default (toggle with **F** in the preview, or start with `--live-bg`), the moment you vanish the app freezes the
picture of the empty room and sends that same still until you reappear. Nothing behind you
can give you away (no edges around raised hands, no lighting shifts), but the room no
longer moves: a lamp switched on or someone walking past won't show. Reappearing goes
back to the live camera under the smoke.

## Camera movement

The app is designed for a still camera. Built in so far:

- Background re-captures itself whenever you leave the frame, so after moving the laptop,
  just step out for a second (or press **B**).
- `--track-camera` (experimental) follows small movements while you're in frame; newly
  revealed areas fill in as they're seen.

## Tuning the sign

The sign is a peace sign with either hand: index and middle fingers straight and spread into
a V (12°–75° apart), ring and pinky folded, leaning at most 60° from straight up.
If it isn't detected (or triggers by accident), run with `--debug`. The overlay shows each
check with a **×** when it fails. Thresholds live in `SignConfig` in
`vanishing_act/sign.py`.

## Testing

Everything runs offline on synthetic data; no camera needed. GitHub Actions
([.github/workflows/test.yml](../.github/workflows/test.yml)) runs the first-start flow and these tests
on Windows and macOS for every pull request, and on Windows also starts the OBS virtual camera.

```bash
.venv/bin/python tests/test_app_smoke.py   # whole app on a synthetic video: models, vanish, record (~5 s)
.venv/bin/python tests/test_core.py        # sign detection, background model, raised hands (~1 min)
.venv/bin/python tests/test_robustness.py  # five randomized scenes, hand features off vs on (~35 s)
.venv/bin/python tests/scenes.py 24        # the full randomized batch (slow: ~20 s per scene)
```

`tests/scenes.py` builds random scenes so the fill is checked on rooms, cameras and hands unlike
any one setup: dark, mid or bright rooms with random furniture and texture; 640x480, 720p or 1080p;
one or two moving hands whose landmarks lag up to 300 ms; fingertips the person detector misses;
something wrong in the background snapshot; auto-exposure that wobbles or jumps; the hands' own
bounce light or shadow (up to 30%); sensor noise and camera tone curves. Each scene runs with and
without the hand features (raised-hand snapshot re-sync and hand-landmark cover) and reports the
error around the hands, missed fingertips that still show, the fill after the hands come down, and
whether any of the hands' light got baked into the snapshot. `--set NAME=VALUE` overrides a constant
in `vanishing_act/background.py` for parameter sweeps.

![Synthetic test scenes: camera, vanished output without and with the hand features](images/raised-hands.jpg)

Rebuild this image with `.venv/bin/python tests/make_readme_images.py`.

What the batch shows, and its known limits:

- No lighting is baked into the snapshot in any scene, and the settings are not on a knife edge:
  halving or doubling each one changes typical results by under one level.
- A very strong shadow or bounce from the hands (around 30%) is not fully reproduced in the area
  the hand cover fills, so the fill right around the hand can be a few levels off.
- A wrong snapshot directly behind your body, which the camera never sees clearly, cannot be
  repaired while you sit there: step out of frame or press **B**.
- With hand landmarks lagging a fast-moving hand, a fingertip can still flash briefly.
