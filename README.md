# Vanishing Act

Disappear from your video call on cue. Make a hand sign on camera and you vanish in a
puff of smoke: Zoom (or Meet, Teams, anything that takes a camera) sees only your live
room. Make the sign again and you pop back.

```
laptop camera → hand sign + person detection → live background fill + disappearing effect → OBS Virtual Camera → your call
```

**The sign:** index and middle fingers of both hands out together (ring and pinky
curled), hands crossed into a "+". Hold it for about a third of a second.

**Effects:** a cel-shaded smoke poof today. More ways to disappear are planned.

## One-time setup

1. **Approve OBS's virtual camera** (needed once; macOS blocks it until you do):
   1. Open OBS, click **Start Virtual Camera** (bottom right).
   2. Open **System Settings → General → Login Items & Extensions → Camera Extensions**
      and turn on **OBS Virtual Camera**.
   3. Back in OBS, click **Stop Virtual Camera** and quit OBS. (If the app still can't
      find the virtual camera, restart the Mac once.)
2. Python environment and models: run `./setup.sh` once (needs Python 3.12 from Homebrew).

## Use it

```bash
./run.sh
```

1. A preview window opens (mirrored, like a selfie view, with status text that Zoom
   does **not** see).
2. **Capture the background:** lean or step out of frame for about a second. Or, if
   that's awkward, shift slowly side to side until the "Background %" message goes away.
3. In Zoom: **Settings → Video → Camera → OBS Virtual Camera**. Turn off Zoom's own
   virtual background/blur.
4. **The sign:** index + middle fingers of both hands out together (ring and pinky
   curled), hands crossed into a "+". Hold it for about a third of a second → poof.
   Release, make it again to come back. Raising your hands while vanished is fine: the
   room around them stays matched, and fingertips the person detector misses vanish too.

Keys in the preview window: **Q** quit · **V** toggle manually · **F** static/live background · **B** re-learn the
background · **D** debug overlay (hand skeleton and why a sign does or doesn't count) ·
**M** mirror preview · **G** lighting correction on/off · **S** save diagnostics
(camera frames and numbers, into `diagnostics/`, which git ignores).

Useful options:

| Option | What it does |
| --- | --- |
| `--debug` | start with the debug overlay on |
| `--static-bg` | while vanished, show a still picture of the empty room instead of the live room |
| `--hold 0.5` | require holding the sign longer (fewer accidental triggers) |
| `--no-vcam` | preview only, no virtual camera (try the detection without Zoom) |
| `--camera 1` | use a different camera |
| `--track-camera` | **experimental**: follow small camera bumps and slow pans |
| `--record out.mp4` | also save what Zoom sees |

## How "live" works

Everything you're not covering is the real, live camera. The area behind you comes from
the background snapshot, brightened or dimmed to match the room's current lighting, and
any part of the room you've uncovered recently uses its latest live view. So lamps, daylight
changes and people walking behind you all look right; something that changes *exactly
behind where you sit* while you're vanished won't show until you move.

### Static background

With `--static-bg` (or **F** in the preview), the moment you vanish the app freezes the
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

If the sign isn't detected (or triggers by accident), run with `--debug`. The overlay
shows each check with an **X** when it fails. Thresholds live in `SignConfig` in
`vanishing_act/sign.py`.

## Testing

Everything runs offline on synthetic data; no camera needed.

```bash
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

![Synthetic test scenes: camera, vanished output without and with the hand features](docs/images/raised-hands.jpg)

Rebuild this image with `.venv/bin/python tests/make_readme_images.py`.

What the batch shows, and its known limits:

- No lighting is baked into the snapshot in any scene, and the settings are not on a knife edge:
  halving or doubling each one changes typical results by under one level.
- A very strong shadow or bounce from the hands (around 30%) is not fully reproduced in the area
  the hand cover fills, so the fill right around the hand can be a few levels off.
- A wrong snapshot directly behind your body, which the camera never sees clearly, cannot be
  repaired while you sit there: step out of frame or press **B**.
- With hand landmarks lagging a fast-moving hand, a fingertip can still flash briefly.
