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

Keys in the preview window: **Q** quit · **V** toggle manually · **B** re-learn the
background · **D** debug overlay (hand skeleton and why a sign does or doesn't count) ·
**M** mirror preview · **G** lighting correction on/off · **S** save diagnostics
(camera frames and numbers, into `diagnostics/`, which git ignores).

Useful options:

| Option | What it does |
| --- | --- |
| `--debug` | start with the debug overlay on |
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

## Tests

```bash
.venv/bin/python tests/test_core.py
```
