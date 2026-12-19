# Vanishing Act

Disappear from your video call on cue. Hold up a peace sign on camera and you vanish in a
puff of smoke: the people on your call see only your room. Do it again and you pop back.

Works with Zoom, Google Meet, Microsoft Teams, FaceTime, or anything else that lets you
pick a camera. Everything runs on your own computer: no video is uploaded anywhere.

**You don't need to know how to code.** Follow the steps below in order. Setup takes
about 10 minutes, and you only do it once. You don't need to install Python or anything
else besides OBS: Vanishing Act downloads what it needs the first time you start it.

---

## What you need

- A **Mac with Apple silicon** (M1, M2, M3, M4 or newer) running **macOS 15 Sequoia or newer**.
  Not sure? Click the Apple menu (top-left corner) → **About This Mac**: it should say "Chip: Apple M…" and
  "macOS Sequoia" (or a later version).
  Windows, Linux and older Intel Macs are not supported yet.
- A camera (the one built into your Mac is fine).
- An internet connection for setup. After that, the app works offline.

---

## Setup (one time only)

### Step 1: Install OBS

OBS is a free app that creates the "virtual camera" your video call will use.

1. Go to [obsproject.com](https://obsproject.com) and click **macOS** to download it.
2. Open the downloaded file and drag **OBS** into your **Applications** folder.

### Step 2: Turn on the OBS virtual camera

macOS blocks virtual cameras until you allow them. You do this once:

1. Open **OBS** from your Applications folder. (If it shows a setup wizard, you can cancel it.
   If macOS asks for camera or microphone access, click **Allow**.)
2. Click **Start Virtual Camera** in the bottom-right corner of OBS.
3. OBS or macOS will tell you the camera extension needs your approval. Open **System Settings → General →
   Login Items & Extensions**, scroll to **Camera Extensions**, and turn on **OBS Virtual Camera**.
4. Back in OBS, click **Stop Virtual Camera**, then quit OBS (**OBS → Quit OBS**).

You won't need to open OBS again. Vanishing Act uses its virtual camera by itself.

### Step 3: Download Vanishing Act

1. At the top of this page, click the green **Code** button, then **Download ZIP**.
2. Open your **Downloads** folder. If you see `vanishing-act-main.zip`, double-click it to unzip it.
   You should now have a folder called **vanishing-act-main**.

> Tip: you can move this folder anywhere you like (for example, into Documents). Just
> remember where it is.

That's all the setup. Now [start the app](#start-the-app): the first start finishes the setup
by itself.

---

## Using Vanishing Act

### Start the app

This uses **Terminal**, a built-in Mac app for typing commands. You won't need to type
any commands yourself: you'll drag a file into it.

1. Open **Terminal**: press **⌘ Command + Space**, type `Terminal`, and press **Return**.
2. Open the **vanishing-act-main** folder in Finder and drag the file **run.sh** onto the
   Terminal window. Its location appears in Terminal.
3. Click on the Terminal window and press **Return**.
4. **The first time only**, it sets itself up: wait a few minutes while it downloads what it
   needs (you need internet for this). When it's finished you'll see **Setup done**, and the
   app starts. If you see **Setup stopped** instead, it tells you what's wrong: see
   [Troubleshooting](#troubleshooting) below.
5. The first time, macOS asks whether **Terminal** may use the camera. Click **Allow**.
   (If the app stops right after, just start it again.)

A preview window opens showing what your call will see. The labels on top of it (your status,
messages and keyboard tips) are only for you: the people on your call don't see them.

### Capture your empty room first

Before you vanish, the app needs one look at your room without you in it. When you see
**"Step out of view for a second"**, lean or step out of view until the bar fills up. (If
that's awkward, slowly shift side to side instead.) You'll see **"Got your empty room. You're
ready to vanish"** when it's done.

Until your first vanish, a small guide at the bottom of the preview shows these two steps:
capture your empty room, then make the sign. If the room changed or you moved your laptop,
press **B** and step out of view again to retake it.

### Pick the camera in your video call

In your video app's settings, change the camera to **OBS Virtual Camera**:

- **Zoom:** Settings → Video → Camera
- **Google Meet:** Settings (gear icon) → Video → Camera
- **Microsoft Teams:** Settings → Devices → Camera
- **FaceTime:** Video menu (top of the screen) → OBS Virtual Camera

Also turn **off** your video app's own background blur or virtual background.

### Vanish and come back

**The sign:** hold up a **peace sign** with either hand: index and middle fingers up in a V,
ring and pinky fingers folded down. Keep it there for about half a second, while the
**"Vanishing…"** bar fills up. **Poof**, you're gone.

To come back, lower your hand and make the peace sign again.

While you're vanished you can raise your hand to make the sign: it stays hidden too.

### Keyboard shortcuts

Click the preview window first, then press:

| Key | What it does |
| --- | --- |
| **Q** | Quit |
| **V** | Vanish or come back without the hand sign |
| **B** | Retake the empty room (do this if you moved your laptop or the room changed) |
| **F** | While you're vanished, switch between a still picture of the room (the default) and the live room |
| **M** | Mirror the preview |
| **H** | Hide or show the keyboard tips |
| **U** | Hide or show all the labels, for a clean preview |

### Stop the app

Press **Q** in the preview window (or close the Terminal window). Then switch your video call
back to your normal camera.

### Next time

Just do [Start the app](#start-the-app) again. It starts right away, with no setup.

### Optional settings

You can add a setting when you start the app: drag **run.sh** onto Terminal, type a space
and the setting, then press Return. For example `…/run.sh --live-bg`.

| Setting | What it does |
| --- | --- |
| `--live-bg` | While you're vanished, show the live room instead of a still picture of it. Things in the room keep moving, but something moving right behind where you sat can give you away. |
| `--hold 1` | You have to hold the sign longer before it works, here 1 second (fewer accidents). |
| `--camera 1` | Use a different camera, such as an external webcam. Try `1`, `2`, … |
| `--no-vcam` | Just the preview, without sending video to your call. Good for practising. |
| `--record myvideo.mp4` | Also save what your call sees to a video file. |

---

## Tips for the best results

- Keep your laptop or camera **still**. If you move it, press **B** and step out of view for a second.
- A **steady, well-lit room** works best.
- Avoid a **mirror** (or a shiny window) behind you: your reflection stays visible and confuses the app.
- If something changes directly behind you while you're vanished, it may not show up until
  you move. Press **B** to refresh.

---

## Troubleshooting

**Setup says it couldn't download or install something.**
Check your internet connection and [start the app](#start-the-app) again. Setup picks up where
it left off.

**"permission denied" when I drag in run.sh.**
In Terminal, type `bash ` (with a space after it), drag the file in, and press Return.

**"Could not open camera".**
Open **System Settings → Privacy & Security → Camera** and turn on **Terminal**. Then quit
Terminal (⌘ Command + Q), open it again, and start the app.

**"Could not start the virtual camera".**
Redo [Step 2](#step-2-turn-on-the-obs-virtual-camera). Make sure OBS itself is not running while you
use Vanishing Act. If it still doesn't work, restart your Mac once.

**I don't see "OBS Virtual Camera" in my video app.**
Start Vanishing Act first, then quit and reopen your video app so it notices the new camera.

**The hand sign doesn't work, or it triggers by accident.**
Make sure your whole hand is in view, fingers pointing up, and the room is well lit. Spread
the two fingers into a clear V. While you hold the sign, a **"Vanishing…"** bar fills up at
the bottom of the preview; if it doesn't appear, the app isn't seeing the sign yet. If it
triggers by accident (say, a peace sign for a photo), start with `--hold 1`.

**My call shows the wrong room, or there are smudges where I was sitting.**
Press **B**, then step out of view for a second so the app retakes your empty room.

---

## Uninstall

Delete the **vanishing-act-main** folder. Setup also put a private copy of Python (about 65 MB)
in a hidden folder in your home folder: to remove it too, open Finder, press
**⌘ Command + Shift + G**, type `~/.local/share/uv/python`, press Return and delete that
folder. (Other apps built with the same installer tool, uv, may use it too.)

---

## For developers

Technical notes, every command-line option, and the test suite are in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

---

## License

[MIT](LICENSE): free to use, change and share, including commercially. Keep the copyright notice.
