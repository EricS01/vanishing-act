"""Live background model: what the room looks like without you in it.

How it stays "live":
- Every pixel you are NOT covering is continuously blended into `bg`, so lighting
  changes and things moving behind you show up in real time.
- Pixels you ARE covering cannot be seen. For those we use `ref` (a snapshot of the
  empty room, taken once), matched to how the room looks right now in two steps:
    1. an exposure curve (live = gain_c * snapshot^gamma, per color channel), fitted
       robustly to everything visible, that undoes the camera's auto-exposure and
       white-balance changes;
    2. an edge-matched correction: the remaining mismatch is measured right around
       you and blended smoothly inward ("push-pull" interpolation), so the fill meets
       the live picture at its edge with no visible outline.
- Recently uncovered pixels (`fresh`) use the live `bg` instead of the snapshot.
- The snapshot keeps itself clean: wherever the room is visible, it is slowly
  refreshed (converted back to the snapshot's exposure), so anything that was wrong
  in it (an arm while leaning out, a chair moved since) fades out.

Raised hands (`update(..., hands=...)`): a hand near the camera hides room that may be wrong
in the snapshot (an arm left in it, a moved chair), and the fill there is all you see around
the hand. So while hands are up, the snapshot is re-synced around them, like pressing B for just
that area: wherever the room near a hand was recently seen clearly (live view caught up, no hand
or person on it), real differences are copied in at once, brightness-matched to the snapshot
around them. Lighting differences stay out of the snapshot (the same threshold as clean-up), and
the edge matching in fill() then matches the hand area to the light right now.

Getting the snapshot: either leave the frame for a moment (captured automatically),
or shift around until every part of the background has been seen at least once.

Camera movement (experimental, `track_camera=True`): global motion between frames
is estimated from the visible background and every stored image is warped to match,
so small bumps and slow pans are followed. Newly exposed edges become unknown until
they are seen.
"""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY_CURVE = np.arange(256, dtype=np.float32)
EDGE_Q = 4               # edge matching works at 1/4 resolution...
EDGE_MATCH_AT = 0.8      # ...measured where the vanish mask is below this (still room, inside the padding)...
EDGE_OUTLIER = (0.12, 0.25)  # ...ignoring spots whose log ratio is this far off the edge around them (fully past
                             # the second): lighting changes smoothly along the edge, a leftover object does not
EDGE_LOCAL = 0.06            # ...where "around them" is a Gaussian of this x the width...
EDGE_MAX_LIGHT = (0.25, 0.4)  # ...and spots off the exposure-matched snapshot by more than this log ratio (~28%,
                              # fully past ~49%): that is wrong content (an object left in it), not lighting
REF_REFRESH_BANDS = 30  # snapshot clean-up runs on 1/30 of the rows per frame (whole image each second)
FIT_SAMPLES = 4000      # pixels used per frame to fit the exposure curve
REFRESH_MIN_DIFF = 35.0  # snapshot clean-up: an object differs by at least this (live levels; lighting less)...
REFRESH_RAMP = 15.0      # ...and is copied in fully from MIN_DIFF + RAMP up...
REFRESH_MIN_PATCH = 5    # ...over a patch at least this wide at 1/4 res (~20 px): not a thin edge from a tiny camera shift
REFRESH_SETTLED_S = 1.0     # ...only where the room has been in view this long (the live view has caught up)...
REFRESH_STILL_S = 1.0       # ...and only once auto-exposure has held still (within STILL_LEVELS) this long
REFRESH_STILL_LEVELS = 4.0
CLEAN_LEVELS = (10, 222)    # ...and never near black or near full brightness, where the camera squeezes levels
CAPTURE_STILL_FRAMES = 3    # auto-capture only a frame that matches the frames before it (nothing moving)
EMPTY_FAINT = (0.1, 0.008)  # "empty room" also needs under 0.8% of the frame even faintly a person (> 0.1):
                            # someone half out at the frame edge is often only faintly detected
CLEAR_LEVEL = 0.05          # before the snapshot, a spot counts as seen only where the detector is this sure
                            # it's not you (faint body parts at the edge would otherwise become "the room")
PIECE_WAIT_S = 1.5          # room pieced together with you in view: wait this long first, in case you're
                            # just walking out (then the empty-room capture takes it, cleaner)
BLANK_LEVEL = 4.0           # frames darker than this on average are ignored: a camera starting up sends black
                            # frames, where nobody is detected, and one of them must never become the room
MOTION_LEVELS = 10          # a pixel of the 160x90 motion check "moved" if it changed by more than this...
MOTION_FRAC = 0.001         # ...and the frame moved if more than this fraction of pixels did
TONE_MAX = 25.0             # the exposure curve gets a smooth correction of at most this many levels
REFRESH_NEAR = (0.03, 0.02)  # ...and leaves alone the room within 3% of the width around you, easing in over 2%
HAND_ZONE = (0.5, 0.04)     # hand re-sync: around each hand out to 0.5 x its size + 4% of the width...
HAND_CORE = (0.08, 0.01)    # ...never learning from the hand itself (landmark outline + 0.08 x size + 1%).
HAND_CLEAR_S = 0.5          # ...only from room seen clear of hands and you at least this long...
HAND_COVER = 0.06           # vanish mask: each hand's landmark outline grown by this x its size (finger width)
HAND_LEVELS = (10, 250)     # ...and is not black or clipped (bright walls are fine here: big differences only)


class BackgroundModel:
    def __init__(
        self,
        width: int,
        height: int,
        learn_rate: float = 0.12,
        fresh_tau_s: float = 0.5,  # how long a just-uncovered spot keeps using its last live view
        empty_frac: float = 0.003,
        empty_hold_s: float = 0.6,
        track_camera: bool = False,
    ):
        self.w, self.h = width, height
        self.learn_rate = learn_rate
        self.fresh_tau_s = fresh_tau_s
        self.empty_frac = empty_frac
        self.empty_hold_s = empty_hold_s
        self.track_camera = track_camera
        self.curve_size = (width // 4, height // 4)   # where the brightness curve is fitted
        self.res_size = (width // 8, height // 8)     # resolution of the edge-matched correction
        self.use_gain = True  # lighting match for the area behind you (G key toggles)
        self.n_captures = 0   # every snapshot taken, for diagnostics
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        h, w = self.h, self.w
        self.bg = np.zeros((h, w, 3), np.float32)
        self.ref = np.zeros((h, w, 3), np.float32)
        self.known = np.zeros((h, w), np.float32)
        self.fresh = np.zeros((h, w), np.float32)
        self.settled = np.zeros((h // 4, w // 4), np.float32)  # seconds each spot has been in view (1/4 res)
        self.clear_s = np.zeros((h // 4, w // 4), np.float32)  # seconds in view with no hand on it (1/4 res)
        self.trusted = np.zeros((h // 4, w // 4), bool)        # `seen` there is the clean room (held while covered)
        self.seen = np.zeros((h // 4, w // 4, 3), np.float32)  # room as last seen, in the snapshot's lighting (1/4 res)
        self.hands_synced = 0                                  # snapshot pixels (1/4 res) re-synced around hands
        self.has_ref = False
        self.empty_since: float | None = None
        self.pieced_since: float | None = None
        self.still_frames = 0
        self._motion_prev: np.ndarray | None = None
        self.last_t: float | None = None
        self.prev_gray: np.ndarray | None = None
        self.just_captured = False
        self._reset_lighting()

    def _reset_lighting(self) -> None:
        self.gamma = 1.0                               # exposure curve: live = exp(log_gain) * ref^gamma
        self.log_gain = np.zeros(3, np.float32)
        self.tone_off = np.zeros((256, 3), np.float32)  # free-form correction on top of the power law
        self.curve = np.tile(IDENTITY_CURVE[:, None], (1, 3))
        self.light_hist: list[tuple[float, np.ndarray]] = []  # (time, curve at 3 brightness levels)
        self.light_still_s = 0.0
        self.refresh_band = 0
        self._change = None  # (where the snapshot is wrong, brightness match), found once per pass
        self.residual = np.ones((self.res_size[1], self.res_size[0], 3), np.float32)
        self._ref_changed()

    def _ref_changed(self) -> None:
        self._ref_q: np.ndarray | None = None    # cached small copies of ref
        self._ref_r: np.ndarray | None = None
        self._ref8: np.ndarray | None = None

    @property
    def coverage(self) -> float:
        """Fraction of the background seen at least once (1.0 once a snapshot exists)."""
        return 1.0 if self.has_ref else float(self.known.mean())

    # ----------------------------------------------------------------- update

    def update(self, frame: np.ndarray, person: np.ndarray, t: float, hands=None) -> None:
        """frame: BGR uint8 (h, w, 3). person: float32 (h, w) person probability 0..1.
        hands: optional list of hand landmark arrays (n, 2) in frame pixels; while any are given,
        the snapshot is re-synced around them (see the module notes)."""
        self.just_captured = False
        if float(frame[::16, ::16].mean()) < BLANK_LEVEL:
            return
        if hands:
            # The hands count as you even where the person detector misses them (fingertips),
            # so the live view never learns a finger.
            cover = cv2.resize(hand_cover(hands, self.curve_size, self.w), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            person = np.maximum(person, cover)
        dt = 1 / 30 if self.last_t is None else max(1e-3, t - self.last_t)
        self.last_t = t
        frame_f = frame.astype(np.float32)

        # Pixels safe to learn from: away from the person, with a generous margin
        # so hair/edge fringes never leak into the background.
        visible, vis_f = _grow(person > 0.15, self.w * 0.025, invert=True, soft=True)

        if self.track_camera:
            self._follow_camera(frame, visible)

        # Auto-capture the empty room. Only a still frame: someone walking in or out is blurry
        # at the frame edge and the person detector can miss them for a few frames.
        small = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev, self._motion_prev = self._motion_prev, small
        moving = prev is None or float((cv2.absdiff(small, prev) > MOTION_LEVELS).mean()) > MOTION_FRAC
        self.still_frames = 0 if moving else self.still_frames + 1
        person_frac = float((person > 0.3).mean())
        faint_frac = float((person[::4, ::4] > EMPTY_FAINT[0]).mean())
        if person_frac < self.empty_frac and faint_frac < EMPTY_FAINT[1] and not hands:
            if self.empty_since is None:
                self.empty_since = t
            if t - self.empty_since >= self.empty_hold_s and self.still_frames >= CAPTURE_STILL_FRAMES:
                self._capture(frame_f)
                return
        else:
            self.empty_since = None

        # Never-seen pixels take the value directly; known ones blend in.
        if not self.has_ref:
            clear = person < CLEAR_LEVEL
            new = (visible > 0) & (self.known < 0.5) & clear
            self.bg[new] = frame_f[new]
        cv2.accumulateWeighted(frame_f, self.bg, self.learn_rate, mask=visible)
        if not self.has_ref:
            np.maximum(self.known, vis_f * clear, out=self.known)
        decay = float(np.exp(-dt / self.fresh_tau_s))
        np.maximum(self.fresh * decay, vis_f, out=self.fresh)
        self.settled += dt
        vis_q = visible[2::4, 2::4][: self.settled.shape[0], : self.settled.shape[1]]
        self.settled *= vis_q
        core, zone = self._hand_masks(hands) if hands else (None, None)
        self._track_clear(vis_q, core, dt)

        pieced = not self.has_ref and person_frac >= self.empty_frac and self.known.mean() > 0.995
        if not pieced:
            self.pieced_since = None
        elif self.pieced_since is None:
            self.pieced_since = t
        if pieced and t - self.pieced_since >= PIECE_WAIT_S and not hands:
            # Pieced together the whole room from moving around. (With nobody in view, the still-frame
            # capture above decides instead: that one waits until nothing moves.)
            self.ref = self.bg.copy()
            self._reset_lighting()
            self.has_ref = True
            self.just_captured = True
            self.n_captures += 1

        if self.has_ref:
            self._update_lighting(frame_f, vis_f, person)
            if zone is not None and zone.any():
                self._sync_hands(zone)

    def _capture(self, frame_f: np.ndarray) -> None:
        self.just_captured = not self.has_ref
        self.n_captures += 1
        self.bg[:] = frame_f
        self.ref[:] = frame_f
        self.known[:] = 1.0
        self.fresh[:] = 1.0
        self.settled[:] = 0.0
        self.clear_s[:] = 0.0
        self.trusted[:] = False
        self.seen[:] = _shrink(frame_f, self.curve_size)
        self._reset_lighting()
        self.light_still_s = 0.0
        self.has_ref = True

    def _update_lighting(self, frame_f: np.ndarray, vis_f: np.ndarray, person: np.ndarray) -> None:
        if self._ref_q is None:
            self._ref_q = _shrink(self.ref, self.curve_size)
            self._ref_r = _shrink(self._ref_q, self.res_size)
        fq = _shrink(frame_f, self.curve_size)
        self._fq = fq
        vq = _shrink(vis_f, self.curve_size)

        # 1. Exposure curve from everything visible (clipped and near-black pixels left out).
        sel = (vq > 0.98) & (fq.max(2) < 248) & (fq.min(2) > 6) & (self._ref_q.min(2) > 6)
        idx = np.flatnonzero(sel)
        if len(idx) >= 500:
            idx = idx[:: max(1, len(idx) // FIT_SAMPLES)]
            ref_px, live_px = self._ref_q.reshape(-1, 3)[idx], fq.reshape(-1, 3)[idx]
            fit = _fit_exposure(ref_px, live_px)
            if fit is not None:
                self.gamma = 0.8 * self.gamma + 0.2 * fit[0]
                self.log_gain = 0.8 * self.log_gain + 0.2 * fit[1]
                power = _exposure_curve(self.gamma, self.log_gain)
                # Cameras are not a pure power law (tone curve, white balance): add a free-form,
                # brightness-dependent correction fitted to the same pixels.
                off = _fit_tone_offsets(ref_px, live_px, power)
                self.tone_off = 0.8 * self.tone_off + 0.2 * off
                curve = np.clip(power + self.tone_off, 0, 255)
                self.curve = np.maximum.accumulate(curve, axis=0).astype(np.float32)
        self._track_light_stillness()
        # Remember the room as seen right now, taken back to the snapshot's lighting, wherever it is
        # clear of you and your hands: behind a raised hand this is what it looked like just before.
        self._inv = _inverse_lut(self.curve)
        back = cv2.LUT(np.clip(fq, 0, 255).astype(np.uint8), self._inv)
        cv2.accumulateWeighted(back, self.seen, 0.3, mask=(self.clear_s > 0).astype(np.uint8))

        # 2. Edge-matched correction for what the curve leaves over (incl. color).
        fr = _shrink(fq, self.res_size)
        wr = np.clip((_shrink(vq, self.res_size) - 0.9) * 10.0, 0.0, 1.0)
        if wr.sum() < 10:
            return
        curved = _apply_curve(self._ref_r, self.curve)
        ratio = np.clip((fr + 4.0) / (curved + 4.0), 0.5, 2.0)
        filled = np.clip(_push_pull(ratio, wr), 0.7, 1.4)
        self.residual = 0.6 * self.residual + 0.4 * filled

        # 3. Keep cleaning the snapshot wherever the room is in clear view, one band of rows per frame.
        self._refresh_ref_band(person)

    def _track_light_stillness(self) -> None:
        """How long auto-exposure has held still: the exposure curve stayed within a few levels."""
        t = self.last_t or 0.0
        self.light_hist.append((t, self.curve[[64, 128, 192]].copy()))
        self.light_hist = [(ti, c) for ti, c in self.light_hist if t - ti <= REFRESH_STILL_S + 0.1]
        vals = np.stack([c for _, c in self.light_hist])
        spread = float((vals.max(0) - vals.min(0)).max())
        if spread > REFRESH_STILL_LEVELS:
            self.light_hist = self.light_hist[-1:]
        self.light_still_s = t - self.light_hist[0][0]

    def _refresh_ref_band(self, person: np.ndarray) -> None:
        """Clean real changes out of the snapshot (an arm, a moved chair), never lighting.

        The camera brightens or darkens the room right around you (local tone mapping), and
        room lighting is uneven. Copying any of that into the snapshot only where you are not
        standing leaves a you-shaped seam behind you, seen as an outline or "shadow" while
        vanished. So once per pass the whole picture is checked for clear, patch-sized
        differences (see _find_changes), and only those are copied in, one band of rows per
        frame, brightness-matched to the snapshot around them so they leave no seam either.
        """
        n = REF_REFRESH_BANDS
        if self.refresh_band == 0:
            self._ref_changed()  # small cached copies are rebuilt once per full pass
            self._change = self._find_changes(person)
        y0, y1 = self.refresh_band * self.h // n, (self.refresh_band + 1) * self.h // n
        self.refresh_band = (self.refresh_band + 1) % n
        if self._change is None:
            return
        change, match = (self._band_rows(m, y0, y1) for m in self._change)
        rows = np.flatnonzero(change.max(1) > 0.01)
        if not len(rows):
            return
        r0, r1 = y0 + rows[0], y0 + rows[-1] + 1
        change, match = change[rows[0]: rows[-1] + 1], match[rows[0]: rows[-1] + 1]
        bg = self.bg[r0:r1]
        # What to write: the live view taken back to the snapshot's lighting, then matched to
        # the snapshot right around the patch (whatever the exposure curve gets wrong).
        back = np.empty(bg.shape, np.float32)
        for c in range(3):
            xp = self.curve[:, c] + IDENTITY_CURVE * 1e-3   # strictly increasing for interp
            back[..., c] = np.interp(bg[..., c], xp, IDENTITY_CURVE)
        back *= match
        w = change[..., None]
        self.ref[r0:r1] += w * (np.clip(back, 0, 255) - self.ref[r0:r1])  # replaced outright, not faded

    def _find_changes(self, person: np.ndarray):
        """Where the snapshot shows something that is not in the room now, and how to match it in.

        Returns (change, match) at 1/4 size: change 0..1, match a per-colour brightness factor
        for the replacement. Lighting mismatches stay well under REFRESH_MIN_DIFF; an object
        (an arm, a moved chair) is far over it, over a patch. Skipped while auto-exposure is
        moving, near you, near black or full brightness, and where the room has not been in
        view long enough for the live view to catch up.
        """
        if self.light_still_s < REFRESH_STILL_S:
            return None
        size = self.curve_size
        bgq = _shrink(self.bg, size)
        refq = _shrink(self.ref, size)
        ref8 = np.clip(refq, 0, 255).astype(np.uint8)
        pred = cv2.LUT(ref8, self.curve.reshape(1, 256, 3))
        diff = cv2.GaussianBlur(np.abs(bgq - pred).max(2), (3, 3), 0)
        settled = cv2.resize(self.settled, size, interpolation=cv2.INTER_AREA) >= REFRESH_SETTLED_S
        lo, hi = CLEAN_LEVELS
        usable = (bgq.max(2) < hi) & (bgq.min(2) > lo) & settled
        usable &= self._far_from_person(person, size) >= 1.0
        usable = cv2.erode(usable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFRESH_MIN_PATCH, REFRESH_MIN_PATCH))
        big = cv2.morphologyEx(((diff > REFRESH_MIN_DIFF) & usable).astype(np.uint8), cv2.MORPH_OPEN, k)
        if not big.any():
            return None
        change = np.clip((diff - REFRESH_MIN_DIFF) / REFRESH_RAMP, 0.0, 1.0)
        change = np.maximum(change, 0.5) * big
        # Widen each patch a little so its edges are replaced fully too (no leftover outline).
        change = cv2.dilate(change, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) * usable
        # Brightness match: snapshot / converted live view, measured on a ring around the patches.
        backq = np.empty_like(bgq)
        for c in range(3):
            xp = self.curve[:, c] + IDENTITY_CURVE * 1e-3
            backq[..., c] = np.interp(bgq[..., c], xp, IDENTITY_CURVE)
        inside = (change > 0).astype(np.uint8)
        ring = (cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (inside == 0) & usable
        ratio = np.clip((refq + 4.0) / (backq + 4.0), 0.5, 2.0)
        match = _push_pull(ratio, ring.astype(np.float32)) if ring.sum() >= 10 else np.ones_like(ratio)
        return change, match  # 1/4 size; each band is enlarged when it is written

    def _band_rows(self, small: np.ndarray, y0: int, y1: int) -> np.ndarray:
        """Rows y0:y1 of `small` (a 1/4-size map) enlarged to full size."""
        q = self.h / small.shape[0]
        s0, s1 = max(0, int(y0 / q) - 1), min(small.shape[0], int(np.ceil(y1 / q)) + 1)
        big = cv2.resize(small[s0:s1], (self.w, round((s1 - s0) * q)), interpolation=cv2.INTER_LINEAR)
        off = y0 - round(s0 * q)
        return big[off: off + (y1 - y0)]

    def _far_from_person(self, person: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Map at `size` that is 0 right around you, rising smoothly to 1 further out."""
        q = self.w / size[0]
        small = cv2.resize(person, size, interpolation=cv2.INTER_AREA)
        outside = (small < 0.15).astype(np.uint8)
        if outside.all():
            return np.ones(small.shape, np.float32)
        dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3) * q
        r0, r1 = REFRESH_NEAR[0] * self.w, REFRESH_NEAR[1] * self.w
        return np.clip((dist - r0) / r1, 0.0, 1.0)

    # ------------------------------------------------------------ raised hands

    def _hand_masks(self, hands) -> tuple[np.ndarray, np.ndarray]:
        """(core, zone) at 1/4 size: the hands themselves, and the area around them to re-sync."""
        size = self.curve_size
        core = np.zeros((size[1], size[0]), bool)
        zone = np.zeros_like(core)
        for pts in hands:
            pts = np.asarray(pts, np.float32).reshape(-1, 2)
            if len(pts) < 3:
                continue
            q = pts * (size[0] / self.w)
            outside = np.ones(core.shape, np.uint8)
            cv2.fillConvexPoly(outside, cv2.convexHull(q).astype(np.int32), 0)
            dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3)   # how far from this hand
            span = float(np.ptp(q, axis=0).max())
            core |= dist <= HAND_CORE[0] * span + HAND_CORE[1] * size[0]
            zone |= dist <= HAND_ZONE[0] * span + HAND_ZONE[1] * size[0]
        return core, zone

    def _track_clear(self, vis_q: np.ndarray, core: np.ndarray | None, dt: float) -> None:
        """Which spots' live view (`bg`) is the clean room: in view, clear of hands, long enough.

        Held while a spot is covered, so the room behind a raised hand is still known. A spot in
        view on the hand itself (a fingertip the person detector missed) is never trusted.
        """
        seen = vis_q > 0
        clear = seen if core is None else seen & ~core
        self.clear_s += dt
        self.clear_s *= clear
        self.trusted = np.where(seen, self.clear_s >= HAND_CLEAR_S, self.trusted)

    def _sync_hands(self, zone: np.ndarray) -> None:
        """Re-sync the snapshot around raised hands with the room as last seen there.

        Like B, but only around the hands and without leaving the frame: wherever the room near
        a hand is trusted (see _track_clear) and clearly differs from the snapshot, it is copied
        in at once, then brightness-matched to the snapshot around it so it leaves no seam.
        Everything is compared in the snapshot's lighting as it was when each spot was last seen
        (`seen`), so an exposure shift since then (raising a hand often causes one) is not taken
        for a change. Lighting differences (bounce light off the hand, a shadow) are under the
        threshold and stay out; fill() matches those to the live frame instead.
        """
        if self._ref_q is None:
            self._ref_q = _shrink(self.ref, self.curve_size)
            self._ref_r = _shrink(self._ref_q, self.res_size)
        refq, seen = self._ref_q, self.seen
        lut = self.curve.reshape(1, 256, 3)
        u8 = lambda img: np.clip(img, 0, 255).astype(np.uint8)
        seen_live = cv2.LUT(u8(seen), lut)       # in today's lighting, to judge differences in live levels
        lo, hi = HAND_LEVELS
        ok = self.trusted & (_chan_max(seen_live) < hi) & (_chan_min(seen_live) > lo)
        ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        diff = cv2.GaussianBlur(_chan_max(cv2.absdiff(seen_live, cv2.LUT(u8(refq), lut))), (3, 3), 0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFRESH_MIN_PATCH, REFRESH_MIN_PATCH))
        big = cv2.morphologyEx(((diff > REFRESH_MIN_DIFF) & ok & zone).astype(np.uint8), cv2.MORPH_OPEN, k)
        if not big.any():
            return
        change = np.maximum(np.clip((diff - REFRESH_MIN_DIFF) / REFRESH_RAMP, 0.0, 1.0), 0.5) * big
        change = cv2.dilate(change, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) * ok
        inside = (change > 0).astype(np.uint8)
        ring = (cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (inside == 0) & ok
        ratio = np.clip((refq + 4.0) / (seen + 4.0), 0.5, 2.0)
        match = _push_pull(ratio, ring.astype(np.float32)) if ring.sum() >= 10 else np.ones_like(ratio)
        # Full-resolution detail comes from the live view `bg`; `seen` says how bright it was then.
        back_now = cv2.LUT(u8(_shrink(self.bg, self.curve_size)), self._inv)
        scale = match * np.clip((seen + 4.0) / (back_now + 4.0), 0.5, 2.0)

        # Write at full resolution, only in the box around what changed.
        ys, xs = np.nonzero(inside)
        q = self.w / self.curve_size[0]
        y0, y1 = max(0, int((ys.min() - 1) * q)), min(self.h, int((ys.max() + 2) * q))
        x0, x1 = max(0, int((xs.min() - 1) * q)), min(self.w, int((xs.max() + 2) * q))
        w_big = self._enlarge(change, y0, y1, x0, x1)[..., None]
        back = cv2.LUT(u8(self.bg[y0:y1, x0:x1]), self._inv) * self._enlarge(scale, y0, y1, x0, x1)
        self.ref[y0:y1, x0:x1] += w_big * (np.clip(back, 0, 255) - self.ref[y0:y1, x0:x1])
        self.hands_synced += int(inside.sum())
        self._ref_changed()

    def _enlarge(self, small: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Full-size pixels y0:y1, x0:x1 of a 1/4-size map (same as enlarging it all, then cropping)."""
        q = self.h / small.shape[0]
        s0, s1 = max(0, int(y0 / q) - 1), min(small.shape[0], int(np.ceil(y1 / q)) + 1)
        c0, c1 = max(0, int(x0 / q) - 1), min(small.shape[1], int(np.ceil(x1 / q)) + 1)
        big = cv2.resize(small[s0:s1, c0:c1], (round((c1 - c0) * q), round((s1 - s0) * q)), interpolation=cv2.INTER_LINEAR)
        oy, ox = y0 - round(s0 * q), x0 - round(c0 * q)
        return big[oy: oy + (y1 - y0), ox: ox + (x1 - x0)]

    def _follow_camera(self, frame: np.ndarray, visible: np.ndarray) -> None:
        small_w = 320
        s = small_w / self.w
        gray = cv2.cvtColor(cv2.resize(frame, (small_w, int(self.h * s))), cv2.COLOR_BGR2GRAY)
        prev, self.prev_gray = self.prev_gray, gray
        if prev is None:
            return
        vis_small = cv2.resize(visible, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        pts = cv2.goodFeaturesToTrack(prev, 200, 0.01, 8, mask=vis_small)
        if pts is None or len(pts) < 12:
            return
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
        good = st.ravel() == 1
        if good.sum() < 12:
            return
        m, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if m is None or inliers is None or inliers.sum() < 10:
            return
        shift = np.hypot(m[0, 2], m[1, 2]) / s
        rot = abs(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
        if shift < 0.75 and rot < 0.1:
            return  # treat as a still camera; avoids slowly blurring the stored images
        m_full = m.copy()
        m_full[:, 2] /= s
        size = (self.w, self.h)
        warp = lambda img, border: cv2.warpAffine(img, m_full, size, flags=cv2.INTER_LINEAR, borderMode=border)
        self.bg = warp(self.bg, cv2.BORDER_REPLICATE)
        self.ref = warp(self.ref, cv2.BORDER_REPLICATE)
        self._ref_changed()
        self.known = warp(self.known, cv2.BORDER_CONSTANT)
        self.fresh = warp(self.fresh, cv2.BORDER_CONSTANT)
        self.settled[:] = 0.0  # moved: let the live view catch up again before cleaning
        self.clear_s[:] = 0.0
        self.trusted[:] = False
        if self.has_ref and self.known.min() < 0.5:
            # Part of the room has never been seen from here: rebuild the snapshot as it fills in.
            self.has_ref = False

    # ------------------------------------------------------------------- read

    def lit_snapshot(self) -> np.ndarray:
        """The snapshot, matched to the room's current lighting (float32 BGR)."""
        if not self.use_gain:
            return self.ref
        if self._ref8 is None:
            self._ref8 = np.clip(self.ref, 0, 255).astype(np.uint8)
        curved = cv2.LUT(self._ref8, self.curve.reshape(1, 256, 3))
        res = cv2.resize(self.residual, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(curved, res)

    def fill(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """What to show where you were (float32 BGR): the empty room, edge-matched to this frame.

        The lit snapshot is matched to the live picture right outside `mask` (see edge_match),
        so the area behind you has no visible outline even where the camera brightens or
        darkens the room around you.
        """
        if not self.has_ref:
            return edge_match(frame, self.estimate(), mask)
        lit = self.lit_snapshot()
        if lit is self.ref:
            lit = lit.copy()  # edge_match works in place
        edge_match(frame, lit, mask)
        return cv2.blendLinear(self.bg, lit, self.fresh, 1.0 - self.fresh)

    def estimate(self) -> np.ndarray:
        """Best guess of the empty room right now, float32 BGR (not edge-matched; see fill)."""
        if self.has_ref:
            return cv2.blendLinear(self.bg, self.lit_snapshot(), self.fresh, 1.0 - self.fresh)
        # No complete snapshot yet: fill never-seen areas by inpainting what we have.
        out = self.bg.copy()
        unknown = self.known < 0.5
        if unknown.any():
            q = 4
            small = cv2.resize(np.clip(self.bg, 0, 255).astype(np.uint8), (self.w // q, self.h // q), interpolation=cv2.INTER_AREA)
            hole = cv2.resize(unknown.astype(np.uint8) * 255, (self.w // q, self.h // q), interpolation=cv2.INTER_NEAREST)
            if hole.all():
                return out
            filled = cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA)
            big = cv2.resize(filled, (self.w, self.h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            out[unknown] = big[unknown]
        return out


def _fit_exposure(ref_px: np.ndarray, live_px: np.ndarray) -> tuple[float, np.ndarray] | None:
    """Robust fit of live_c = gain_c * ref_c^gamma (shared gamma, per-channel gain).

    Done as a line fit in log space, then refitted twice without the worst-matching
    pixels, so things that really changed (an arm in the snapshot, a moved chair)
    do not bend the curve.
    """
    x = np.log(ref_px.astype(np.float32))
    y = np.log(live_px.astype(np.float32))
    keep = np.ones(len(x), bool)
    gamma, log_gain = 1.0, np.zeros(3, np.float32)
    for _ in range(3):
        if keep.sum() < 200:
            return None
        xk, yk = x[keep], y[keep]
        xc, yc = xk - xk.mean(0), yk - yk.mean(0)
        gamma = float(np.clip((xc * yc).sum() / max((xc * xc).sum(), 1e-6), 0.6, 1.6))
        log_gain = np.median(yk - gamma * xk, axis=0).astype(np.float32)
        err = np.abs(y - (log_gain + gamma * x)).max(1)
        keep = err < max(0.08, float(np.percentile(err, 70)))
    return gamma, log_gain


def _fit_tone_offsets(ref_px: np.ndarray, live_px: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """256 x 3: the smooth, brightness-dependent gap between the live picture and `curve`.

    A cubic per colour channel, refitted twice without the worst-matching pixels, so a cluster
    of things that really changed (an arm darker than the walls) cannot bend it. Held flat
    outside the brightness range it was fitted on, and kept to +-TONE_MAX levels.
    """
    out = np.zeros((256, 3), np.float32)
    step = max(1, len(ref_px) // 1500)
    ref_px, live_px = ref_px[::step], live_px[::step]
    for c in range(3):
        x = ref_px[:, c] / 255.0
        d = live_px[:, c] - np.interp(ref_px[:, c], IDENTITY_CURVE, curve[:, c])
        keep = np.abs(d) < 40
        lo, hi = float(x.min()), float(x.max())
        deg = 3 if hi - lo > 0.2 else 1   # a narrow brightness range cannot support a cubic
        mid, half = (lo + hi) / 2, max((hi - lo) / 2, 1e-3)
        powers = np.vander((x - mid) / half, deg + 1)   # scaled to -1..1: well-conditioned
        coef = None
        for _ in range(3):
            if keep.sum() < 200:
                break
            coef = np.linalg.lstsq(powers[keep], d[keep], rcond=None)[0]
            err = np.abs(d - powers @ coef)
            keep = err < max(4.0, float(np.partition(err, int(len(err) * 0.7))[int(len(err) * 0.7)]))
        if coef is None:
            continue
        xs = (np.clip(IDENTITY_CURVE / 255.0, lo, hi) - mid) / half
        out[:, c] = np.clip(np.vander(xs, deg + 1) @ coef, -TONE_MAX, TONE_MAX)
    return out


def _exposure_curve(gamma: float, log_gain: np.ndarray) -> np.ndarray:
    """256 x 3 lookup table for live = gain_c * ref^gamma, clipped like a camera."""
    x = np.maximum(IDENTITY_CURVE, 0.5)[:, None]
    return np.clip(np.exp(log_gain)[None, :] * np.power(x, gamma), 0, 255).astype(np.float32)


def _inverse_lut(curve: np.ndarray) -> np.ndarray:
    """(1, 256, 3) lookup table taking live levels back to the snapshot's lighting (cv2.LUT)."""
    inv = np.empty((256, 3), np.float32)
    for c in range(3):
        xp = curve[:, c] + IDENTITY_CURVE * 1e-3   # strictly increasing for interp
        inv[:, c] = np.interp(IDENTITY_CURVE, xp, IDENTITY_CURVE)
    return inv.reshape(1, 256, 3)


def _apply_curve(img: np.ndarray, curve: np.ndarray) -> np.ndarray:
    out = np.empty(img.shape, np.float32)
    for c in range(3):
        out[..., c] = np.interp(img[..., c], IDENTITY_CURVE, curve[:, c])
    return out


def _push_pull(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill low-weight areas of `values` by smooth interpolation from high-weight areas.

    Classic pull (average down a pyramid, weighted) / push (fill holes from the coarser
    level on the way back up). Known values are kept exactly, so a correction built
    this way matches the live image right at the edge of the hole.
    """
    vs, ws = [values * weight[..., None]], [weight]
    while min(ws[-1].shape) > 2:
        vs.append(cv2.pyrDown(vs[-1]))
        ws.append(cv2.pyrDown(ws[-1]))
    est = vs[-1].sum((0, 1)) / max(ws[-1].sum(), 1e-6) * np.ones_like(vs[-1])
    for v, w in zip(reversed(vs), reversed(ws)):
        if est.shape != v.shape:
            est = cv2.pyrUp(est, dstsize=(v.shape[1], v.shape[0]))
        conf = np.clip(w * 2.0, 0.0, 1.0)[..., None]
        here = v / np.maximum(w, 1e-6)[..., None]
        est = conf * here + (1.0 - conf) * est
    return est.astype(np.float32)


def _chan_max(img: np.ndarray) -> np.ndarray:
    """Per-pixel max over the 3 colour channels (much faster than img.max(2))."""
    return np.maximum(np.maximum(img[..., 0], img[..., 1]), img[..., 2])


def _chan_min(img: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(img[..., 0], img[..., 1]), img[..., 2])


def _shrink(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fast area-average downscale (pyramid halving, then INTER_AREA)."""
    while img.shape[1] >= size[0] * 4:
        img = cv2.pyrDown(img)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _grow(mask: np.ndarray, radius_px: float, invert: bool = False, soft: bool = False):
    """Dilate a boolean mask by about radius_px, working at quarter resolution for speed. Returns uint8 0/1.

    soft=True also returns a float32 0..1 version with smooth edges (no quarter-resolution
    stair steps), which never exceeds the hard mask: (hard, soft).
    """
    h, w = mask.shape
    q = 4
    small = cv2.resize(mask.astype(np.uint8), (w // q, h // q), interpolation=cv2.INTER_AREA)
    k = max(3, int(2 * radius_px / q) | 1)
    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    hard = (1 - big) if invert else big
    if not soft:
        return hard
    s = small.astype(np.float32)
    s = 1.0 - s if invert else s
    s = cv2.GaussianBlur(s, (5, 5), 0)
    s = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    return hard, np.minimum(s, hard.astype(np.float32))


def vanish_mask(person: np.ndarray, width: int, hands=None) -> np.ndarray:
    """Soft mask (float32 0..1) of everything to replace: the person plus a feathered margin.

    hands: optional hand landmark arrays (n, 2) in pixels. Each hand's outline is added too, so
    fingers the person detector misses (often fingertips near the frame edge) still vanish.
    """
    h, w = person.shape
    q = 4
    small = cv2.resize(person, (w // q, h // q), interpolation=cv2.INTER_AREA)
    if hands:
        small = np.maximum(small, hand_cover(hands, (w // q, h // q), w))
    k = max(3, int(width * 0.026 / q)) | 1
    m = cv2.dilate((small > 0.2).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = np.maximum(m, small)
    blur = max(3, int(width * 0.012 / q)) | 1
    m = cv2.GaussianBlur(m, (blur * 2 + 1, blur * 2 + 1), 0)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def hand_cover(hands, size: tuple[int, int], width: int) -> np.ndarray:
    """float32 map at `size` (w, h): 1 on each hand, i.e. its landmark outline grown by HAND_COVER x
    its size (landmarks are joint centres; this reaches the edges of the fingers)."""
    s = size[0] / width
    cover = np.zeros((size[1], size[0]), np.float32)
    for pts in hands:
        pts = np.asarray(pts, np.float32).reshape(-1, 2) * s
        if len(pts) < 3:
            continue
        outside = np.ones(cover.shape, np.uint8)
        cv2.fillConvexPoly(outside, cv2.convexHull(pts).astype(np.int32), 0)
        dist = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
        cover[dist <= HAND_COVER * float(np.ptp(pts, axis=0).max())] = 1.0
    return cover


def edge_match(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Make the fill meet the live picture exactly where it is blended in. Works IN PLACE on
    `background` (float32) and returns it.

    The brightness ratio live/fill is measured in a thin band at the mask's edge, this frame,
    and spread smoothly inward ("push-pull"). The band starts inside the soft blend zone: the
    mask is padded well beyond you, so that part is still room, and matching there means the
    blend itself has nothing to blend between. Whatever the camera does around you (exposure,
    white balance, local tone mapping), the edge then has no step: no outline.
    """
    h, w = mask.shape
    q = EDGE_Q
    m = cv2.resize(mask, (w // q, h // q), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(m > 0.01)
    if len(ys) == 0:
        return background
    # Only the box around the mask matters (plus room for the band).
    k = 2 * max(1, round(w * 0.012 / q)) + 1      # band about 1.2% of the width thick
    pad = k + 2
    cy0, cy1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    cx0, cx1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    y0, y1, x0, x1 = cy0 * q, min(h, cy1 * q), cx0 * q, min(w, cx1 * q)
    m = m[cy0:cy1, cx0:cx1]
    size = (cx1 - cx0, cy1 - cy0)

    inside = (m > EDGE_MATCH_AT).astype(np.uint8)
    if not inside.any():
        inside = (m > 0.01).astype(np.uint8)
    ring = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    band = ((ring > 0) & (inside == 0)).astype(np.float32)
    if band.sum() < 10:
        return background
    bg_box = background[y0:y1, x0:x1]
    f = cv2.resize(frame[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(bg_box, size, interpolation=cv2.INTER_AREA)
    ratio = np.clip((f + 4.0) / (b + 4.0), 0.6, 1.6)
    corr = _push_pull(ratio, _edge_weights(np.log(ratio), band, w / q))
    bg_box *= cv2.resize(corr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return background


def _edge_weights(log_ratio: np.ndarray, band: np.ndarray, width_q: float) -> np.ndarray:
    """Band weights for edge_match, with spots that are not lighting left out.

    Lighting (exposure, tone mapping, a lamp) changes the ratio live/fill smoothly along the edge.
    Something wrong in the fill right at the edge (a leftover of an arm in the snapshot) makes a
    sharp, often coloured, local jump instead, and spreading that inward would tint or brighten the
    whole fill. So each spot is compared with the band around it (a robust local average, refined
    once without the outliers) and faded out when it is far off. A spot far off the exposure-matched
    snapshot outright is faded out too: when a big object fills most of the band, it is the local
    average, and only this catches it.
    """
    if band.sum() < 10:
        return band
    full = band
    lo, hi = EDGE_OUTLIER
    h, w_ = band.shape
    d = max(1, int(EDGE_LOCAL * width_q / 3))           # the local average is smooth: work 1/d smaller
    small = (max(1, w_ // d), max(1, h // d))
    sigma = max(0.8, EDGE_LOCAL * width_q / d)
    big = _chan_max(np.abs(log_ratio))
    band = band * np.clip((EDGE_MAX_LIGHT[1] - big) / (EDGE_MAX_LIGHT[1] - EDGE_MAX_LIGHT[0]), 0.0, 1.0)
    if band.sum() < max(10.0, 0.2 * full.sum()):
        band = full
    w = band
    for _ in range(2):
        num = cv2.resize(np.dstack([log_ratio * w[..., None], w]), small, interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(num, (0, 0), sigma)
        local = cv2.resize(num[..., :3] / (num[..., 3:] + 1e-6), (w_, h), interpolation=cv2.INTER_LINEAR)
        dev = _chan_max(np.abs(log_ratio - local))
        w = band * np.clip((hi - dev) / (hi - lo), 0.0, 1.0)
    return w if w.sum() >= max(10.0, 0.2 * full.sum()) else band


def composite(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """frame uint8, background float32, mask float32 0..1 -> uint8."""
    bg8 = np.clip(background, 0, 255).astype(np.uint8)
    return cv2.blendLinear(bg8, frame, mask, 1.0 - mask)
