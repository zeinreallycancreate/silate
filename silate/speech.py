"""Detect articulation in capture time, then resample confirmed phrases once."""

from collections import deque

import cv2
import numpy as np

FPS = 25
PAD = 0.4


def lip_shape(points):
    """Dimensionless distances make the detector insensitive to translation, roll and scale."""
    if points is None:
        return None
    xy = points[:, :2]

    def distance(a, b):
        return float(np.linalg.norm(xy[a] - xy[b]))

    width = distance(61, 291)
    eye_span = distance(33, 263)
    if min(width, eye_span) < 1:
        return None
    gap = (distance(81, 178) + distance(13, 14) + distance(311, 402)) / 3
    return gap / width, distance(0, 17) / width, width / eye_span


def evidence(motion, shape, earlier):
    """One is the onset threshold. Require actual image change alongside landmark motion."""
    if shape is None or earlier is None:
        return motion / 8
    gap, height, width = (abs(x - y) for x, y in zip(shape, earlier, strict=True))
    deformation = max((0.72 * gap + 0.28 * height) / 0.033, width / 0.05)
    # Texture can support a small movement. Large global changes alone cannot start speech.
    return min(motion / 1.3, max(deformation, min(motion / 7, deformation * 1.5)))


def adjust_light(rois):
    """One bounded transform for the whole phrase, avoiding per-frame exposure flicker."""
    center = rois[:, 4:92, 4:92]
    mean = float(center.mean())
    gain = min(3.0, max(1.0, 25 / max(float(center.std()), 1.0)))
    target = min(143.0, max(106.0, mean))
    if gain == 1 and mean == target:
        return rois
    lut = np.clip((np.arange(256) - mean) * gain + target, 0, 255).round().astype(np.uint8)
    return lut[rois]


class Calibration:
    """Measure unscaled motion at rest and while articulating, without decoding."""

    def __init__(self):
        self.start = None
        self.rest = []
        self.speech = []
        self.openings = []
        self.prompt = "Center your face and relax your lips"
        self.result = None

    def add(self, frame):
        if frame.time >= 20:
            self.prompt = "Tracking timed out. Move closer and try again."
            return True
        if frame.crop is None:
            self.start = None
            self.rest.clear()
            self.speech.clear()
            self.openings.clear()
            self.prompt = "Center your face to start calibration"
            return False
        if self.start is None:
            self.start = frame.time
        elapsed = frame.time - self.start
        if elapsed < 2.5:
            self.prompt = f"Relax your lips  ·  {2.5 - elapsed:.1f} s"
            if elapsed >= 0.7:
                self.rest.append(frame.activity)
        elif elapsed < 7:
            self.prompt = (
                f"Mouth “Please tell me what time we should meet today”  ·  {7 - elapsed:.1f} s"
            )
            if elapsed >= 3:
                self.speech.append(frame.activity)
                self.openings.append(frame.opening)
        else:
            self.finish()
            return True
        return False

    def finish(self):
        if len(self.rest) < 15 or len(self.speech) < 35:
            self.prompt = "Too few frames. Check lighting and frame rate, then retry."
            return
        # Keep the onset threshold above typical resting jitter and below
        # deliberate movement. Refuse to guess if the two overlap too much.
        floor = float(np.percentile(self.rest, 95)) * 1.25
        active = float(np.percentile(self.speech, 65))
        # A moving head can score above a very quiet baseline. Check that
        # the mouth itself opened and closed over the practice sentence.
        gap_range = np.ptp(np.percentile(self.openings, [5, 95]))
        if gap_range < 0.045 or active < max(0.6, floor + 0.18) or floor > 1 / 0.6:
            self.prompt = "Movement was unclear. Keep still first, then mouth the sentence."
            return
        threshold = max(floor, min(1.0, active * 0.72))
        self.result = round(min(1.8, 1 / threshold), 2)
        self.prompt = f"Calibrated to {self.result:.2f}× until restart"


class Segment:
    """Idle frames form a rolling lead-in. A phrase starts after sustained mouth activity."""

    def __init__(self, sensitivity=1.0):
        self.sensitivity = sensitivity
        self.frames = deque()
        self.previous = deque()
        self.hits = deque()
        self.onset = None
        self.last_motion = None
        self.last_seen = None
        self.last_preview = None

    def measure(self, f):
        if f.crop is None:
            self.previous.clear()
            if self.onset is None:
                self.hits.clear()
            return
        t = f.time
        # Reject sensor noise and uniform brightness changes before measuring motion.
        roi = cv2.GaussianBlur(f.crop[24:72, 16:80], (3, 3), 0).astype(np.float32)
        roi -= roi.mean()
        shape = lip_shape(f.xyz)
        while len(self.previous) > 1 and self.previous[1][0] <= t - 0.21:
            self.previous.popleft()
        if self.previous and t - self.previous[-1][0] < 0.25:
            recent = next(
                (item for item in reversed(self.previous) if t - item[0] >= 0.09),
                self.previous[0],
            )
            _, old, last_shape = recent
            f.motion = float(np.abs(roi - old).mean())
            # Dim images can have very little texture. Only amplify the image gate
            # when we can also check deformation against the face geometry.
            gain = min(2.0, max(1.0, 16 / max(1.0, float(roi.std())))) if shape else 1
            fast = evidence(f.motion * gain, shape, last_shape)
            activity = fast
            then, older, old_shape = self.previous[0]
            if shape and old_shape and 0.18 <= t - then < 0.31 and fast > 0.3:
                # A longer baseline accumulates slow movements. Require recent
                # motion too, so one sudden change cannot hold the gate open.
                change = float(np.abs(roi - older).mean())
                slow = evidence(change * gain, shape, old_shape)
                activity = max(fast, min(slow * 0.8, fast * 2))
            f.activity = activity * self.sensitivity
        self.previous.append((t, roi, shape))

    def add(self, f):
        self.measure(f)
        if f.crop is None:
            return
        t = f.time
        self.frames.append((t, f.crop))
        if self.onset is None:
            # Count elapsed motion rather than frames. Isolated blinks or camera jolts expire.
            while self.hits and t - self.hits[0][0] > 0.95:
                self.hits.popleft()
            if f.activity >= 1 and self.last_seen is not None:
                self.hits.append((t, min(0.08, t - self.last_seen)))
            if len(self.hits) >= 3 and sum(dt for _, dt in self.hits) >= 0.175:
                self.onset = self.hits[0][0]
                self.last_motion = t
            keep = (self.hits[0][0] if self.hits else t) - PAD
            while self.frames[0][0] < keep:
                self.frames.popleft()
        if self.onset is not None:
            if f.activity >= 0.72:
                self.last_motion = t
            f.speaking = t - self.last_motion < 0.2
        self.last_seen = t

    def boundary(self, now, continuous, pause):
        if not self.frames:
            return None
        if now - self.last_seen > 0.45:
            return "Face lost"
        if self.onset is None:
            return None
        if now - self.onset >= 12 or len(self.frames) >= 720:
            return "Segment limit"
        if continuous and now - self.last_motion >= pause:
            return "Pause detected"
        if continuous and now - self.onset >= 9 and now - self.last_motion >= 0.32:
            return "Phrase break"

    def ready_preview(self, now):
        if self.onset is None or now - self.onset < 1.4 or now - self.last_motion > 0.25:
            return False
        if self.last_preview is not None and now - self.last_preview < 1.45:
            return False
        self.last_preview = now
        return True

    def patches(self):
        if self.onset is None or len(self.frames) < 5:
            return None
        ts, frames = zip(*self.frames, strict=True)
        end = min(ts[-1], self.last_motion + PAD)
        if end - ts[0] < 0.32:
            return None
        grid = np.arange(ts[0], end + 0.01, 1 / FPS)
        idx = np.searchsorted((np.array(ts[1:]) + ts[:-1]) / 2, grid)
        return np.stack([frames[i] for i in idx])
