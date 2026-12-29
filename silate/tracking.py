"""Frame coordinates use image pixels, positive y down, positive z away from viewer."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from engine.crop import STABLE_REFERENCE

from .config import MODELS

OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
ANCHORS = ([33, 133, 159, 145, 158, 153], [362, 263, 386, 374, 385, 380], [98, 97, 2, 326, 327], OUTER)


def topology():
    verts, faces = [], []
    for line in (Path(__file__).parent / "assets" / "face.obj").read_text().splitlines():
        parts = line.split()
        if line.startswith("v "):
            verts.append([float(v) for v in parts[1:]])
        if line.startswith("f "):
            faces.append([int(v.split("/")[0]) - 1 for v in parts[1:]])
    return np.array(verts) * [1, -1, -1], np.array(faces)


REFERENCE, TRIANGLES = topology()


@dataclass
class Frame:
    image: np.ndarray
    time: float
    xyz: np.ndarray | None = None
    scores: dict | None = None
    tongue: np.ndarray | None = None
    crop: np.ndarray | None = None
    motion: float = 0
    activity: float = 0
    speaking: bool = False
    opening: float = 0
    width: float = 0
    latency: float = 0
    fps: float = 0


def visible_tongue(image, inner):
    """Conservative colour cue inside the eroded inner lip polygon. Never infer hidden anatomy."""
    x, y, w, h = cv2.boundingRect(inner.astype(np.int32))
    if (
        w < 22
        or h < 7
        or h < 0.12 * w
        or x < 0
        or y < 0
        or y + h > len(image)
        or x + w > image.shape[1]
    ):
        return None
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [(inner - [x, y]).astype(np.int32)], 255)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=max(1, w // 42))
    b, g, r = cv2.split(image[y : y + h, x : x + w].astype(np.float32))
    red = (r > 60) & (r > 1.28 * g) & (r > 1.12 * b) & (b > 0.30 * r) & (g > 0.27 * r)
    mask[~red] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.045 * w * h or best[:, 0, 1].mean() < 0.38 * h:
        return None
    return best[:, 0] + [x, y]


class Tracker:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=(MODELS / "face_landmarker.task").read_bytes()
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self.model = vision.FaceLandmarker.create_from_options(options)
        self.recent = deque(maxlen=6)
        self.timestamp = -1

    def close(self):
        self.model.close()

    def track(self, image, when, debug):
        # Detect on a reduced copy, but sample the original pixels for the decoder.
        h, w = image.shape[:2]
        preview = (
            cv2.resize(image, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)
            if w > 800
            else image
        )
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        self.timestamp = max(self.timestamp + 1, round(when * 1000))
        result = self.model.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.timestamp
        )
        frame = Frame(image, when)
        if not result.face_landmarks:
            self.recent.clear()
            return frame
        points = np.array([(p.x * w, p.y * h, p.z * w) for p in result.face_landmarks[0]], np.float32)
        xy = points[:, :2]
        anchors = np.stack([xy[group].mean(0) for group in ANCHORS])
        width = float(np.linalg.norm(xy[61] - xy[291]))
        if width < 12 or (xy[OUTER] < 0).any() or (xy[OUTER] >= [w, h]).any():
            self.recent.clear()
            return frame
        # Causal version of the SuperLips mean-face alignment. A rolling shape
        # average stabilizes rotation/scale without delaying translation.
        self.recent.append(anchors)
        smooth = np.mean(self.recent, axis=0)
        smooth += anchors.mean(0) - smooth.mean(0)
        matrix, _ = cv2.estimateAffinePartial2D(smooth, STABLE_REFERENCE, method=cv2.LMEDS)
        if matrix is None:
            return frame
        matrix[:, 2] = 48 - matrix[:, :2] @ smooth[3]
        frame.crop = cv2.warpAffine(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), matrix, (96, 96))
        frame.width = width
        frame.opening = float(np.linalg.norm(xy[13] - xy[14])) / width
        frame.xyz = points
        if debug:
            frame.scores = {s.category_name: s.score for s in result.face_blendshapes[0]}
            if frame.opening > 0.08:
                frame.tongue = visible_tongue(image, xy[INNER])
        return frame
