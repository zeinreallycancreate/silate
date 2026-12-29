"""Mouth-ROI extraction, matching Auto-AVSR's training-time preprocessing.

Input is a clip of grayscale frames plus four landmarks per frame, in image
pixels, y down: [image-left eye centre, image-right eye centre, nose base,
mouth centre] (or None where no face was found). The app gets these from
Apple's Vision framework. Each frame is similarity-warped so those points land
on the 68-point mean face, then a 96x96 patch is cut around the mouth.

Ported from Auto-AVSR's pipelines/detectors/*/video_process.py (Imperial
College London, Apache 2.0), minus scikit-image.
"""
import os

import numpy as np
import cv2

_MEAN_FACE = np.load(os.path.join(os.path.dirname(__file__), "20words_mean_face.npy"))
STABLE_REFERENCE = np.vstack([
    _MEAN_FACE[36:42].mean(0),  # image-left eye
    _MEAN_FACE[42:48].mean(0),  # image-right eye
    _MEAN_FACE[31:36].mean(0),  # nose base
    _MEAN_FACE[48:68].mean(0),  # mouth
]).astype(np.float32)

CROP = 96
WINDOW_MARGIN = 12


def interpolate(landmarks):
    """Fill frames with no face by linear interpolation; hold the ends."""
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if not valid:
        return None
    out = [None if lm is None else np.asarray(lm, np.float32) for lm in landmarks]
    for a, b in zip(valid, valid[1:]):
        for k in range(1, b - a):
            out[a + k] = out[a] + (out[b] - out[a]) * k / (b - a)
    out[: valid[0]] = [out[valid[0]]] * valid[0]
    out[valid[-1] + 1:] = [out[valid[-1]]] * (len(out) - valid[-1] - 1)
    return out


def mouth_rois(frames, landmarks):
    """frames: (T, H, W) uint8 grayscale. Returns (T, 96, 96) uint8, or None."""
    lms = interpolate(landmarks)
    if lms is None:
        return None
    T = len(frames)
    rois = np.zeros((T, CROP, CROP), np.uint8)
    half = WINDOW_MARGIN // 2
    prev_M = None
    for i, frame in enumerate(frames):
        # Temporal smoothing of the landmarks, re-centred on this frame.
        m = min(half, i, T - 1 - i)
        smooth = np.mean(lms[i - m: i + m + 1], axis=0)
        smooth += lms[i].mean(0) - smooth.mean(0)

        M, _ = cv2.estimateAffinePartial2D(smooth, STABLE_REFERENCE, method=cv2.LMEDS)
        if M is None:  # LMEDS can fail on degenerate points; reuse the last good warp
            M = prev_M if prev_M is not None else cv2.estimateAffinePartial2D(smooth, STABLE_REFERENCE)[0]
        prev_M = M
        warped = cv2.warpAffine(frame, M, (256, 256), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mouth = smooth[3] @ M[:, :2].T + M[:, 2]
        cx, cy = mouth
        y0 = int(round(np.clip(cy - CROP / 2, 0, 256 - CROP)))
        x0 = int(round(np.clip(cx - CROP / 2, 0, 256 - CROP)))
        rois[i] = warped[y0:y0 + CROP, x0:x0 + CROP]
    return rois


PAUSE_SECONDS = float(os.environ.get("SUPERLIPS_PAUSE", "0.7"))
# Motion = mean absolute difference between mouth crops 0.1 s apart, after
# removing each crop's mean brightness (camera exposure ramps up for the first
# few frames). Calibrated on silent mouthing with a FaceTime HD camera: about
# 8-20 while mouthing words, 2-5 with the mouth held still.
SPEAKING = float(os.environ.get("SUPERLIPS_SPEAKING", "8"))
STILL = float(os.environ.get("SUPERLIPS_STILL", "5"))
SPEECH_PAD = 0.4  # seconds kept either side of the movement


def motion(rois, fps):
    c = rois[:, 24:72, 16:80].astype(np.float32)
    c -= c.mean((1, 2), keepdims=True)
    g = max(1, int(round(fps * 0.1)))
    m = np.zeros(len(c), np.float32)
    if len(c) > g:
        m[g:] = np.abs(c[g:] - c[:-g]).mean((1, 2))
        m[:g] = m[g]
    k = max(1, int(fps * 0.2))
    return np.convolve(m, np.ones(k) / k, mode="same")


def speech_span(m, fps, min_seconds=0.3):
    """(first, last+1) frames of mouth movement, padded; None if the mouth
    barely moved. The model invents fluent sentences from a still mouth, so
    still stretches must never reach it."""
    moving = np.nonzero(m > SPEAKING)[0]
    if len(moving) < min_seconds * fps:
        return None
    pad = int(SPEECH_PAD * fps)
    return max(0, int(moving[0]) - pad), min(len(m), int(moving[-1]) + 1 + pad)


def first_pause(m, fps, min_speech=1.5):
    """Frame where the first pause after `min_speech` seconds of mouthing
    begins, or None (shorter phrases decode badly on their own). A pause
    is the mouth held still for PAUSE_SECONDS; it may already be over (a poll
    can take longer than the pause).

    The model's CTC blanks can't be used for this: on a clip that is still
    being recorded, it reports blank for the last word or so because it hasn't
    seen the rest of it yet."""
    need, run, spoke = int(PAUSE_SECONDS * fps), 0, 0
    for i, v in enumerate(m):
        if v > SPEAKING:
            spoke += 1
        run = run + 1 if v < STILL else 0
        if run >= need and spoke >= min_speech * fps:
            return i - run + 1
    return None
