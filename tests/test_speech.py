import cv2
import numpy as np
import pytest

from engine import crop
from silate.pipeline import configure_camera
from silate.ranking import prefer_vocabulary
from silate.speech import Segment, adjust_light, evidence, lip_shape
from silate.tracking import REFERENCE, Frame


def sample(t, gap, flicker=0):
    # Faint, moving inner lip in a dim crop. Old pixel-only gating misses these frames.
    xyz = REFERENCE.copy() * 18 + 150
    width = np.linalg.norm(xyz[61, :2] - xyz[291, :2])
    for i in (14, 178, 402, 17):
        xyz[i, 1] += gap * width
    image = np.full((96, 96), 45 + flicker, np.uint8)
    image[37 : 50 + round(gap * 65), 20:76] -= 17
    return Frame(image, t, xyz=xyz, crop=image)


@pytest.mark.parametrize("rate", [15, 25, 30, 60])
def test_dim_articulation_is_detected_and_padded(rate):
    s = Segment()
    raw = []
    for i in range(rate * 3):
        t = i / rate
        f = sample(t, 0.15 * (1 + np.sin(6 * np.pi * t)) if 1 <= t < 2 else 0)
        s.add(f)
        raw.append(f.crop)
    assert crop.speech_span(crop.motion(np.stack(raw), rate), rate) is None
    assert s.boundary(3, True, 0.75) == "Pause detected"
    assert s.boundary(3, False, 0.75) is None
    out = s.patches()
    assert out is not None and 37 <= len(out) <= 53
    assert np.array_equal(out[0], raw[0]) and np.array_equal(out[-1], raw[-1])


def test_scale_roll_and_noise_are_not_articulation():
    s = Segment()
    rng = np.random.default_rng(9)
    for i in range(375):
        f = sample(i / 25, 0, 25 * (i % 2))
        f.xyz[:, :2] = cv2.transform(
            f.xyz[None, :, :2], cv2.getRotationMatrix2D((150, 150), i, 1 + 0.1 * np.sin(i))
        )[0]
        f.crop = (f.crop + rng.normal(0, 6, f.crop.shape)).clip(0, 255).astype("uint8")
        s.add(f)
    assert not s.onset and s.patches() is None
    assert len(s.frames) <= 12
    assert s.boundary(15, True, 0.8) is None
    assert s.boundary(16, True, 0.8) == "Face lost"


def test_sensitivity_and_single_flash():
    change = evidence(3, lip_shape(sample(0, 0.03).xyz), lip_shape(sample(0, 0).xyz))
    assert change < 1 < change * 1.25
    s = Segment()
    for i in range(50):
        s.add(sample(i / 25, 0.2 if i == 25 else 0))
    assert s.patches() is None


def test_lighting_transform_is_stable_across_time():
    f = sample(0, 0).crop
    seq = np.stack([f, f + 10, f])
    result = adjust_light(seq)
    assert result.shape == seq.shape and result.dtype == np.uint8
    assert result.mean() > seq.mean() and result.std() > seq.std()
    assert np.array_equal(result[0], result[2])
    assert np.all(result[1] > result[0])
    good = np.tile(np.arange(40, 232, 2, dtype=np.uint8), (10, 96, 1))
    assert adjust_light(good) is good


def test_prefer_custom_terms_only_in_close_hypotheses():
    ranked = [("I SEE HIM", -8.0), ("I SEE TIM", -8.6), ("I SEE TOM", -14)]
    assert prefer_vocabulary(ranked, ["Tim"])[0][0] == "I SEE TIM"
    assert prefer_vocabulary(ranked, ["Tom"])[0][0] == "I SEE HIM"
    assert prefer_vocabulary(ranked, ["im"])[0][0] == "I SEE HIM"


def test_slow_camera_falls_back_to_vga():
    class Camera:
        def __init__(self):
            self.props = {}

        def set(self, k, v):
            self.props[k] = v

        def get(self, k):
            return 10 if self.props[cv2.CAP_PROP_FRAME_WIDTH] > 640 else 30

    camera = Camera()
    configure_camera(camera, 1280)
    assert camera.props[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert camera.props[cv2.CAP_PROP_FRAME_HEIGHT] == 480


@pytest.mark.parametrize("rate", [15, 25, 30, 60])
def test_gradual_quiet_speech(rate):
    s = Segment()
    for i in range(3 * rate):
        t = i / rate
        gap = 0.036 * (1 - np.cos(2 * np.pi * t)) if 0.5 < t < 2.5 else 0
        f = sample(t, gap)
        # Low contrast and small movements. Only the longer comparison sees a full change.
        f.crop = cv2.GaussianBlur(f.crop, (5, 5), 1)
        s.add(f)
    assert s.patches() is not None
    assert s.onset < 1
    assert s.last_motion > 2


def test_split_long_utterance_at_quiet_boundary():
    s = Segment()
    for i in range(250):
        t = i / 25
        s.add(sample(t, 0.15 * (1 + np.sin(6 * np.pi * t))))
        assert s.boundary(t, True, 0.85) is None
    for i in range(250, 263):
        s.add(sample(i / 25, 0))
    assert s.boundary(10.48, True, 0.85) == "Phrase break"
    assert s.boundary(10.48, False, 0.85) is None


def test_long_tracking_gap_cannot_combine_two_false_starts():
    s = Segment()
    for i in range(18):
        if i in range(5, 12):
            s.add(Frame(None, i / 25))
        else:
            s.add(sample(i / 25, 0.20 if i in (2, 3, 4, 14, 15, 16, 17) else 0))
    assert s.onset is None


@pytest.mark.parametrize(
    "rest, speaking, expected", [(0.2, 0.85, 1.63), (1, 2, 0.8), (0.4, 0.45, None), (0, 0, None)]
)
def test_calibration_tracks_noise_and_speech(rest, speaking, expected):
    from silate.speech import Calibration

    c = Calibration()
    for i in range(176):
        frame = Frame(
            None, i / 25, crop=np.empty(1), opening=0.1 * (i % 2), activity=rest if i < 65 else speaking
        )
        assert c.add(frame) == (i == 175)
    assert c.result == expected


def test_calibration_restarts_after_lost_face_and_times_out():
    from silate.speech import Calibration

    c = Calibration()
    for i in range(90):
        c.add(Frame(None, i / 25, crop=np.empty(1), activity=0.2))
    assert c.rest and c.speech
    assert not c.add(Frame(None, 4))
    assert not c.rest and not c.speech
    assert c.add(Frame(None, 20))
    assert c.result is None


def test_calibration_ignores_head_motion_with_still_lips():
    from silate.speech import Calibration

    c = Calibration()
    for i in range(176):
        c.add(
            Frame(
                None, i / 25, crop=np.empty(1), opening=0.01 * (i % 2), activity=0.1 if i < 65 else 0.7
            )
        )
    assert c.result is None
