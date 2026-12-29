from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from engine import words
from silate import config
from silate.pipeline import Pipeline, Segment, Session, recognize
from silate.tracking import INNER, OUTER, REFERENCE, TRIANGLES, Frame, visible_tongue


def test_switch_is_opt_in_and_validated(tmp_path):
    path = tmp_path / "settings.toml"
    assert not config.Config().studio
    path.write_text("[internal]\nstudio = true\n", encoding="utf8")
    assert config.load(path).studio
    for bad in ('[internal]\nstudio="false"', '[capture]\nhotkey="a"', "[recognition]\nbeam=-4"):
        path.write_text(bad, encoding="utf8")
        with pytest.raises(ValueError):
            config.load(path)


def test_verified_download_and_resume(tmp_path, monkeypatch):
    payload = b"known data"
    monkeypatch.setattr(config, "MODELS", tmp_path)
    monkeypatch.setattr(config, "FILES", {"test": ("https://example.org", sha256(payload).hexdigest())})
    assert not config.prepare(print)
    (tmp_path / "test.part").write_bytes(payload[:3])

    def resume(req, timeout):
        assert req.get_header("Range") == "bytes=3-"
        stream = BytesIO(payload[3:])
        stream.status = 206
        return stream

    monkeypatch.setattr(config.urllib.request, "urlopen", resume)
    assert config.prepare(print, True)
    assert (tmp_path / "test").read_bytes() == payload
    assert config.prepare(print)


def test_mesh_and_tongue():
    assert REFERENCE.shape == (468, 3)
    assert TRIANGLES.max() < 468 and TRIANGLES.min() == 0
    assert len(set(INNER + OUTER)) == 40
    bgr = np.zeros((60, 120, 3), np.uint8)
    inner = np.array([[10, 10], [110, 10], [110, 50], [10, 50]])
    bgr[:9, :] = [75, 70, 160]
    assert visible_tongue(bgr, inner) is None
    bgr[30:48, 36:80] = [75, 70, 160]
    outline = visible_tongue(bgr, inner)
    assert outline[:, 1].min() >= 30 and outline[:, 0].max() < 80
    assert visible_tongue(bgr, inner * np.array([1, 0.1])) is None


def test_still_gate_pause_and_resampling():
    s = Segment()
    still = np.full((96, 96), 120, np.uint8)
    for i in range(32):
        s.add(Frame(still, i / 30, crop=still))
    assert s.patches() is None
    assert s.boundary(1.1, True, 0.85) is None
    rng = np.random.default_rng(123)
    for i in range(32, 62):
        s.add(Frame(still, i / 30, crop=rng.integers(0, 255, (96, 96), np.uint8)))
    assert s.patches().shape[1:] == (96, 96)
    assert len(s.patches()) < 50
    for i in range(62, 100):
        s.add(Frame(still, i / 30, crop=still))
    assert s.boundary(3.31, True, 0.85) == "Pause detected"
    assert s.boundary(3.31, False, 0.85) is None
    assert s.boundary(4, False, 0.85) == "Face lost"


def test_custom_words_and_candidate_order():
    assert words.apply("dex", ["Tex"]) == "Tex"

    class Reader:
        def encode(self, patches, fps):
            assert fps == 25
            return np.zeros((len(patches), 768))

        def candidates(self, encoded, count, *, visual_focus=False):
            assert count == 10
            return [("HI DEX", -1), ("HIGH DECKS", -4)]

    text, options, _ = recognize(
        Reader(), np.zeros((1, 96, 96), np.uint8), config.Config(words=("Tex",)), False, print
    )
    assert text == "Hi Tex"
    assert options[0] == "HI DEX"


def test_cancel_discards_prediction_and_completes():
    events = []
    p = Pipeline(config.Config(), lambda s, k, d: events.append(k))
    session = Session(0, False, True)
    session.cancel.set()
    for kind in ("preview", "final", "done", "quit"):
        p.queue.put((session, kind, None))
    p.worker.join(3)
    assert not p.worker.is_alive()
    assert events == ["done"]


def test_model_modules_import():
    import sys

    sys.path.insert(0, str(config.ROOT / "engine"))
    from engine.vsr import VisualSpeech

    x = VisualSpeech.to_tensor(np.zeros((30, 96, 96), np.uint8), 30)
    assert tuple(x.shape) == (1, 25, 88, 88)


def test_rejects_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS", tmp_path)
    monkeypatch.setattr(
        config, "FILES", {"test": ("https://example.org", sha256(b"original").hexdigest())}
    )

    def corrupt(req, timeout):
        stream = BytesIO(b"damaged")
        stream.status = 200
        return stream

    monkeypatch.setattr(config.urllib.request, "urlopen", corrupt)
    with pytest.raises(ValueError, match="Checksum"):
        config.prepare(print, True)
    assert list(tmp_path.iterdir()) == []


def test_real_replay():
    """Opt-in integration test with locally installed models and a speech video."""
    import os
    from threading import Event

    path = os.getenv("SILATE_TEST_VIDEO")
    if not path:
        pytest.skip("Set SILATE_TEST_VIDEO to a local clip of a speaking face")
    events = []
    done = Event()

    def emit(session, kind, value):
        events.append((kind, value))
        if kind == "done":
            done.set()

    p = Pipeline(config.Config(), emit)
    p.load(False)
    assert p.reader is not None
    s = Session(path, False, False)
    s.debug.set()
    p.start(s)
    assert done.wait(120)
    p.queue.put((None, "quit", None))
    p.worker.join(5)
    assert not [value for kind, value in events if kind == "error"]
    assert any(value[0] for kind, value in events if kind == "final")
    frames, tokens = next(value for kind, value in events if kind == "inspection")
    assert frames.shape == (len(tokens), 88, 88)


def test_calibration_never_submits_frames(monkeypatch):
    import silate.pipeline as pipeline
    from silate.speech import Calibration

    class Camera:
        released = False

        def isOpened(self):
            return True

        def get(self, prop):
            return 25

        def read(self):
            return True, np.zeros((96, 96, 3), np.uint8)

        def release(self):
            self.released = True

    class FakeTracker:
        def track(self, image, t, debug):
            return Frame(
                image, t, xyz=REFERENCE, crop=image[:, :, 0], opening=0.1 * (1 + np.sin(12 * t))
            )

        def close(self):
            pass

    camera = Camera()
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda *args: camera)
    monkeypatch.setattr(pipeline, "configure_camera", lambda *args: None)
    monkeypatch.setattr(pipeline, "Tracker", FakeTracker)
    times = iter(np.arange(0, 30, 1 / 75))
    monkeypatch.setattr(pipeline, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        Segment, "measure", lambda self, f: setattr(f, "activity", 0.2 if f.time < 3 else 0.85)
    )
    events = []
    p = Pipeline(config.Config(), lambda s, k, d: events.append(k))
    s = Session(0, False, False, calibration=Calibration())
    p.capture(s)
    p.queue.put((None, "quit", None))
    p.worker.join(3)
    assert s.calibration.result == 1.63
    assert events[-2:] == ["closed", "done"] and camera.released
    assert not {"final", "preview", "inspection", "error"}.intersection(events)
