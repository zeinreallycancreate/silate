"""One capture producer, one serialized model worker. Only mouth patches enter the queue."""

import os
import sys
from collections import deque
from dataclasses import dataclass, field
from queue import Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2

from engine import cleanup, words

from .config import ROOT, prepare
from .ranking import rank
from .speech import FPS, Calibration, Segment, adjust_light
from .tracking import Tracker


@dataclass
class Session:
    source: int | str
    continuous: bool
    external: bool
    calibration: Calibration | None = None
    stop: Event = field(default_factory=Event)
    cancel: Event = field(default_factory=Event)
    debug: Event = field(default_factory=Event)
    monitor: Event = field(default_factory=Event)
    latest: object = None
    samples: deque = field(default_factory=lambda: deque(maxlen=160))


def recognize(reader, patches, cfg, preview, log, inspect=None, interrupted=None):
    start = monotonic()
    if cfg.correct_light:
        corrected = adjust_light(patches)
        if corrected is not patches:
            log(f"Lighting correction  ·  mean {patches.mean():.0f} → {corrected.mean():.0f}")
        patches = corrected
    enc = reader.encode(patches, FPS)
    encoded = monotonic()
    log(
        f"Encoder  ·  {len(patches)} × 88 × 88 → {tuple(enc.shape)}  ·  {(encoded - start) * 1000:.0f} ms"
    )
    if preview:
        raw = reader.draft(enc, interrupted)
        return words.apply(raw.lower(), cfg.words)
    if inspect:
        import torch

        with torch.inference_mode():
            scores, ids = reader.ctc.log_softmax(enc.unsqueeze(0))[0].max(dim=-1)
            outputs = [
                (reader.token_list[i], p)
                for i, p in zip(ids.tolist(), scores.exp().tolist(), strict=True)
            ]
            if len(outputs) == len(patches):
                inspect(patches[:, 4:92, 4:92].copy(), outputs)
    guesses = rank(reader, enc, cfg, log)
    log(f"Beam {cfg.beam}  ·  {(monotonic() - encoded) * 1000:.0f} ms  ·  {len(guesses)} candidates")
    raw = guesses[0] if guesses else ""
    fixed = words.apply(raw.lower(), cfg.words)
    text = fixed[:1].upper() + fixed[1:]
    if raw and cfg.ollama:
        try:
            if not cleanup.available(cfg.ollama):
                raise RuntimeError("model unavailable")
            log(f"Local cleanup  ·  {cfg.ollama}")
            clean = cleanup.clean(fixed, model=cfg.ollama, words=cfg.words)
            text = words.apply(clean, cfg.words) or text
        except Exception as e:
            log(f"Keeping original text  ·  {e}")
    return text, guesses, round((monotonic() - start) * 1000)


def configure_camera(cap, width):
    # Many USB cameras can sustain HD at 30 fps only with MJPEG.
    if width > 640:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    for size in (width, 640) if width > 640 else (640,):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 if size == 640 else size * 9 // 16)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not 0 < cap.get(cv2.CAP_PROP_FPS) < 20:
            break
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


class Pipeline:
    def __init__(self, cfg, emit):
        self.cfg, self.emit = cfg, emit
        self.sensitivity = cfg.sensitivity
        self.reader = None
        self.queue = Queue(maxsize=5)
        self.busy = Event()
        self.closing = Event()
        self.downloading = Event()
        self.worker = Thread(target=self.decode, daemon=True)
        self.worker.start()

    def setup(self, download=False):
        self.queue.put((None, "load", download))

    def decode(self):
        while True:
            s, kind, data = self.queue.get()
            self.busy.set()
            try:
                if kind == "quit":
                    return
                if kind == "load":
                    self.load(data)
                elif kind != "done" and s.cancel.is_set():
                    continue
                elif kind == "done":
                    self.emit(s, "done", None)
                elif kind == "preview" and (s.stop.is_set() or not self.queue.empty()):
                    continue
                else:

                    def log(line, session=s):
                        self.emit(session, "log", line)

                    def inspection(frames, outputs, session=s):
                        self.emit(session, "inspection", (frames, outputs))

                    def interrupted(session=s):
                        return session.stop.is_set() or not self.queue.empty()

                    result = recognize(
                        self.reader,
                        data,
                        self.cfg,
                        kind == "preview",
                        log,
                        inspection if s.debug.is_set() else None,
                        interrupted,
                    )
                    del log, inspection, interrupted
                    if not s.cancel.is_set():
                        self.emit(s, kind, result)
            except Exception as e:
                self.emit(s, "setup_error" if s is None else "error", f"{type(e).__name__} · {e}")
            finally:
                self.busy.clear()
                self.queue.task_done()
                del data, s

    def load(self, download):
        def status(msg):
            if self.closing.is_set():
                raise InterruptedError("Shutting down")
            self.emit(None, "setup", msg)

        if download:
            self.downloading.set()
        try:
            present = prepare(status, download)
        finally:
            self.downloading.clear()
        if not present:
            self.emit(None, "missing", None)
            return
        status("Initializing face tracking")
        # Load the native runtime before the first shortcut, without opening a camera.
        Tracker().close()
        status("Loading Auto-AVSR")
        # The vendored ESPnet modules import one another by their upstream names.
        if str(ROOT / "engine") not in sys.path:
            sys.path.insert(0, str(ROOT / "engine"))
        import torch

        from engine.vsr import VisualSpeech

        torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4) // 2)))
        device = self.cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.reader = VisualSpeech(device, self.cfg.beam)
        self.emit(None, "ready", device.upper())

    def start(self, s):
        self.camera = Thread(target=self.capture, args=(s,), daemon=True)
        self.camera.start()

    def submit(self, s, segment, reason):
        patches = segment.patches()
        if patches is None:
            self.emit(s, "log", reason + "  ·  skipped, insufficient movement")
            return
        self.emit(s, "log", f"{reason}  ·  decoding {len(patches)} frames")
        try:
            self.queue.put_nowait((s, "final", patches))
        except Full:
            raise RuntimeError("Decoder backlog. Stop and try shorter phrases.") from None

    def capture(self, s):
        video = isinstance(s.source, str)
        cap = tracker = None
        segment = Segment()
        try:
            self.emit(s, "log", "Opening video" if video else f"Opening camera {s.source}")
            cap = cv2.VideoCapture(
                s.source, cv2.CAP_DSHOW if sys.platform == "win32" and not video else cv2.CAP_ANY
            )
            if not cap.isOpened():
                raise RuntimeError(
                    "Cannot open video"
                    if video
                    else "Camera unavailable. Check permissions and camera index."
                )
            if not video:
                configure_camera(cap, self.cfg.camera_width)
                self.emit(
                    s,
                    "log",
                    f"Camera mode  ·  {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} × {cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} at {cap.get(cv2.CAP_PROP_FPS):.0f} fps",
                )
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not 1 <= rate <= 240:
                rate = FPS
            tracker = Tracker()
            start = monotonic()
            times = deque(maxlen=30)
            i, seen = 0, None
            while not s.stop.is_set():
                ok, image = cap.read()
                if not ok:
                    if video and i:
                        break
                    raise RuntimeError("Video stream unavailable")
                if image.shape[1] > 1920:
                    image = cv2.resize(image, (1920, round(1920 * image.shape[0] / image.shape[1])))
                t = i / rate if video else monotonic() - start
                if video and s.stop.wait(max(0, t + start - monotonic())):
                    break
                i += 1
                t0 = monotonic()
                frame = tracker.track(image, t, s.debug.is_set() or s.monitor.is_set())
                frame.latency = (monotonic() - t0) * 1000
                times.append(t)
                frame.fps = (len(times) - 1) / max(0.001, t - times[0])
                if (frame.xyz is not None) != seen:
                    seen = frame.xyz is not None
                    self.emit(s, "log", "Face acquired" if seen else "Searching for a face")
                if s.calibration:
                    segment.measure(frame)
                    finished = s.calibration.add(frame)
                    s.latest = frame
                    if finished:
                        break
                    continue
                waiting = segment.onset is None
                segment.sensitivity = self.sensitivity
                segment.add(frame)
                if waiting and segment.onset is not None:
                    self.emit(s, "log", f"Speech detected  ·  {segment.onset:.2f} s")
                s.latest = frame
                s.samples.append((frame.motion, frame.opening))
                boundary = segment.boundary(t, s.continuous, self.cfg.pause_seconds)
                if boundary:
                    self.submit(s, segment, boundary)
                    segment = Segment()
                elif not self.busy.is_set() and self.queue.empty() and segment.ready_preview(t):
                    patches = segment.patches()
                    if patches is not None:
                        self.queue.put((s, "preview", patches))
            if not s.cancel.is_set() and not s.calibration:
                self.submit(s, segment, "Capture ended")
        except Exception as exc:
            self.emit(s, "error", str(exc))
        finally:
            if cap is not None:
                cap.release()
            try:
                if tracker is not None:
                    tracker.close()
            finally:
                self.emit(s, "closed", None)
                self.queue.put((s, "done", None))
