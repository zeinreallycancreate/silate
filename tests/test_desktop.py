import os
from threading import Thread
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import silate.app as gui
from silate.config import Config, load
from silate.instance import Instance
from silate.pipeline import Session
from silate.tracking import REFERENCE, Frame


def wait_for(app, predicate):
    deadline = monotonic() + 2
    while not predicate() and monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)
    return predicate()


def send_in_background(app, instance, command):
    result = []
    thread = Thread(target=lambda: result.append(instance.send(command)), daemon=True)
    thread.start()
    assert wait_for(app, lambda: bool(result))
    thread.join(timeout=1)
    assert not thread.is_alive()
    return result[0]


def test_instance_reads_toggle_command():
    class Socket:
        def __init__(self):
            self.command = b"toggle"
            self.closed = False

        def read(self, size):
            assert size == 16
            return self.command

        def disconnectFromServer(self):
            self.closed = True

    events = []
    instance = Instance()
    instance.window = SimpleNamespace(trigger=events.append)
    socket = Socket()

    instance.read(socket)
    assert socket.closed and events == ["press", "release"]


def test_window_switch_shortcuts_and_debug(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui.Pipeline, "setup", lambda self: None)
    monkeypatch.setattr(gui.Pipeline, "start", lambda self, s: None)
    monkeypatch.setattr(gui.QSystemTrayIcon, "isSystemTrayAvailable", lambda: False)
    path = tmp_path / "settings.toml"
    path.write_text("[internal]\nstudio=true\n")
    monkeypatch.setattr(gui, "SETTINGS", path)
    monkeypatch.setattr(gui, "load", lambda: load(path))
    w = gui.App(Config(hotkey="off"))
    w.show()
    w.model_event("ready", "CPU")
    assert not w.open.isVisible()
    w.reload()
    assert w.debug and w.open.isVisible()
    assert not w.grab().isNull()
    w.trigger("press")
    w.trigger("release")
    s = w.session
    assert s.debug.is_set() and s.continuous and s.external
    f = Frame(
        np.zeros((300, 300, 3), np.uint8),
        1.0,
        xyz=np.vstack([REFERENCE, np.zeros((10, 3))]) * 10 + 150,
        scores={"jawOpen": 0.2},
        crop=np.zeros((96, 96), np.uint8),
        width=50,
    )
    s.latest = f
    w.refresh()
    w.studio.freeze.click()
    s.latest = Frame(f.image, 2.0)
    w.refresh()
    assert w.studio.views["camera"].frame is f
    w.tabs.setCurrentIndex(2)
    w.studio.update_numbers()
    assert w.studio.landmarks.blockCount() == 479
    assert not w.grab().isNull()
    w.abort()
    w.handle(s, "final", ("stale", [], 10))
    w.handle(s, "done", None)
    assert w.session is None and not w.transcript.toPlainText()
    w.handle(Session(0, True, False), "final", ("old", [], 15))
    assert not w.transcript.toPlainText()
    w.inspector.inspect(np.zeros((2, 88, 88), np.uint8), [("<blank>", 0.95), ("word", 0.85)])
    assert w.inspector.slider.value() == 1
    assert "85.0%" in w.inspector.token.text()
    path.write_text("[internal]\nstudio=false\n")
    w.stamp = None
    w.reload()
    assert not w.debug and w.inspector.frames is None
    instance = Instance()
    instance.name = "silate-test-" + uuid4().hex
    assert instance.start(w)
    connections = []
    instance.server.newConnection.connect(lambda: connections.append(True))
    assert send_in_background(app, instance, "toggle")
    assert wait_for(app, lambda: w.session and w.session.continuous), (
        f"ready={w.ready}, connections={len(connections)}, "
        f"pending={instance.server.hasPendingConnections()}, events={w.events.toPlainText()}"
    )
    assert send_in_background(app, instance, "cancel")
    assert wait_for(app, lambda: w.session.cancel.is_set())
    w.handle(w.session, "done", None)
    instance.server.close()
    w.shutdown()
    w.hide()
    w.deleteLater()


def test_monitor_and_alternatives(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui.Pipeline, "setup", lambda self: None)
    monkeypatch.setattr(gui.Pipeline, "start", lambda self, s: None)
    monkeypatch.setattr(gui.QSystemTrayIcon, "isSystemTrayAvailable", lambda: False)
    w = gui.App(Config(hotkey="off"))
    w.show()
    w.model_event("ready", "CPU")
    w.mouth.click()
    monitor = w.monitor
    assert monitor.isVisible() and monitor.isWindow() and not w.debug
    assert w.session is None
    monitor.run.click()
    s = w.session
    assert s.monitor.is_set() and not s.debug.is_set()
    monitor.sensitivity.setValue(135)
    assert w.engine.sensitivity == 1.35
    monitor.reset.click()
    assert w.engine.sensitivity == 1
    f = Frame(np.zeros((480, 640, 3), np.uint8), 1.0, xyz=REFERENCE * 20 + [320, 240, 0], width=90)
    s.latest = f
    w.refresh()
    monitor.ids.click()
    assert not monitor.grab().isNull()
    assert monitor.canvas.frame is f
    monitor.freeze.click()
    monitor.face.click()
    s.latest = Frame(f.image, 2.0)
    w.refresh()
    assert monitor.canvas.frame is f and not monitor.canvas.close_up
    monitor.freeze.click()
    assert monitor.canvas.frame is s.latest
    monitor.close()
    assert monitor.canvas.frame is None and not s.monitor.is_set() and not s.stop.is_set()
    w.handle(s, "final", ("The cat", ["THE CAT", "THE HAT"], 100))
    w.handle(s, "done", None)
    assert w.alternatives.isVisible()
    assert [m.cursor.selectedText() for m in w.transcript.extraSelections()] == ["cat"]
    w.choices.actions()[1].trigger()
    assert w.transcript.toPlainText() == "The hat"
    w.transcript.setPlainText("My edit")
    assert not w.alternatives.isVisible()
    assert not w.transcript.extraSelections()
    w.choices.actions()[0].trigger()
    assert w.transcript.toPlainText() == "My edit"
    w.shutdown()
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_guided_calibration(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui.Pipeline, "setup", lambda self: None)
    monkeypatch.setattr(gui.Pipeline, "start", lambda self, s: None)
    monkeypatch.setattr(gui.QSystemTrayIcon, "isSystemTrayAvailable", lambda: False)
    w = gui.App(Config(hotkey="off"))
    w.show()
    w.model_event("ready", "CPU")
    w.mouth.click()
    monitor = w.monitor
    monitor.calibrate.click()
    s = w.session
    assert not s.external and s.calibration and monitor.guide.isVisible()
    assert not monitor.calibrate.isEnabled() and not monitor.sensitivity.isEnabled()
    s.calibration.result = 1.25
    s.calibration.prompt = "Calibrated"
    w.handle(s, "closed", None)
    w.handle(s, "done", None)
    assert monitor.sensitivity.value() == 125 and w.engine.sensitivity == 1.25
    assert monitor.guide.isVisible() and monitor.guide.text() == "Calibrated"
    assert monitor.calibrate.isEnabled()
    monitor.calibrate.click()
    s = w.session
    monitor.close()
    assert s.cancel.is_set() and s.stop.is_set()
    s.calibration.result = 0.7
    w.handle(s, "done", None)
    assert w.engine.sensitivity == 1.25
    w.shutdown()
    w.hide()
    w.deleteLater()
    app.processEvents()
