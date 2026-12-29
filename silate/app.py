import re
from time import monotonic, strftime

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QSystemTrayIcon, QTextEdit

from . import desktop
from .config import SETTINGS, load
from .pipeline import Pipeline, Session
from .ranking import differences
from .speech import Calibration
from .window import Window


class App(Window):
    received = Signal(object, str, object)
    shortcut_event = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.session = None
        self.shortcut = None
        self.ready = False
        self.pressed = None
        self.stamp = None
        self.loading = True
        self.device = ""
        self.tray = None
        self.last = None
        self.mode(cfg.studio)
        self.received.connect(self.handle)
        self.shortcut_event.connect(self.trigger)
        self.monitor.visibility.connect(self.monitor_visibility)
        self.monitor.run.setEnabled(False)
        self.monitor.calibrate.setEnabled(False)
        self.monitor.calibrate.clicked.connect(lambda: self.begin(self.cfg.camera, calibrate=True))
        self.run.clicked.connect(self.action)
        self.open.clicked.connect(self.choose)
        self.cancel.clicked.connect(self.abort)
        self.clear.clicked.connect(self.reset)
        self.copy.clicked.connect(self.copy_output)
        self.transcript.textChanged.connect(self.clear_comparison)
        self.esc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.esc.activated.connect(self.abort)
        self.run.setEnabled(False)
        self.open.setEnabled(False)
        self.hint.setText("Local only  ·  No audio")
        self.footer.setText("English   /   Visual dictation")
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = QSystemTrayIcon(self.windowIcon(), self)
            self.tray.setToolTip("Silate")
            menu = QMenu(self)
            menu.addAction("Show Silate", self.reveal)
            self.tray_action = menu.addAction("Start dictation", self.tray_toggle)
            self.tray_action.setEnabled(False)
            menu.addAction("Cancel dictation", self.abort)
            menu.addAction("Quit", QApplication.quit)
            self.tray.setContextMenu(menu)
            self.tray.activated.connect(
                lambda reason: self.reveal() if reason == QSystemTrayIcon.Trigger else None
            )
            self.tray.show()
        self.engine = Pipeline(cfg, self.received.emit)
        self.monitor.sensitivity.setValue(round(cfg.sensitivity * 100))
        self.monitor.sensitivity.valueChanged.connect(self.set_sensitivity)
        self.monitor.reset.clicked.connect(
            lambda: self.monitor.sensitivity.setValue(round(cfg.sensitivity * 100))
        )
        self.engine.setup()
        self.tick = QTimer(self)
        self.tick.timeout.connect(self.refresh)
        self.tick.start(34)
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.reload)
        self.watch.start(650)
        self.numbers = QTimer(self)
        self.numbers.timeout.connect(self.studio.update_numbers)
        self.numbers.start(180)
        QApplication.instance().aboutToQuit.connect(self.shutdown)

    def set_sensitivity(self, value):
        self.engine.sensitivity = value / 100
        self.monitor.guide.hide()

    def monitor_visibility(self, visible):
        if self.session:
            if visible:
                self.session.monitor.set()
                self.monitor.render(self.session.latest)
            else:
                self.session.monitor.clear()
                if self.session.calibration:
                    self.abort()

    def log(self, msg):
        self.events.appendPlainText(strftime("%H:%M:%S") + "    " + msg)

    def report(self, msg):
        self.status.setText(msg)
        self.status.setToolTip(msg)
        if self.session and self.session.external and not self.session.cancel.is_set():
            self.show_overlay(msg)

    def reveal(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def reload(self):
        try:
            stamp = SETTINGS.stat().st_mtime_ns
            if self.stamp == stamp:
                return
            self.stamp = stamp
            cfg = load()
        except (OSError, TypeError, ValueError) as e:
            self.notice.setText(f"Settings error · {e}")
            self.notice.show()
            return
        if cfg.studio != self.debug:
            self.mode(cfg.studio)
            if self.session:
                (self.session.debug.set if cfg.studio else self.session.debug.clear)()
            self.studio.render(None, [])
            self.normal.frame = None
            self.normal.update()
            self.last = None
            if cfg.studio:
                self.reveal()
        if self.ready:
            self.notice.setVisible(False)
            if any(getattr(cfg, k) != getattr(self.cfg, k) for k in vars(cfg) if k != "studio"):
                self.notice.setText("Restart Silate to apply other settings.")
                self.notice.show()

    def reset(self):
        self.transcript.clear()
        self.inspector.clear()
        self.guesses.clear()
        self.timing.clear()
        self.events.clear()
        self.studio.render(None, [])
        self.studio.scores.clear()
        self.studio.landmarks.clear()
        self.last = None
        self.normal.frame = None
        self.normal.update()
        self.report("Ready")

    def copy_output(self):
        if value := self.transcript.toPlainText().strip():
            QApplication.clipboard().setText(value)
            self.report("Copied to clipboard")

    def trigger(self, key):
        if key.startswith("bound "):
            self.hint.setText(key[6:] + "   ·   Hold or tap")
            self.log(key)
        elif key == "press":
            if self.session:
                self.pressed = None
                self.finish()
            elif self.ready:
                self.pressed = monotonic()
                self.begin(self.cfg.camera, external=True)
        elif key == "release":
            if self.pressed and self.session:
                if monotonic() - self.pressed >= 0.33:
                    self.finish()
                else:
                    self.session.continuous = True
                    self.log("Hands-free mode")
            self.pressed = None
        else:
            self.log(key)
            self.hint.setText("Use Start dictation")
            self.footer.setText(key)

    def bind(self):
        if self.cfg.hotkey == "off":
            return
        try:
            self.hint.setText(
                "Desktop shortcut pending" if desktop.WAYLAND else self.cfg.hotkey + "  ·  Hold or tap"
            )
            self.shortcut = desktop.register(self.cfg.hotkey, self.shortcut_event.emit)
        except Exception as e:
            self.trigger(f"Shortcut unavailable · {e}")

    def tray_toggle(self):
        if self.session:
            self.finish()
        elif self.ready:
            self.begin(self.cfg.camera, external=True)
            self.session.continuous = True

    def action(self):
        if self.session:
            self.finish()
        elif not self.ready and not self.loading:
            self.run.setEnabled(False)
            self.loading = True
            self.notice.hide()
            self.engine.setup(True)
        elif self.ready:
            self.begin(self.cfg.camera)

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open a local video",
            "",
            "Video (*.mp4 *.avi *.webm *.mov *.mkv *.gif);;All files (*)",
        )
        if path and not self.session:
            self.begin(path)

    def controls(self):
        active = self.session is not None
        calibrating = active and self.session.calibration is not None
        self.monitor.calibrate.setEnabled(not active)
        self.monitor.sensitivity.setEnabled(not calibrating)
        self.monitor.reset.setEnabled(not calibrating)
        self.open.setEnabled(not active)
        self.clear.setEnabled(not active)
        self.run.setEnabled(True)
        self.run.setText("Stop test" if calibrating else "Stop" if active else "Start dictation")
        self.monitor.run.setEnabled(True)
        self.monitor.run.setText(self.run.text())
        self.run.setObjectName("stop" if active else "primary")
        self.run.style().polish(self.run)
        self.cancel.setVisible(active)
        if self.tray:
            self.tray_action.setText(self.run.text())
            self.tray_action.setEnabled(True)

    def begin(self, source, external=False, calibrate=False):
        if self.session or not self.ready:
            return
        self.inspector.clear()
        self.guesses.clear()
        self.clear_comparison()
        self.session = s = Session(source, not external, external)
        self.monitor.guide.setVisible(calibrate)
        if calibrate:
            s.calibration = Calibration()
            self.monitor.guide.setText(s.calibration.prompt)
        self.failure = None
        self.count = 0
        self.partial = ""
        self.studio.render(None, [])
        if self.debug:
            s.debug.set()
        if self.monitor.isVisible():
            s.monitor.set()
        self.controls()
        self.report("Starting camera…" if isinstance(source, int) else "Opening video…")
        self.engine.start(s)

    def finish(self):
        if self.session and not self.session.stop.is_set():
            if self.session.calibration:
                self.session.cancel.set()
            self.session.stop.set()
            self.run.setEnabled(False)
            self.monitor.run.setEnabled(False)
            self.report("Finishing…")

    def abort(self):
        if self.session:
            self.session.cancel.set()
            self.finish()
            self.overlay.hide()
            self.report("Cancelling…")

    def refresh(self):
        s = self.session
        if not s or s.cancel.is_set():
            return
        f = s.latest
        if f is None:
            return
        if f is self.last:
            return
        self.last = f
        if self.monitor.isVisible():
            self.monitor.render(f)
        if self.debug:
            self.studio.render(f, s.samples)
        else:
            self.normal.frame = f
            self.normal.update()
        if s.stop.is_set() or self.failure:
            return
        if s.calibration:
            msg = s.calibration.prompt
            self.monitor.guide.setText(msg)
        elif f.xyz is None:
            msg = "Center your face in the frame"
        elif self.partial:
            msg = "Draft   ·   " + self.partial
        elif f.width < 36 and not isinstance(s.source, str):
            msg = "Move closer to the camera"
        elif f.time > 1.5 and f.fps < 18 and not isinstance(s.source, str):
            msg = "Low frame rate · Try a lower camera width"
        else:
            msg = "Reading lips" if f.speaking else "Waiting for movement"
        self.report(f"{f.time:.1f} s   ·   {msg}")

    def clear_comparison(self):
        self.alternatives.hide()
        self.transcript.setExtraSelections([])
        self.transcript.setToolTip("")

    def compare(self, value, other):
        """Underline words that differ from the nearest alternative without editing text."""
        changed = differences(value, [other])
        block = self.transcript.document().lastBlock()
        marks = []
        for i, word in enumerate(re.finditer(r"\S+", value)):
            if i not in changed:
                continue
            mark = QTextEdit.ExtraSelection()
            mark.cursor = QTextCursor(block)
            # QTextCursor counts UTF-16 units, including in custom vocabulary.
            start = block.position() + len(value[: word.start()].encode("utf-16-le")) // 2
            mark.cursor.setPosition(start)
            mark.cursor.setPosition(
                start + len(word.group().encode("utf-16-le")) // 2, QTextCursor.KeepAnchor
            )
            mark.format.setUnderlineStyle(QTextCharFormat.DotLine)
            mark.format.setUnderlineColor(QColor("#b35514"))
            marks.append(mark)
        self.transcript.setExtraSelections(marks)
        self.transcript.setToolTip(f"Dotted words differ from this reading\n{other}" if marks else "")

    def offer_alternatives(self, value, guesses):
        options = list(dict.fromkeys([value] + [raw.capitalize() for raw in guesses if raw]))
        self.choices.clear()
        if len(options) < 2 or self.transcript.document().lastBlock().text() != value:
            return
        self.last_phrase = value
        self.compare(value, options[1])
        for option in options:
            action = self.choices.addAction(option.replace("&", "&&"))
            action.setCheckable(True)
            action.setChecked(option == value)
            action.triggered.connect(lambda checked=False, text=option: self.swap_phrase(text))
        self.alternatives.show()

    def swap_phrase(self, option):
        block = self.transcript.document().lastBlock()
        if block.text() != self.last_phrase:
            return
        cursor = QTextCursor(block)
        cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
        cursor.insertText(option)
        if option != self.last_phrase:
            self.compare(option, self.last_phrase)
        self.last_phrase = option
        for action in self.choices.actions():
            action.setChecked(action.text() == option.replace("&", "&&"))
        self.alternatives.show()
        self.report("Updated transcript")

    def handle(self, s, kind, data):
        if s is None:
            self.model_event(kind, data)
            return
        if s is not self.session or (s.cancel.is_set() and kind != "done"):
            return
        if kind == "log":
            self.log(data)
        elif kind == "error":
            self.failure = data
            self.log(data)
            self.report(data)
        elif kind == "inspection":
            if self.debug:
                self.inspector.inspect(*data)
        elif kind == "preview":
            self.partial = data
            if data:
                self.log("Draft  ·  " + data)
        elif kind == "final":
            value, guesses, ms = data
            self.guesses.setPlainText("\n".join(f"{i + 1}    {g}" for i, g in enumerate(guesses)))
            self.partial = ""
            if value:
                self.count += 1
                self.transcript.moveCursor(QTextCursor.End)
                self.transcript.appendPlainText(value)
                self.offer_alternatives(value, guesses)
                self.timing.setText(f"{ms} ms")
                self.log(f"Transcript ready  ·  {ms} ms")
                if s.external:
                    self.deliver(value)
        elif kind == "closed":
            s.stop.set()
            self.run.setEnabled(False)
            self.monitor.run.setEnabled(False)
            s.latest = None
            self.monitor.render(None)
            self.log("Input closed")
            self.report(self.failure or "Finishing…")
        elif kind == "done":
            msg = self.failure or ("Done" if self.count else "No clear speech detected")
            if s.cancel.is_set():
                msg = "Cancelled"
            elif s.calibration and not self.failure:
                if s.calibration.result is not None:
                    self.monitor.sensitivity.setValue(round(100 * s.calibration.result))
                msg = s.calibration.prompt
            if s.calibration:
                self.monitor.guide.setText(msg)
                self.monitor.guide.show()
            self.log(msg)
            self.report(msg)
            s.latest = None
            self.session = None
            self.pressed = None
            self.controls()
            self.last = None
            self.normal.frame = None
            self.normal.update()
            self.studio.render(None, [])
            self.monitor.render(None)
            self.overlay.hide()
            if self.debug and s.cancel.is_set():
                self.inspector.clear()
                self.log("Pending predictions discarded")
            if (
                self.tray
                and not self.isVisible()
                and (self.failure or not self.count)
                and not s.calibration
            ):
                self.tray.showMessage("Silate", msg)

    def deliver(self, value):
        if QApplication.activeWindow() in (self, self.monitor):
            self.log("Silate in focus  ·  kept in transcript")
            return
        desktop.copy_transcript(value + " ")
        self.log("Copied to clipboard")
        if self.cfg.auto_paste:
            try:
                desktop.paste()
                self.log("Paste shortcut sent")
                return
            except Exception as exc:
                self.log(str(exc))
        self.footer.setText("Copied to clipboard · Paste with Ctrl+V")
        if self.tray:
            self.tray.showMessage("Silate", "Transcript copied. Paste with Ctrl+V.")

    def model_event(self, kind, data):
        if kind == "setup":
            self.report(data)
            if not data.startswith("Downloading"):
                self.log(data)
            return
        self.loading = False
        if kind == "ready":
            self.ready = True
            self.device = data
            self.controls()
            self.log("Auto-AVSR ready  ·  " + data)
            self.report("Ready")
            self.footer.setText(
                f"English   /   Auto-AVSR   /   {data}        Camera only   ·   Processed locally"
            )
            self.bind()
        elif kind in ("missing", "setup_error"):
            self.run.setText("Download models" if kind == "missing" else "Retry setup")
            self.run.setEnabled(True)
            self.report("Setup required")
            self.notice.setText(
                data
                or "Download face tracking and English lipreading models (1.22 GB). For non-commercial research and private study only."
            )
            self.notice.show()

    def closeEvent(self, event):
        self.monitor.close()
        if self.session:
            self.abort()
        if self.tray:
            event.ignore()
            self.hide()
        else:
            event.accept()
            QApplication.quit()

    def shutdown(self):
        if self.shortcut:
            self.shortcut.close()
        if self.tray:
            self.tray.hide()
        if self.session:
            self.session.cancel.set()
            self.session.stop.set()
            self.engine.camera.join(timeout=3)
        self.engine.closing.set()
        self.engine.queue.put((None, "quit", None))
        # A blocked network read only owns an incomplete .part file.
        self.engine.worker.join(timeout=2 if self.engine.downloading.is_set() else None)
