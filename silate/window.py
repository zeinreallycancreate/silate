from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .config import SETTINGS
from .monitor import MouthMonitor
from .visual import View, logo, raster

STYLE = """
QWidget {color:#182b43; font-size:14px;}
QWidget#base {background:#f6f8fb;}
QLabel#name {font-size:23px;font-weight:700;letter-spacing:-1px;}
QLabel#sub {color:#56677d;font-size:13px;}
QLabel#state {font-weight:600;}
QPushButton {padding:8px 14px; border:1px solid #cad5e2; background:white; border-radius:7px; font-weight:600}
QPushButton:hover {background:#e8eff6;}
QPushButton:focus {border-color:#168778;}
QPushButton:disabled {color:#8d99aa;background:#e4eaf0;border-color:#e4eaf0}
QPushButton#primary:enabled {background:#086c64;color:white;border-color:#086c64;padding:9px 22px;}
QPushButton#primary:hover {background:#08534f;}
QPushButton#stop {background:#ffdbd0; color:#822c20; border-color:#f8cdbf;}
QFrame#instrument {background:#101d32;}
QFrame#instrument QLabel {color:#edf5ff;font-weight:600;}
QFrame#instrument QLabel#sub {color:#a0b3ce;font-size:12px;font-weight:400;}
QFrame#instrument QPushButton {border:1px solid #425572; background:#192b43;color:#cddbfa;padding:3px 9px;font-size:12px;border-radius:5px;}
QFrame#instrument QPushButton:hover {background:#344966;}
QFrame#instrument QPushButton:checked {background:#224546;color:#74f5d9;border-color:#327569;}
QFrame#stage {background:#2a3d57;}
QPlainTextEdit {background:white; border:1px solid #dae2eb;border-radius:6px; padding:9px;selection-background-color:#27776f;}
QPlainTextEdit#transcript {font-size:17px;}
QTabWidget::pane {border:none;}
QTabBar::tab {border-bottom:2px solid transparent; padding:5px 10px 8px 10px;color:#54667e;font-weight:600;}
QTabBar::tab:selected {border-color:#09766b;color:#086c64;}
QTabBar::tab:hover {color:#0a8e80;}
QMenu {background:white; border:1px solid #c6d0db; padding:5px;}
QMenu::item {padding:6px 21px;}
QMenu::item:selected {background:#e3efef;}
QLabel#overlay {color:white; background:#101d32; padding:13px 20px; border-radius:10px; font-size:16px;}
"""


def row():
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    return layout


def text(title="", name="sub"):
    widget = QLabel(title)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.PlainText)
    return widget


def button(title, check=False):
    widget = QPushButton(title)
    widget.setCheckable(check)
    widget.setCursor(Qt.PointingHandCursor)
    return widget


def editor():
    widget = QPlainTextEdit()
    widget.setReadOnly(True)
    widget.setMaximumBlockCount(250)
    widget.setMinimumHeight(60)
    return widget


class Inspector(QWidget):
    """Scrub the most recent decoded sequence and its frame-level CTC outputs."""

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        self.image = text()
        self.image.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image)
        controls = QVBoxLayout()
        self.position = text()
        self.token = text("", "state")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.seek)
        controls.addWidget(self.position)
        controls.addWidget(self.token)
        controls.addWidget(self.slider)
        layout.addLayout(controls, 1)
        self.clear()

    def clear(self):
        self.frames = None
        self.outputs = None
        self.image.clear()
        self.token.clear()
        self.position.setText("Finish a phrase to inspect its input frames.")
        self.slider.setEnabled(False)

    def inspect(self, frames, outputs):
        self.frames = frames
        self.outputs = outputs
        self.slider.setEnabled(True)
        self.slider.setRange(0, len(frames) - 1)
        index = next((i for i, (name, _) in enumerate(outputs) if name != "<blank>"), 0)
        self.slider.setValue(index)
        self.seek(index)

    def seek(self, index):
        if self.frames is None:
            return
        self.image.setPixmap(QPixmap.fromImage(raster(self.frames[index])))
        self.position.setText(
            f"Frame {index + 1} / {len(self.frames)}    ·    {index / 25:.2f} s    ·    25 fps"
        )
        name, score = self.outputs[index]
        self.token.setText(f"CTC   {name}     {score:.1%}")
        self.token.setToolTip(
            "Highest scoring token at this frame, before beam search. A blank emits no letter."
        )


class Studio(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("stage")
        grid = QGridLayout(self)
        grid.setSpacing(1)
        grid.setContentsMargins(0, 0, 0, 0)
        self.views = {}
        self.mapping = button("Landmarks", True)
        self.mapping.setChecked(True)
        self.detail = button("Focus lips", True)
        self.freeze = button("Freeze", True)
        self.stats = text()
        self.frame_stats = text()
        self.landmarks = editor()
        self.scores = editor()
        self.landmarks.setMaximumBlockCount(500)
        for values in (self.landmarks, self.scores):
            values.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            values.setLineWrapMode(QPlainTextEdit.NoWrap)

        def panel(kind, title, r, c, extras=(), span=1):
            box = QFrame()
            box.setObjectName("instrument")
            layout = QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            controls = row()
            controls.setContentsMargins(14, 7, 12, 7)
            controls.addWidget(text(title, "title"))
            controls.addStretch()
            for extra in extras:
                controls.addWidget(extra)
            layout.addLayout(controls)
            if kind == "system":
                layout.setContentsMargins(0, 0, 0, 10)
                self.stats.setContentsMargins(15, 0, 8, 0)
                layout.addWidget(self.stats, 1)
            else:
                view = View(kind)
                self.views[kind] = view
                layout.addWidget(view, 1)
            grid.addWidget(box, r, c, 1, span)

        panel("camera", "Camera", 0, 0, [self.mapping, self.freeze], 2)
        panel("model", "3D reconstruction", 0, 2, [self.detail])
        panel("meters", "Articulation", 0, 3)
        panel("loupe", "Mouth map", 1, 0)
        panel("input", "Model input", 1, 1)
        panel("motion", "Motion history", 1, 2, [self.frame_stats])
        panel("system", "Tracking", 1, 3)
        for col, width in enumerate([27, 14, 36, 23]):
            grid.setColumnStretch(col, width)
        grid.setRowStretch(0, 2)
        grid.setRowStretch(1, 1)
        self.mapping.toggled.connect(self.options)
        self.detail.toggled.connect(self.options)
        self.freeze.toggled.connect(self.options)
        self.freeze.setEnabled(False)
        self.views["meters"].setToolTip(
            "MediaPipe expression scores · Paired channels are averaged.\nTongue colour is a visual estimate only."
        )
        self.views["input"].setToolTip(
            "Live crop before lighting correction. See Frames for the exact decoded input."
        )
        self.render(None, [])

    def options(self):
        self.freeze.setText("Resume view" if self.freeze.isChecked() else "Freeze")
        self.views["camera"].overlay = self.mapping.isChecked()
        self.views["model"].detail = self.detail.isChecked()
        self.views["camera"].update()
        self.views["model"].update()

    def render(self, f, samples):
        if f is None:
            self.freeze.setChecked(False)
            self.landmarks.clear()
            self.scores.clear()
        self.freeze.setEnabled(f is not None)
        if self.freeze.isChecked():
            return
        for view in self.views.values():
            view.frame = f
            view.update()
        self.views["motion"].history = list(samples)
        self.frame_stats.setText(f"{f.time:.2f} s" if f else "")
        stats = "Camera off\n\nNo frame data"
        if f is not None:
            stats = (
                f"{f.image.shape[1]} × {f.image.shape[0]}   ·   {f.fps:.1f} fps\n\n"
                f"{len(f.xyz) if f.xyz is not None else 0} landmarks   ·   {f.latency:.1f} ms\n\n"
                "96 px crop   →   88 px input"
            )
        self.stats.setText(stats)

    def update_numbers(self):
        f = self.views["camera"].frame
        if self.landmarks.isVisible():
            bar = self.landmarks.verticalScrollBar()
            pos = bar.value()
            self.landmarks.setPlainText(
                "Point      X (px)      Y (px)      Relative Z\n"
                + "\n".join(
                    f"{i:>4}    {x:>8.2f}    {y:>8.2f}    {z:>8.2f}"
                    for i, (x, y, z) in enumerate(f.xyz)
                )
                if f and f.xyz is not None
                else ""
            )
            bar.setValue(pos)
        if self.scores.isVisible():
            bar = self.scores.verticalScrollBar()
            pos = bar.value()
            self.scores.setPlainText(
                "\n".join(f"{k:<26}  {v:.4f}" for k, v in (f.scores or {}).items()) if f else ""
            )
            bar.setValue(pos)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("base")
        self.setWindowIcon(logo())
        self.setStyleSheet(STYLE)
        body = QVBoxLayout(self)
        body.setContentsMargins(16, 12, 16, 12)
        body.setSpacing(10)
        header = row()
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(38, 38))
        header.addWidget(icon)
        header.addWidget(text("Silate", "name"))
        self.subtitle = text()
        header.addWidget(self.subtitle)
        header.addStretch()
        self.monitor = MouthMonitor(self)
        self.mouth = button("Mouth view")
        self.mouth.clicked.connect(self.monitor.present)
        self.open = button("Open video")
        self.settings = button("Settings")
        self.settings.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(SETTINGS)))
        )
        self.run = button("Start dictation")
        self.run.setObjectName("primary")
        for control in (self.settings, self.open, self.mouth, self.run):
            header.addWidget(control)
        body.addLayout(header)
        self.notice = text()
        self.notice.setWordWrap(True)
        self.notice.hide()
        body.addWidget(self.notice)
        self.views = QStackedWidget()
        self.normal = View("normal")
        self.studio = Studio()
        self.views.addWidget(self.normal)
        self.views.addWidget(self.studio)
        body.addWidget(self.views, 5)
        status = row()
        self.status = text("Starting…", "state")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.hint = text()
        self.cancel = button("Cancel")
        self.cancel.hide()
        status.addWidget(self.status, 1)
        status.addWidget(self.cancel)
        status.addWidget(self.hint)
        body.addLayout(status)
        self.output = row()
        left = QVBoxLayout()
        actions = row()
        actions.addWidget(text("Transcript", "state"))
        self.timing = text()
        actions.addWidget(self.timing)
        actions.addStretch()
        self.alternatives = button("Alternatives")
        self.choices = QMenu(self.alternatives)
        self.alternatives.setMenu(self.choices)
        self.alternatives.setToolTip(
            "Replace the last phrase here. Previously pasted text stays unchanged."
        )
        self.alternatives.hide()
        actions.addWidget(self.alternatives)
        self.clear = button("Clear")
        self.copy = button("Copy")
        actions.addWidget(self.clear)
        actions.addWidget(self.copy)
        left.addLayout(actions)
        self.transcript = QPlainTextEdit()
        self.transcript.setObjectName("transcript")
        self.transcript.setPlaceholderText("Your words will appear here.")
        left.addWidget(self.transcript, 1)
        self.output.addLayout(left, 5)
        self.tabs = QTabWidget()
        self.events = editor()
        self.guesses = editor()
        for title, widget in (
            ("Activity", self.events),
            ("Decoder", self.guesses),
            ("Points", self.studio.landmarks),
            ("Expressions", self.studio.scores),
        ):
            widget.setPlaceholderText("Start capture to inspect " + title.lower() + ".")
            self.tabs.addTab(widget, title)
        self.inspector = Inspector()
        self.tabs.addTab(self.inspector, "Frames")
        self.output.addWidget(self.tabs, 6)
        body.addLayout(self.output, 2)
        self.footer = text()
        self.footer.setWordWrap(True)
        body.addWidget(self.footer)
        self.overlay = text("", "overlay")
        self.overlay.setStyleSheet(STYLE)
        self.overlay.setWindowFlags(
            Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        )
        self.overlay.setAttribute(Qt.WA_ShowWithoutActivating)
        self.overlay.setAttribute(Qt.WA_TranslucentBackground)

    def mode(self, debug):
        self.debug = debug
        self.inspector.clear()
        self.setWindowTitle("Silate • Tracking studio" if debug else "Silate")
        self.views.setCurrentWidget(self.studio if debug else self.normal)
        self.tabs.setVisible(debug)
        self.open.setVisible(debug)
        self.subtitle.setText("Tracking studio" if debug else "")
        if debug:
            self.setMinimumSize(980, 670)
            bounds = self.screen().availableGeometry()
            self.resize(min(1260, bounds.width() - 24), min(860, bounds.height() - 40))
        else:
            self.setMinimumSize(465, 445)
            self.resize(520, 535)

    def show_overlay(self, msg):
        self.overlay.setText(msg if len(msg) < 73 else "…" + msg[-70:])
        self.overlay.adjustSize()
        bounds = self.screen().availableGeometry()
        self.overlay.move(bounds.center().x() - self.overlay.width() // 2, bounds.bottom() - 100)
        self.overlay.show()
