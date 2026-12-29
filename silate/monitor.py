"""A detachable view of the same camera frames used by the recognizer."""

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .tracking import INNER, OUTER, REFERENCE, TRIANGLES
from .visual import (
    CENTER,
    CORAL,
    GOLD,
    MUTED,
    NAVY,
    TEAL,
    WHITE,
    backdrop,
    contours,
    label,
    polygon,
    raster,
)

LIPS = OUTER + INNER
# Project the original mesh edges, never triangulate the image across an open mouth.
EDGES = np.unique(
    np.sort(np.vstack([TRIANGLES[:, [0, 1]], TRIANGLES[:, [1, 2]], TRIANGLES[:, [2, 0]]]), axis=1),
    axis=0,
)
NEAR = np.unique(EDGES[np.isin(EDGES, LIPS).any(axis=1)])
LOCAL = EDGES[np.isin(EDGES, NEAR).any(axis=1)]
KEY_POINTS = (61, 291, 0, 17, 13, 14)
STYLE = """
QWidget#monitor, QFrame#tools {background:#101d32;}
QLabel {color:#d7e4fa; font-size:13px;}
QLabel#title {color:#f5faff; font-size:17px; font-weight:600;}
QPushButton {background:#162740; border:1px solid #405675; padding:6px 11px; color:#c5d6f1; border-radius:6px; font-size:13px;}
QPushButton:hover {background:#2b4361;}
QPushButton:checked {background:#143d42;color:#6ff2d7; border-color:#317b76;}
QPushButton:disabled {color:#7288a5;}
QPushButton:focus {border-color:#86f4e1;}
QSlider::groove:horizontal {height:5px;background:#39506a;border-radius:2px;}
QSlider::sub-page:horizontal {background:#52d9c5; border-radius:2px;}
QSlider::handle:horizontal {background:white; margin:-5px 0; width:15px; border-radius:7px;}
QPushButton#start:enabled {background:#59e4cb; color:#10273a; border-color:#59e4cb; font-weight:600;}
"""


def projected(xyz, w, h, close, zoom):
    """One mirrored transform for both pixels and vertices. Fit on the face, not the lip gap."""
    xy = xyz[:, :2]
    if close:
        center = xy[OUTER].mean(0)
        # Use the eye span so pursing the lips doesn't zoom the picture in and out.
        span = max(np.linalg.norm(xy[33] - xy[263]) * 0.88, np.ptp(xy[OUTER, 0]) * 1.32, 1)
        scale = min(w / span, h / max(span * 0.62, np.ptp(xy[OUTER, 1]) * 1.4)) * zoom
    else:
        face = xy[:468]
        center = (face.max(0) + face.min(0)) / 2
        scale = min(w / max(1, np.ptp(face[:, 0])), h / max(1, np.ptp(face[:, 1]))) * 0.88 * zoom
    origin = np.array([w / 2, h / 2]) + center * [scale, -scale]
    return origin, scale, xy * [-scale, scale] + origin


class MouthCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.frame = None
        self.close_up = True
        self.mesh = True
        self.dots = True
        self.ids = False
        self.zoom = 1.0
        self.pinned = None
        self.hover = None
        self.xy = None
        self.setMouseTracking(True)
        self.setMinimumSize(480, 260)
        self.setToolTip("Scroll to zoom · Click a point to pin it · Double-click to reset")

    def point_at(self, pos):
        if self.xy is None or not self.dots:
            return None
        dist = np.linalg.norm(self.xy - [pos.x(), pos.y()], axis=1)
        i = int(np.argmin(dist))
        return i if dist[i] < 16 else None

    def mouseMoveEvent(self, event):
        index = self.point_at(event.position())
        if self.hover != index:
            self.hover = index
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        index = self.point_at(event.position())
        self.pinned = index if self.pinned != index else None
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.pinned = None
        self.zoom = 1.0
        self.update()

    def wheelEvent(self, event):
        self.zoom = max(0.65, min(2.5, self.zoom * 1.1 ** (event.angleDelta().y() / 120)))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        w, h = self.width(), self.height()
        f = self.frame
        tracked = f is not None and f.xyz is not None
        xyz = f.xyz if tracked else REFERENCE
        origin, scale, self.xy = projected(xyz, w, h, self.close_up, self.zoom)
        if tracked:
            p.fillRect(self.rect(), QColor(NAVY))
            p.save()
            p.translate(*origin)
            p.scale(-scale, scale)
            p.drawImage(QPointF(0, 0), raster(f.image))
            p.restore()
            if self.mesh:
                p.fillRect(self.rect(), QColor(5, 17, 38, 67))
        else:
            backdrop(p, QRectF(self.rect()))
        if self.mesh:
            vertices = [QPointF(x, y) for x, y in self.xy.tolist()]
            edges = LOCAL if self.close_up else EDGES
            lines = [QLineF(vertices[i], vertices[j]) for i, j in edges.tolist()]
            p.setPen(
                QPen(QColor(188, 219, 255, 128 if self.close_up else 90), 1.1 if self.close_up else 0.8)
            )
            p.drawLines(lines)
        tongue = None
        if tracked and f.tongue is not None:
            tongue = f.tongue * [-scale, scale] + origin
        if self.mesh or self.dots:
            contours(p, self.xy, tongue)
        if self.dots:
            p.setPen(
                QPen(QColor(217, 235, 255, 196), 3 if self.close_up else 2, Qt.SolidLine, Qt.RoundCap)
            )
            p.drawPoints(polygon(self.xy))
            radius = 4.8 if self.close_up else 2.5
            p.setPen(QPen(QColor(NAVY), 1.4))
            for ids, color in ((OUTER, TEAL), (INNER, CORAL)):
                p.setBrush(QColor(color))
                for point in self.xy[ids]:
                    p.drawEllipse(QPointF(*point), radius, radius)
        if self.ids:
            offsets = ((38, 0), (-38, 0), (0, -36), (0, 36), (-46, -15), (46, 15))
            for i, (dx, dy) in zip(KEY_POINTS, offsets, strict=True):
                x, y = self.xy[i]
                if not self.close_up:
                    dy *= 1.6
                    if i in (13, 14):
                        dx *= 1.9
                p.setPen(QPen(QColor(WHITE), 1))
                p.drawLine(QPointF(x, y), QPointF(x + dx, y + dy))
                self.badge(p, x + dx - 17, y + dy - 11, 34, str(i), TEAL if i in OUTER else CORAL, 22)
        selected = self.pinned if self.pinned is not None else self.hover
        if self.dots and selected is not None and selected < len(xyz):
            x, y = self.xy[selected]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(GOLD), 2))
            p.drawEllipse(QPointF(x, y), 9, 9)
            a, b, c = xyz[selected]
            data = f"Point {selected}    X {a:.1f}    Y {b:.1f}    Z {c:.1f}"
            self.badge(p, (w - 310) / 2, h - 47, 310, data, GOLD)
        if not tracked:
            title = (
                "Reference mesh   ·   Start dictation to track your lips"
                if f is None
                else "Face lost   ·   Reference mesh"
            )
            self.badge(p, (w - 380) / 2, 18, 380, title, WHITE)
        elif not self.close_up:
            self.badge(p, 16, 16, 155, f"{len(xyz)} landmarks", TEAL)

    @staticmethod
    def badge(p, x, y, w, title, color, h=30):
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(11, 25, 45, 235))
        p.drawRoundedRect(QRectF(x, y, w, h), 5, 5)
        label(p, (x, y, w, h), title, 13, color, CENTER, True)


class PickupMeter(QWidget):
    """Live evidence relative to the speech onset threshold."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(104, 20)
        self.level = 0.0
        self.setToolTip(
            "Movement over the white tick contributes toward speech. Hold still to check for false triggers."
        )

    def paintEvent(self, event):
        p = QPainter(self)
        w = self.width()
        y = self.height() // 2
        p.fillRect(0, y - 3, w, 6, QColor("#384f6a"))
        fill = QColor(TEAL if self.level >= 1.0 else MUTED)
        p.fillRect(0, y - 3, int(w * min(1, self.level / 2)), 6, fill)
        p.fillRect(w // 2 - 1, y - 7, 2, 14, QColor(WHITE))
        p.end()


class MouthMonitor(QWidget):
    visibility = Signal(bool)

    def __init__(self, owner):
        super().__init__(owner, Qt.Window)
        self.setWindowTitle("Silate • Mouth view")
        self.setObjectName("monitor")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(670, 440)
        self.setWindowIcon(owner.windowIcon())
        self.latest = None
        self.canvas = MouthCanvas()
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.tools = QFrame()
        self.tools.setObjectName("tools")
        controls = QHBoxLayout(self.tools)
        controls.setContentsMargins(16, 11, 16, 11)
        title = QLabel("Mouth view")
        title.setObjectName("title")
        controls.addWidget(title)
        controls.addStretch()

        def tool(name, checked=None):
            button = QPushButton(name)
            button.setCursor(Qt.PointingHandCursor)
            if checked is not None:
                button.setCheckable(True)
                button.setChecked(checked)
                button.toggled.connect(self.options)
            controls.addWidget(button)
            return button

        self.face = tool("Full face", False)
        self.mesh = tool("Mesh", True)
        self.points = tool("Points", True)
        self.ids = tool("IDs", False)
        self.ids.setToolTip("Show six key lip landmark numbers. Hover over any point for coordinates.")
        self.freeze = tool("Freeze", False)
        self.freeze.setEnabled(False)
        self.full = tool("Full screen")
        self.full.clicked.connect(self.fullscreen)
        body.addWidget(self.tools)
        body.addWidget(self.canvas, 1)
        self.guide = QLabel()
        self.guide.setAlignment(Qt.AlignCenter)
        self.guide.setWordWrap(True)
        self.guide.setStyleSheet("color:#74f5d9; font-size:17px; font-weight:600; padding:8px")
        self.guide.hide()
        body.addWidget(self.guide)
        footer = QHBoxLayout()
        footer.setContentsMargins(16, 12, 16, 12)
        left = QVBoxLayout()
        self.status = QLabel("Camera off")
        self.status.setObjectName("title")
        left.addWidget(self.status)
        self.legend = QLabel(
            f'<span style="color:{TEAL}">● Outer lip</span> &nbsp; <span style="color:{CORAL}">● Inner lip</span> &nbsp; <span style="color:{GOLD}">● Tongue estimate</span>'
        )
        left.addWidget(self.legend)
        footer.addLayout(left)
        footer.addStretch()
        self.stats = QLabel("Hover to inspect   ·   Click to pin")
        self.stats.setStyleSheet(f"color:{MUTED}; padding-right:12px")
        footer.addWidget(self.stats)
        self.run = QPushButton("Start dictation")
        self.run.setObjectName("start")
        self.run.clicked.connect(owner.action)
        footer.addWidget(self.run)
        body.addLayout(footer)
        tuning = QHBoxLayout()
        tuning.setContentsMargins(16, 1, 16, 13)
        tuning.setSpacing(10)
        tuning.addWidget(QLabel("Speech pickup"))
        self.meter = PickupMeter()
        tuning.addWidget(self.meter, 1)
        tuning.addSpacing(12)
        tuning.addWidget(QLabel("Sensitivity"))
        self.sensitivity = QSlider(Qt.Horizontal)
        self.sensitivity.setAccessibleName("Speech sensitivity")
        self.sensitivity.setRange(60, 180)
        self.sensitivity.setSingleStep(5)
        self.sensitivity.setToolTip(
            "Raise if phrases are missed. Lower if movement triggers speech at rest. Applies until restart."
        )
        self.amount = QLabel()
        self.amount.setMinimumWidth(50)
        self.sensitivity.valueChanged.connect(lambda v: self.amount.setText(f"{v / 100:.2f}×"))
        self.sensitivity.setValue(100)
        tuning.addWidget(self.sensitivity, 1)
        tuning.addWidget(self.amount)
        self.calibrate = QPushButton("Calibrate")
        self.calibrate.setToolTip(
            "Start the camera for a guided pickup test. No transcription or paste."
        )
        tuning.addWidget(self.calibrate)
        self.reset = QPushButton("Reset")
        tuning.addWidget(self.reset)
        body.addLayout(tuning)
        self.f11 = QShortcut("F11", self)
        self.f11.activated.connect(self.fullscreen)
        self.esc = QShortcut("Esc", self)
        self.esc.activated.connect(self.escape)

    def present(self):
        if self.isMinimized():
            self.showNormal()
        if not self.isVisible():
            primary = self.parentWidget().screen()
            target = next((s for s in QApplication.screens() if s != primary), primary)
            self.setScreen(target)
            rect = target.availableGeometry()
            self.resize(min(1060, rect.width() - 40), min(720, rect.height() - 60))
            if primary != target:
                self.move(rect.center() - self.rect().center())
        self.show()
        self.full.setText("Exit full screen" if self.isFullScreen() else "Full screen")
        self.raise_()
        self.activateWindow()

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.full.setText("Full screen")
        else:
            self.showFullScreen()
            self.full.setText("Exit full screen")

    def escape(self):
        if self.isFullScreen():
            self.fullscreen()
        else:
            self.close()

    def showEvent(self, event):
        self.visibility.emit(True)

    def hideEvent(self, event):
        self.render(None)
        self.visibility.emit(False)

    def options(self):
        c = self.canvas
        if c.close_up == self.face.isChecked():
            c.zoom = 1.0
        c.close_up = not self.face.isChecked()
        c.mesh = self.mesh.isChecked()
        c.dots = self.points.isChecked()
        c.ids = self.ids.isChecked()
        self.freeze.setText("Resume" if self.freeze.isChecked() else "Freeze")
        self.render(self.latest)
        c.update()

    def render(self, f):
        self.latest = f
        if f is None:
            self.freeze.setChecked(False)
            self.canvas.pinned = self.canvas.hover = None
        self.freeze.setEnabled(f is not None)
        if not self.freeze.isChecked():
            self.canvas.frame = f
            self.canvas.update()
        selected = self.canvas.frame
        if selected is None:
            title = "Camera off"
            stats = "Hover to inspect   ·   Click to pin"
        elif selected.xyz is None:
            title = "Center your face in the camera"
            stats = "No landmarks"
        else:
            title = "Reading lips" if selected.speaking else "Waiting for movement"
            if not self.sensitivity.isEnabled():
                title = "Calibrating pickup"
            if self.freeze.isChecked():
                title = "Frozen view   ·   Still capturing"
            stats = (
                f"{selected.width:.0f} px   ·   Gap {selected.opening:.0%}   ·   {selected.fps:.0f} fps"
            )
        self.meter.level = selected.activity if selected else 0.0
        self.meter.update()
        self.status.setText(title)
        self.stats.setText(stats)
