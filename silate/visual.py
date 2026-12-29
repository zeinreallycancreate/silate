"""CPU-rendered diagnostic instruments. Draw from a single synchronized frame."""

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from .tracking import ANCHORS, INNER, OUTER, REFERENCE, TRIANGLES

NAVY = "#101d32"
TEAL = "#51e6cc"
CORAL = "#ff917a"
IRIS = "#b2bfff"
GOLD = "#ffce6b"
MUTED = "#a0b3ce"
WHITE = "#f4f8ff"
CENTER = Qt.AlignCenter
LEFT = Qt.AlignLeft | Qt.AlignVCenter
RIGHT = Qt.AlignRight | Qt.AlignVCenter


def label(p, rect, text, size=13, color=WHITE, align=LEFT, bold=False):
    font = QFont(p.font())
    font.setPixelSize(size)
    font.setWeight(QFont.DemiBold if bold else QFont.Normal)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(QRectF(*rect), align, text)


def logo():
    pm = QPixmap(128, 128)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(NAVY))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0, 0, 128, 128, 36, 36)
    for i, (y, h) in enumerate([(53, 22), (40, 46), (30, 66), (40, 48), (30, 66), (40, 46), (53, 22)]):
        p.setBrush(QColor(TEAL if i != 3 else CORAL))
        p.drawRoundedRect(17 + i * 14, y, 10, h, 5, 5)
    p.end()
    return QIcon(pm)


def raster(data):
    fmt = QImage.Format_BGR888 if data.ndim == 3 else QImage.Format_Grayscale8
    return QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt)


def polygon(arr):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in arr])


def contours(p, points, tongue=None, dots=False):
    for ids, color in ((OUTER, TEAL), (INNER, CORAL)):
        p.setPen(QPen(QColor(color), 1.6))
        p.setBrush(Qt.NoBrush)
        line = polygon(points[ids])
        p.drawPolygon(line)
        if dots:
            p.setPen(QPen(QColor(NAVY), 0.7))
            p.setBrush(QColor(color))
            for point in line:
                p.drawEllipse(point, 2.5, 2.5)
    if tongue is not None:
        p.setBrush(QColor(255, 205, 89, 115))
        p.setPen(QPen(QColor(GOLD), 1.6))
        p.drawPolygon(polygon(tongue))


def backdrop(p, rect):
    p.fillRect(rect, QColor(NAVY))
    p.setPen(QPen(QColor("#1c2c43"), 1))
    for x in range(0, int(rect.width()), 28):
        p.drawLine(x, 0, x, int(rect.height()))
    for y in range(0, int(rect.height()), 28):
        p.drawLine(0, y, int(rect.width()), y)


def mesh(p, xyz, rect, yaw, pitch, zoom, detail):
    """Orthographic 3D projection with depth-sorted, shaded triangles."""
    yaw, pitch = map(math.radians, (yaw, pitch))
    a, b, c, d = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    corners = xyz[OUTER if detail else range(468)]
    mid = (corners.max(0) + corners.min(0)) / 2
    span = np.ptp(corners, axis=0)
    scale = min(rect.width() / max(span[0], 0.01), rect.height() / max(span[1], 0.01)) * zoom
    points = ((xyz - mid) @ np.array([[a, b * d, -b * c], [0, c, d], [b, -a * d, a * c]])) * scale
    points[:, :2] += [rect.center().x(), rect.center().y()]
    tris = points[TRIANGLES]
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 0.0001)
    shade = np.clip((-normal @ np.array([0.36, 0.45, 0.8])) * 11, 0, 11).astype(int)
    visible = (
        (tris[:, :, 0].max(1) > rect.left())
        & (tris[:, :, 0].min(1) < rect.right())
        & (tris[:, :, 1].max(1) > rect.top())
        & (tris[:, :, 1].min(1) < rect.bottom())
    )
    colors = [QColor(20 + 4 * i, 33 + 5 * i, 55 + 7 * i) for i in range(12)]
    p.save()
    p.setClipRect(rect)
    p.setPen(QPen(QColor(161, 195, 244, 108), 0.75))
    # Mirror the rendered view to match the camera preview, preserving surface normals.
    points[:, 0] = 2 * rect.center().x() - points[:, 0]
    vertices = [QPointF(x, y) for x, y, _ in points.tolist()]
    for i in np.argsort(-tris[:, :, 2].mean(1)):
        if visible[i]:
            p.setBrush(colors[shade[i]])
            u, v, w = TRIANGLES[i]
            p.drawPolygon(QPolygonF([vertices[u], vertices[v], vertices[w]]))
    contours(p, points[:, :2], dots=detail)
    p.restore()


class View(QWidget):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.frame = None
        self.history = []
        self.yaw, self.pitch, self.zoom = -15, 3, 1
        self.detail = False
        self.overlay = True
        self.setMinimumSize(100, 80)
        if kind == "model":
            self.setCursor(Qt.OpenHandCursor)
            self.setToolTip("Drag to rotate · Wheel to zoom · Double-click to reset")

    def mousePressEvent(self, e):
        self.origin = e.position()

    def mouseMoveEvent(self, e):
        if self.kind == "model" and e.buttons():
            delta = e.position() - self.origin
            self.yaw = max(-85, min(85, self.yaw + delta.x() * 0.5))
            self.pitch = max(-65, min(65, self.pitch + delta.y() * 0.5))
            self.origin = e.position()
            self.update()

    def wheelEvent(self, e):
        if self.kind == "model":
            self.zoom = max(0.55, min(4, self.zoom * 1.12 ** (e.angleDelta().y() / 120)))
            self.update()

    def mouseDoubleClickEvent(self, e):
        self.yaw, self.pitch, self.zoom = 0, 0, 1
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        try:
            self.paint(p)
        finally:
            p.end()

    def paint(self, p):
        f = self.frame
        tracked = f is not None and f.xyz is not None
        w, h = self.width(), self.height()
        area = QRectF(self.rect())
        p.fillRect(area, QColor(NAVY))
        if self.kind == "model":
            backdrop(p, area)
            mesh(
                p,
                f.xyz if tracked else REFERENCE,
                area.adjusted(12, 8, -12, -32),
                self.yaw,
                self.pitch,
                self.zoom * 0.97,
                self.detail,
            )
            label(p, (14, h - 29, w - 28, 22), "Drag to rotate   ·   Scroll to zoom", 12, MUTED)
            label(
                p,
                (14, h - 29, w - 28, 22),
                "Live mesh" if tracked else "Reference",
                12,
                TEAL if tracked else IRIS,
                RIGHT,
            )
        elif self.kind in ("camera", "normal"):
            if f is None:
                backdrop(p, area)
                if self.kind == "normal":
                    mesh(p, REFERENCE, area, -12, 0, 0.57, True)
                    label(p, (14, h - 33, w - 28, 25), "Camera off", 12, WHITE)
                else:
                    for i in (-1, 1):
                        for j in (-1, 1):
                            x, y = w / 2 + i * min(96, w * 0.32), h / 2 + j * min(84, h * 0.32)
                            p.setPen(QPen(QColor("#60779b"), 2))
                            p.drawPolyline(polygon([(x - i * 21, y), (x, y), (x, y - j * 21)]))
                    label(p, (0, h / 2 - 30, w, 27), "Camera off", 18, WHITE, CENTER, True)
                    label(p, (0, h / 2, w, 26), "Start dictation or open a video", 13, MUTED, CENTER)
                return
            image = f.image
            scale = min(w / image.shape[1], h / image.shape[0])
            left, top = (w - image.shape[1] * scale) / 2, (h - image.shape[0] * scale) / 2
            p.save()
            p.translate(w, 0)
            p.scale(-1, 1)
            p.drawImage(QRectF(left, top, w - 2 * left, h - 2 * top), raster(image))
            if tracked and self.overlay and self.kind == "camera":
                xy = f.xyz[:, :2] * scale + [left, top]
                p.setPen(QPen(QColor(214, 234, 255, 163), 2.1, Qt.SolidLine, Qt.RoundCap))
                p.drawPoints(polygon(xy))
                p.setPen(QPen(QColor(TEAL), 1.4))
                for group in ANCHORS[:3]:
                    p.drawEllipse(QPointF(*xy[group].mean(0)), 4, 4)
                contours(p, xy)
            p.restore()
            p.fillRect(QRectF(10, 10, 128, 28), QColor(13, 27, 46, 220))
            label(
                p,
                (10, 10, 128, 28),
                "●   Face tracked" if tracked else "○   Find a face",
                12,
                TEAL if tracked else CORAL,
                CENTER,
                True,
            )
        elif self.kind == "loupe":
            if tracked:
                center = f.xyz[OUTER, :2].mean(0)
                scale = min(w / (1.44 * f.width), (h - 27) / (0.86 * f.width))
                origin = np.array([w / 2, (h - 27) / 2]) - center * scale
                p.save()
                p.translate(w, 0)
                p.scale(-1, 1)
                p.drawImage(
                    QRectF(*origin, f.image.shape[1] * scale, f.image.shape[0] * scale), raster(f.image)
                )
                contours(
                    p,
                    f.xyz[:, :2] * scale + origin,
                    None if f.tongue is None else f.tongue * scale + origin,
                    True,
                )
                p.restore()
            else:
                xy = REFERENCE[:, :2]
                xy = (xy - xy[OUTER].mean(0)) * min(w * 0.15, (h - 28) * 0.36) + [w / 2, (h - 27) / 2]
                contours(p, xy, dots=True)
            p.fillRect(QRectF(0, h - 26, w, 26), QColor(NAVY))
            for i, (txt, color) in enumerate(
                [("Outer lip", TEAL), ("Inner lip", CORAL), ("Tongue est.", GOLD)]
            ):
                label(p, (i * w / 3, h - 27, w / 3, 25), "● " + txt, 12, color, CENTER)
        elif self.kind == "input":
            side = min(w - 12, h - 12)
            r = QRectF((w - side) / 2, (h - side) / 2, side, side)
            if tracked:
                p.setRenderHint(QPainter.SmoothPixmapTransform, False)
                p.drawImage(r, raster(f.crop[4:92, 4:92].copy()))
            else:
                p.setPen(QColor("#415570"))
                p.drawRect(r)
                label(p, (0, 0, w, h), "88 × 88", 14, MUTED, CENTER)
        elif self.kind == "motion":
            self.graph(p, w, h)
        else:
            self.meters(p, w, h, f if tracked else None)

    def graph(self, p, w, h):
        h -= 28
        for y in (10, h * 0.33, h * 0.66, h - 5):
            p.setPen(QColor("#273a54"))
            p.drawLine(12, int(y), w - 12, int(y))
        for i, (name, color, maximum) in enumerate([("Motion", IRIS, 24), ("Lip gap", TEAL, 0.6)]):
            path = QPainterPath()
            for j, sample in enumerate(self.history):
                x = w - 12 - (len(self.history) - 1 - j) * (w - 24) / 160
                y = h - 5 - min(1, sample[i] / maximum) * (h - 15)
                (path.moveTo if not j else path.lineTo)(x, y)
            p.setPen(QPen(QColor(color), 1.7))
            p.drawPath(path)
            val = f"{self.history[-1][i]:.2f}" if self.history else "—"
            label(p, (i * w / 2, h, w / 2, 26), f"●  {name}   {val}", 12, color, CENTER)

    def meters(self, p, w, h, f):
        channels = [
            ("Jaw open", "jawOpen"),
            ("Pucker", "mouthPucker"),
            ("Funnel", "mouthFunnel"),
            ("Smile", "mouthSmile"),
            ("Stretch", "mouthStretch"),
            ("Lower lip down", "mouthLowerDown"),
            ("Upper lip up", "mouthUpperUp"),
            ("Press", "mouthPress"),
        ]
        unit = (h - 68) / len(channels)
        for i, (title, key) in enumerate(channels):
            y = unit * i + 1
            scores = f.scores if f and f.scores else {}
            value = scores.get(key, (scores.get(key + "Left", 0) + scores.get(key + "Right", 0)) / 2)
            label(p, (15, y, w - 30, unit - 7), title, 13)
            label(p, (15, y, w - 30, unit - 7), f"{value:.0%}" if scores else "—", 13, TEAL, RIGHT)
            p.fillRect(QRectF(15, y + unit - 6, w - 30, 4), QColor("#30425e"))
            p.fillRect(QRectF(15, y + unit - 6, (w - 30) * value, 4), QColor(TEAL))
        label(p, (15, h - 60, w - 30, 24), "Tongue estimate", 13, GOLD)
        label(
            p,
            (15, h - 60, w - 30, 24),
            "Possible" if f and f.tongue is not None else "Unseen" if f else "—",
            13,
            GOLD,
            RIGHT,
        )
        label(
            p,
            (15, h - 33, w - 30, 23),
            f"{f.width:.0f} px wide    ·    Gap {f.opening:.0%}" if f else "Waiting for landmarks",
            12,
            MUTED,
        )
