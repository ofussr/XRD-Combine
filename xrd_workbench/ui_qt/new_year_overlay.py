"""Automatic New Year decorations for the main workspace."""

from dataclasses import dataclass
from math import cos, sin, tau
from random import uniform
from time import monotonic

from PySide6.QtCore import QDate, QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ..application_resources import resource_path


@dataclass
class _Snowflake:
    x: float
    y: float
    speed: float
    sway: float
    radius: float


def _is_new_year(day: QDate) -> bool:
    return (day.month(), day.day()) in {(12, 31), (1, 1)}


class NewYearOverlay(QWidget):
    """Paint over the workspace and leave input to the widgets beneath it."""

    def __init__(self, workspace: QWidget) -> None:
        super().__init__(workspace)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()

        self._artwork: list[QPixmap] = []
        self._snow: list[_Snowflake] = []
        self._last_frame = 0.0
        self._animation = QTimer(self)
        self._animation.setInterval(33)
        self._animation.timeout.connect(self._advance)
        self._calendar = QTimer(self)
        self._calendar.setInterval(1000)
        self._calendar.timeout.connect(self._sync_date)
        workspace.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.parentWidget():
            kind = event.type()
            if kind == QEvent.Type.Resize:
                self.setGeometry(watched.rect())
            elif kind == QEvent.Type.Show:
                self._sync_date()
                self._calendar.start()
            elif kind == QEvent.Type.Hide:
                self._calendar.stop()
                self._animation.stop()
                self.hide()
        return super().eventFilter(watched, event)

    def _sync_date(self) -> None:
        if not _is_new_year(QDate.currentDate()):
            self._animation.stop()
            self.hide()
            return
        if self._animation.isActive():
            return
        if not self._artwork:
            for name in ("new_year_trees.png", "new_year_ded_moroz.png"):
                path = resource_path(name)
                self._artwork.append(QPixmap(str(path)) if path else QPixmap())
            self._snow = [
                _Snowflake(uniform(0, 1), uniform(0, 1), uniform(18, 52),
                           uniform(0, tau), uniform(0.9, 3.2))
                for _ in range(60)
            ]
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self._last_frame = monotonic()
        self._animation.start()

    def _advance(self) -> None:
        now = monotonic()
        elapsed = min(now - self._last_frame, 0.1)
        self._last_frame = now
        width = max(1, self.width()) + 12
        height = max(1, self.height()) + 12
        for flake in self._snow:
            flake.sway += elapsed
            flake.x = (flake.x + (7 + 10 * sin(flake.sway)) * elapsed / width) % 1
            flake.y = (flake.y + flake.speed * elapsed / height) % 1
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        for right, artwork in enumerate(self._artwork):
            if artwork.isNull():
                continue
            height = min(96, self.height() / 7)
            width = height * artwork.width() / artwork.height()
            x = self.width() - width - 8 if right else 8
            painter.drawPixmap(
                QRectF(x, self.height() - height - 8, width, height),
                artwork, QRectF(artwork.rect()),
            )

        outline_color = QColor(74, 118, 161, 100)
        outline = QPen(outline_color, 0.85)
        crystal_outline = QPen(outline_color, 2)
        snow = QPen(QColor(239, 248, 255, 180), 0.85)
        painter.setBrush(QColor(231, 246, 255, 160))
        for flake in self._snow:
            center = QPointF(
                flake.x * (self.width() + 12) - 6,
                flake.y * (self.height() + 12) - 6,
            )
            if flake.radius < 2.6:
                painter.setPen(outline)
                painter.drawEllipse(center, flake.radius / 2, flake.radius / 2)
                continue
            for pen in (crystal_outline, snow):
                painter.setPen(pen)
                for axis in range(3):
                    angle = flake.sway / 4 + axis * tau / 6
                    arm = QPointF(cos(angle) * flake.radius, sin(angle) * flake.radius)
                    painter.drawLine(center - arm, center + arm)
        painter.end()
