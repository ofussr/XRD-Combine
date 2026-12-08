"""A thin fit progress bar with a separate convergence warning colour."""

from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QProgressBar


class FitProgressBar(QProgressBar):
    def __init__(self) -> None:
        super().__init__()
        self.struggling = False
        self.setRange(0, 100)
        self.setTextVisible(False)
        self.setFixedHeight(7)

    def set_progress(self, percent: int, struggling: bool = False) -> None:
        self.struggling = struggling
        self.setValue(percent)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Midlight))
        filled = round(self.width() * max(0, self.value()) / self.maximum())
        painter.fillRect(0, 0, filled, self.height(), QColor("#28804b"))
        if self.struggling and filled:
            tip = min(filled, max(5, round(self.width() * 0.045)))
            painter.fillRect(filled - tip, 0, tip, self.height(), QColor("#cd4238"))
        painter.end()
