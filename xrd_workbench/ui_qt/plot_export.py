"""Export the visible Qt plot, including labels, legends and colour scales.

A list of widgets is exported as one picture, the widgets placed side by side
(the calculated pole figure with its structure drawing).
"""

from contextlib import contextmanager
from pathlib import Path

from pyqtgraph import ScatterPlotItem
from PySide6.QtCore import QIODevice, QMarginsF, QPoint, QRect, QSaveFile, QSize, QSizeF
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPalette, QPdfWriter
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QFileDialog, QGraphicsView, QMessageBox, QWidget

from ..localization import localised, tr


_FILTERS = {f"{ext.upper()} (*.{ext})": ext for ext in ("png", "svg", "pdf")}
_DPI = 96


def _parts(widget) -> list[QWidget]:
    return list(widget) if isinstance(widget, (list, tuple)) else [widget]


def _size(parts: list[QWidget]) -> QSize:
    return QSize(sum(part.width() for part in parts), max(part.height() for part in parts))


def _render(widget, device) -> None:
    parts = _parts(widget)
    if any(part.width() <= 1 or part.height() <= 1 for part in parts):
        raise OSError(localised("The plot has no visible area.", "Le graphique n’a pas de zone visible.",
                                "У графика нет видимой области."))
    painter = QPainter()
    if not painter.begin(device):
        raise OSError(localised(
            "The plot image could not be created.", "L’image du graphique n’a pas pu être créée.",
            "Не удалось создать изображение графика."))
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(QRect(QPoint(), _size(parts)),
                         parts[0].palette().color(QPalette.ColorRole.Window))
        left = 0
        for part in parts:
            # A standalone PlotWidget (RSM) overloads render with a graphics-view
            # signature. Use the QWidget overload for both a plot and a container.
            QWidget.render(part, painter, QPoint(left, 0))
            left += part.width()
    finally:
        painter.end()


@contextmanager
def _vector_graphics(widget):
    # PyQtGraph normally draws the background from a cached pixmap.
    views = []
    for part in _parts(widget):
        if isinstance(part, QGraphicsView):
            views.append(part)
        views.extend(part.findChildren(QGraphicsView))
    cached = [(view, view.cacheMode()) for view in views]
    symbols = {
        item for view in views if view.scene() is not None
        for item in view.scene().items() if isinstance(item, ScatterPlotItem)
    }
    try:
        for view, _previous in cached:
            view.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)
        for item in symbols:
            item.setExportMode(True)
        yield
    finally:
        for item in symbols:
            item.setExportMode(False)
        for view, previous in cached:
            view.setCacheMode(previous)


def plot_image(widget) -> QImage:
    """Render a PNG/clipboard image with twice the logical screen resolution."""
    image = QImage(_size(_parts(widget)) * 2, QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(2.)
    image.setDotsPerMeterX(round(2 * _DPI / 0.0254))
    image.setDotsPerMeterY(round(2 * _DPI / 0.0254))
    _render(widget, image)
    return image


def write_plot(widget, path: str | Path) -> None:
    suffix = Path(path).suffix.lower()
    if suffix not in {".png", ".svg", ".pdf"}:
        raise ValueError(localised(
            "Choose PNG, SVG or PDF.", "Choisissez PNG, SVG ou PDF.", "Выберите PNG, SVG или PDF."))
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    try:
        if suffix == ".png":
            if not plot_image(widget).save(file, "PNG"):
                raise OSError(file.errorString())
        else:
            size = _size(_parts(widget))
            with _vector_graphics(widget):
                if suffix == ".svg":
                    device = QSvgGenerator(QSvgGenerator.SvgVersion.Svg11)
                    device.setOutputDevice(file)
                    device.setResolution(_DPI)
                    device.setSize(size)
                    device.setViewBox(QRect(QPoint(), size))
                else:
                    device = QPdfWriter(file)
                    device.setResolution(_DPI)
                    # Preserve the shape and the visible limits of the plot.
                    points = QSizeF(size.width() * 72 / _DPI, size.height() * 72 / _DPI)
                    device.setPageSize(QPageSize(points, QPageSize.Unit.Point, "",
                                                 QPageSize.SizeMatchPolicy.ExactMatch))
                    device.setPageMargins(QMarginsF(), QPageLayout.Unit.Point)
                try:
                    _render(widget, device)
                finally:
                    del device
        if not file.commit():
            raise OSError(file.errorString())
    finally:
        if file.isOpen():
            file.cancelWriting()


def save_plot_dialog(widget, default_path: str | Path, *,
                     parent: QWidget | None = None, title: str | None = None) -> str | None:
    parent = parent if parent is not None else _parts(widget)[0]
    path, selected = QFileDialog.getSaveFileName(
        parent, title or tr("text.save_figure"), str(Path(default_path).with_suffix("")),
        ";;".join(_FILTERS),
    )
    if not path:
        return None
    target = Path(path)
    if not target.suffix:
        target = target.with_suffix("." + _FILTERS.get(selected, "png"))
    try:
        write_plot(widget, target)
    except (OSError, ValueError) as error:
        QMessageBox.critical(parent, tr("text.save_error"), str(error))
        return None
    return str(target)
