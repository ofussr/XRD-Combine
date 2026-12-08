"""Export the visible Qt plot, including labels, legends and colour scales."""

from contextlib import contextmanager
from pathlib import Path

from pyqtgraph import ScatterPlotItem
from PySide6.QtCore import QIODevice, QMarginsF, QPoint, QSaveFile, QSizeF
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPalette, QPdfWriter
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QFileDialog, QGraphicsView, QMessageBox, QWidget

from ..localization import localised, tr


_FILTERS = {f"{ext.upper()} (*.{ext})": ext for ext in ("png", "svg", "pdf")}
_DPI = 96


def _render(widget: QWidget, device) -> None:
    if widget.width() <= 1 or widget.height() <= 1:
        raise OSError(localised("The plot has no visible area.", "Le graphique n’a pas de zone visible.",
                                "У графика нет видимой области."))
    painter = QPainter()
    if not painter.begin(device):
        raise OSError(localised(
            "The plot image could not be created.", "L’image du graphique n’a pas pu être créée.",
            "Не удалось создать изображение графика."))
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(widget.rect(), widget.palette().color(QPalette.ColorRole.Window))
        # A standalone PlotWidget (RSM) overloads render with a graphics-view
        # signature. Use the QWidget overload for both a plot and a container.
        QWidget.render(widget, painter, QPoint())
    finally:
        painter.end()


@contextmanager
def _vector_graphics(widget: QWidget):
    # PyQtGraph normally draws the background from a cached pixmap.
    views = widget.findChildren(QGraphicsView)
    if isinstance(widget, QGraphicsView):
        views.insert(0, widget)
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


def plot_image(widget: QWidget) -> QImage:
    """Render a PNG/clipboard image with twice the logical screen resolution."""
    image = QImage(widget.size() * 2, QImage.Format.Format_RGB32)
    image.setDevicePixelRatio(2.)
    image.setDotsPerMeterX(round(2 * _DPI / 0.0254))
    image.setDotsPerMeterY(round(2 * _DPI / 0.0254))
    _render(widget, image)
    return image


def write_plot(widget: QWidget, path: str | Path) -> None:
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
            with _vector_graphics(widget):
                if suffix == ".svg":
                    device = QSvgGenerator(QSvgGenerator.SvgVersion.Svg11)
                    device.setOutputDevice(file)
                    device.setResolution(_DPI)
                    device.setSize(widget.size())
                    device.setViewBox(widget.rect())
                else:
                    device = QPdfWriter(file)
                    device.setResolution(_DPI)
                    # Preserve the shape and the visible limits of the plot.
                    size = QSizeF(widget.width() * 72 / _DPI, widget.height() * 72 / _DPI)
                    device.setPageSize(QPageSize(size, QPageSize.Unit.Point, "",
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


def save_plot_dialog(widget: QWidget, default_path: str | Path, *,
                     parent: QWidget | None = None, title: str | None = None) -> str | None:
    parent = parent if parent is not None else widget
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
