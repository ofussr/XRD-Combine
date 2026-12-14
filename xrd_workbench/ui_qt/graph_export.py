"""Non-modal publication plot for a selected measurement or a fitted pattern."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PySide6.QtCore import QIODevice, QRect, QSaveFile, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QDialog, QDoubleSpinBox, QFileDialog, QFontComboBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from ..localization import localised as tr
from ..models.viewer import is_two_theta
from ..models.phase_scan import angular_axis
from .phase_figure import Band, CURVES, Figure, Mark, PHASES, Style, WIDTH, draw


def radiation(lines):
    return "    ·    ".join(f"{line}  {wl:g} Å" for line, wl, _ in lines)


def save_figure(path, data, style, pixels):
    target = QSaveFile(str(path))
    if not target.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(target.errorString())
    try:
        scale = pixels/WIDTH
        height = round(scale*style.height(data))
        svg = Path(path).suffix.lower() == ".svg"
        if svg:
            device = QSvgGenerator()
            device.setOutputDevice(target)
            device.setTitle(style.title)
            device.setSize(QSize(pixels, height))
            device.setViewBox(QRect(0, 0, pixels, height))
            device.setResolution(300)
        else:
            if height*pixels > 45000000:
                raise ValueError(tr("Reduce the PNG width.", "Réduisez la largeur PNG.",
                                    "Уменьшите ширину PNG."))
            device = QImage(pixels, height, QImage.Format.Format_RGB32)
            if device.isNull():
                raise OSError("QImage")
            device.setDotsPerMeterX(11811)
            device.setDotsPerMeterY(11811)
        painter = QPainter(device)
        if not painter.isActive():
            raise OSError(target.errorString())
        try:
            painter.scale(scale, scale)
            draw(painter, data, style)
        finally:
            painter.end()
        if not svg and not device.save(target, "PNG"):
            raise OSError(target.errorString())
        if not target.commit():
            raise OSError(target.errorString())
    except Exception:
        target.cancelWriting()
        raise


class Preview(QWidget):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.style_data = None
        self.setMinimumSize(260, 210)

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor("#e6ecf1"))
            if not self.style_data:
                return
            h = self.style_data.height(self.data)
            scale = min((self.width()-24)/WIDTH, (self.height()-24)/h)
            p.translate((self.width()-WIDTH*scale)/2, (self.height()-h*scale)/2)
            p.scale(scale, scale)
            draw(p, self.data, self.style_data)
        finally:
            p.end()


class GraphExport(QDialog):
    def __init__(self, parent, data):
        super().__init__(parent)
        self.setWindowTitle(tr("Graph export", "Mise en forme et export du graphique",
                               "Оформление и экспорт графика"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1240, 825)
        self.data = data
        layout = QHBoxLayout(self)
        self.preview = Preview(data)
        layout.addWidget(self.preview, 1)
        sidebar = QVBoxLayout()
        layout.addLayout(sidebar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(310)
        content = QWidget()
        scroll.setWidget(content)
        sidebar.addWidget(scroll)
        form = QFormLayout(content)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.title = QLineEdit(data.title)
        form.addRow(tr("Title", "Titre", "Заголовок"), self.title)
        self.font_box = QFontComboBox()
        self.font_box.setMinimumWidth(115)
        self.font_box.setCurrentFont(QFont("DejaVu Sans"))
        form.addRow(tr("Font", "Police", "Шрифт"), self.font_box)
        self.pixels = QSpinBox()
        self.pixels.setRange(600, 7200)
        self.pixels.setValue(2520)
        self.pixels.setSingleStep(120)
        self.pixels.setSuffix(" px")
        form.addRow(tr("Width", "Largeur", "Ширина"), self.pixels)

        def number(label, low, high, value, step, digits=2):
            box = QDoubleSpinBox()
            box.setDecimals(digits)
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(value)
            box.setKeyboardTracking(False)
            form.addRow(label, box)
            return box

        self.stroke = number(tr("Line width", "Épaisseur", "Толщина линий"), .3, 5, 1, .1)
        self.threshold = number(tr("Min. I, %", "I min., %", "Порог I, %"), 0, 100, 1., .5)

        def option(label, available=True):
            box = QCheckBox(label)
            box.setChecked(available)
            box.setEnabled(available)
            form.addRow(box)
            return box

        self.ticks = option(tr("Reflection positions", "Raies", "Позиции отражений"), bool(data.bands))
        self.bg = option(tr("Background", "Fond", "Фон"), data.background is not None)
        self.diff = option(tr("Difference", "Différence", "Разность"), data.difference is not None)
        self.detail = option(tr("Detail", "Agrandissement", "Увеличенный участок"))
        a, b = data.detail_range()
        low, high = float(data.x[0]), float(data.x[-1])
        step = (high-low)/1000
        self.low = number(tr("From", "De", "От"), low, high, a, step, 6)
        self.high = number(tr("To", "À", "До"), low, high, b, step, 6)
        self.parts = option(tr("Contributions", "Contributions", "Вклады фаз"),
                            any(b.curve is not None for b in data.bands))
        self.labels = option(tr("Index labels", "Indices", "Индексы hkl"), bool(data.bands))
        names = [tr("Observed", "Mesure", "Измерение"), tr("Calculated", "Calcul", "Расчёт"),
                 tr("Background", "Fond", "Фон"), tr("Difference", "Différence", "Разность")]
        self.colours = list(CURVES)+[PHASES[i % len(PHASES)] for i in range(len(data.bands))]
        for i, label in enumerate(names+[b.name for b in data.bands]):
            if i in (1, 2, 3) and [None, data.calculated, data.background, data.difference][i] is None:
                continue
            button = QPushButton()
            self.colour_button(button, i)
            button.clicked.connect(lambda _, k=i, widget=button: self.choose_colour(widget, k))
            name = QLabel()
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setText(name.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, 155))
            name.setToolTip(label)
            form.addRow(name, button)

        self.note = QLabel()
        self.note.setWordWrap(True)
        sidebar.addWidget(self.note)
        row = QHBoxLayout()
        sidebar.addLayout(row)
        self.png, self.svg = QPushButton("PNG"), QPushButton("SVG")
        for button, fmt in ((self.png, "png"), (self.svg, "svg")):
            button.setAutoDefault(False)
            row.addWidget(button)
            button.clicked.connect(lambda _, form=fmt: self.export(form))
        self.title.textChanged.connect(self.update_preview)
        self.font_box.currentFontChanged.connect(self.update_preview)
        for option_box in content.findChildren(QCheckBox):
            option_box.toggled.connect(self.update_preview)
        for number_box in content.findChildren(QDoubleSpinBox):
            number_box.valueChanged.connect(self.update_preview)
        self.pixels.valueChanged.connect(self.update_preview)
        self.update_preview()

    def colour_button(self, button, i):
        colour = self.colours[i]
        foreground = "#182634" if QColor(colour).lightness() > 152 else "white"
        button.setStyleSheet(f"background-color:{colour}; color:{foreground}; padding:4px;")
        button.setText(colour.upper())

    def choose_colour(self, button, i):
        colour = QColorDialog.getColor(QColor(self.colours[i]), self)
        if colour.isValid():
            self.colours[i] = colour.name()
            self.colour_button(button, i)
            self.update_preview()

    def update_preview(self, *_):
        a, b = self.low.value(), self.high.value()
        detail = self.detail.isChecked()
        for box in (self.low, self.high):
            box.setEnabled(detail)
        self.labels.setEnabled(detail and bool(self.data.bands))
        self.parts.setEnabled(detail and any(b.curve is not None for b in self.data.bands))
        valid = not detail or (b > a and np.searchsorted(self.data.x, b, side="right")
                               - np.searchsorted(self.data.x, a) >= 2)
        style = Style(self.title.text(), self.font_box.currentFont().family(), self.stroke.value(),
                      tuple(self.colours), self.threshold.value(), (a, b) if detail else None,
                      self.diff.isChecked(), self.parts.isChecked(), self.bg.isChecked(),
                      self.labels.isChecked(), self.ticks.isChecked())
        pixels = self.pixels.value()
        size = f"{pixels} × {round(pixels*style.height(self.data)/WIDTH)} px"
        self.note.setText(size if valid else tr("Select at least two samples.",
                          "Choisir au moins deux points.", "Выберите хотя бы две точки."))
        for button in (self.png, self.svg):
            button.setEnabled(bool(valid))
        self.preview.style_data = style if valid else None
        self.preview.update()

    def export(self, fmt):
        path, _ = QFileDialog.getSaveFileName(self, self.windowTitle(), "XRD."+fmt,
                                               f"{fmt.upper()} (*.{fmt})")
        if not path:
            return
        if not path.lower().endswith("."+fmt):
            path += "."+fmt
            if Path(path).exists() and QMessageBox.question(
                self, self.windowTitle(), tr("Replace file?", "Remplacer le fichier ?",
                                             "Заменить файл?")+"\n"+path) != QMessageBox.StandardButton.Yes:
                return
        try:
            save_figure(path, self.data, self.preview.style_data, self.pixels.value())
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.note.setText(Path(path).name)


def _open(parent, data):
    old = getattr(parent, "figure_window", None)
    if old is not None:
        old.close()
        old.deleteLater()
    parent.figure_window = GraphExport(parent, data)
    parent.figure_window.show()


def show_viewer(viewer):
    item = viewer._selected_item()
    if not item or item.scan is None or not item.visible:
        return
    try:
        x, y = item.display_arrays()
        x = viewer._display_x_values(item, x)
        selected = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        selected = selected[np.argsort(x[selected], kind="stable")]
        x, y = x[selected], y[selected]
        if len(x) < 2 or x[-1] <= x[0]:
            raise ValueError(tr("Invalid axis", "Axe invalide", "Недопустимая ось"))
        source = item.scan
        axis = source.axis_name
        subtitle = radiation(viewer.radiation_settings.lines())
        if is_two_theta(axis):
            if viewer.viewer_state.plot.x_display_mode == "d":
                axis = "d, Å"
                subtitle = f"λ = {viewer.viewer_state.plot.display_wavelength:g} Å"
            else:
                axis = "2θ, °"
        bands = []
        if angular_axis(source.axis_name) == viewer.phase_scan_controls.axis:
            for phase in viewer.viewer_state.visible_phases():
                rows = viewer._rows_for(phase, (x[0], x[-1]))
                marks = tuple(Mark(viewer._phase_x(row), row.intensity, row.hkl, row.radiation)
                              for row in rows if x[0] <= viewer._phase_x(row) <= x[-1])
                bands.append(Band(phase.name, marks))
        bg = viewer._background_for(item)
        background = None if bg is None else bg.values(source.x[selected])*item.y_factor+item.y_shift
        _open(viewer, Figure(item.name, x, y, tuple(bands), subtitle, axis, background=background))
    except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
        QMessageBox.warning(viewer, viewer.figure_button.text(), str(exc))


def show_refinement(editor):
    if editor.result is None or editor.latest is None:
        return
    data = editor.latest["data"]
    method = {"rietveld": "Rietveld", "pawley": "Pawley", "le_bail": "Le Bail"}[data["mode"]]
    if not data["converged"]:
        method += " · " + tr("Trial", "Essai", "Пробный расчёт")
    _open(editor, Figure.from_fit(editor.item.name, editor.x, editor.y,
          [row[1] for row in editor.sources], editor.result, method+"    ·    "+radiation(data["lines"])))
