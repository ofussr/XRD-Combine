"""Read-only comparison with the profile deposited in a powder CIF."""
from __future__ import annotations

from html import escape
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QAbstractTableModel
from PySide6.QtWidgets import (QDialog, QLabel, QTabWidget, QTableView,
                               QVBoxLayout, QWidget)

from .powder_plots import style_profile
from ..localization import localised as tr
from ..models.viewer import d_to_two_theta, is_two_theta


class _Data(QAbstractTableModel):
    """Format only the visible rows of a long scan."""
    def __init__(self, parent, columns):
        super().__init__(parent)
        self.headers = list(columns)
        self.columns = list(columns.values())

    def rowCount(self, parent=None):
        return len(self.columns[0]) if self.columns else 0

    def columnCount(self, parent=None):
        return len(self.headers)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section] if orientation == Qt.Orientation.Horizontal else str(section+1)

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            value = self.columns[index.column()][index.row()]
            if isinstance(value, float):
                return f"{value:.12g}" if np.isfinite(value) else "—"
            return "—" if value is None else str(value)


class PowderProfileDialog(QDialog):
    def __init__(self, parent, document):
        super().__init__(parent)
        self.setWindowTitle(f"pdCIF · {document.name}")
        self.resize(990, 670)
        scan = document.payload
        pd = scan.metadata["pdcif"]
        layout = QVBoxLayout(self)
        heading = QLabel()
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        heading.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        heading.setText(f"{pd['block_id']}    ·    {pd['y_tag']}    ·    N = {len(scan.x)}"
                        f"    ·    {tr('Weights', 'Poids', 'Веса')} — {pd['weight_source']}")
        if "processing" not in scan.metadata and "difference" in pd and pd["sigma"] is not None:
            valid = np.isfinite(pd["difference"]) & (pd["sigma"] > 0)
            norm = np.linalg.norm(scan.y[valid]/pd["sigma"][valid])
            if norm:
                rwp = np.linalg.norm(pd["difference"][valid]/pd["sigma"][valid])/norm
                heading.setText(heading.text()+f"    ·    Rwp = {rwp*100:.4f}%")
        layout.addWidget(heading)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        pane = QWidget()
        self.tabs.addTab(pane, tr("Profile", "Profil", "Профиль"))
        box = QVBoxLayout(pane)
        self.plot = pg.PlotWidget()
        box.addWidget(self.plot, 4)
        self.residual = pg.PlotWidget() if "difference" in pd else None
        style_profile(self.palette(), self.plot, self.residual)
        self.plot.setLabel("left", "I")
        self.plot.plot(scan.x, scan.y, pen=pg.mkPen("#549ed4", width=1.3),
                       name="Icalc" if pd["calculated_only"] else "Iobs")
        axis = "2θ (°)" if is_two_theta(scan.axis_name) else scan.axis_name
        columns = {axis: scan.x, pd["y_tag"]: scan.y}
        if "point_id" in pd:
            columns["ID"] = pd["point_id"]
        for key, name, colour in (("calculated", "Icalc", "#eb8847"),
                                  ("background", "Ibkg", "#22aa94")):
            if key in pd:
                self.plot.plot(scan.x, pd[key], name=name, pen=pg.mkPen(colour, width=1.5),
                               connect="finite")
                columns[name] = pd[key]
        if "difference" in pd:
            self.residual.setLabel("left", "Iobs − Icalc")
            self.residual.addLine(y=0, pen=pg.mkPen("#808080"))
            self.residual.plot(scan.x, pd["difference"], pen="#9c7cd6", connect="finite")
            self.residual.setLabel("bottom", axis)
            box.addWidget(self.residual, 1)
            columns["Iobs − Icalc"] = pd["difference"]
        else:
            self.plot.setLabel("bottom", axis)
        sigma = pd["sigma"]
        if sigma is not None:
            mask = sigma <= 0
            columns["σ"] = np.where(mask, np.nan, sigma)
            columns["w"] = np.divide(1., sigma**2, out=np.zeros_like(sigma), where=~mask)
            if np.any(mask):
                self.plot.plot(scan.x[mask], scan.y[mask], pen=None, symbol="x", symbolSize=8,
                               symbolPen="#df4459", name=tr("Excluded", "Exclus", "Исключены"))
        if isinstance(pd.get("count_time"), np.ndarray):
            columns["t (s)"] = pd["count_time"]
        for key, values in pd["columns"].items():
            if key not in (pd.get("background_tag"), "_pd_calc_intensity_total" if
                           "calculated" in pd and not pd["y_tag"].endswith("_net") else None):
                columns.setdefault(key, values)
        self._table(tr("Points", "Points", "Точки"), columns)
        if pd["phases"]:
            self._table(tr("Phases", "Phases", "Фазы"),
                        {label: [p[k] for p in pd["phases"]] for label, k in (
                            ("ID", "id"), (tr("Phase", "Phase", "Фаза"), "name"),
                            (tr("Block", "Bloc", "Блок"), "block"), ("mass %", "mass"))})
        refs = pd["reflections"]
        if refs:
            self._reflections(scan, pd, refs)
        entries = [(k, pd[k]) for k in ("block_id", "group", "method", "probe", "x_tag", "y_tag",
                    "weight_source", "omitted", "background_tag") if pd.get(k) not in (None, "")]
        if np.isscalar(pd.get("count_time")):
            entries.append(("t (s)", pd["count_time"]))
        entries.extend((name, f"{wave:.12g} Å × {weight:g}") for name, wave, weight in pd["radiation"])
        entries.extend(pd["statistics"].items())
        entries.extend(pd["source_fields"].items())
        self._table(tr("Source data", "Données source", "Данные файла"),
                    {tr("Field", "Champ", "Поле"): [k for k, v in entries],
                     tr("Value", "Valeur", "Значение"): [v for k, v in entries]})

    def _table(self, title, columns):
        view = QTableView()
        view.setModel(_Data(view, columns))
        view.setAlternatingRowColors(True)
        view.horizontalHeader().setResizeContentsPrecision(60)
        view.resizeColumnsToContents()
        view.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(view, title)

    def _reflections(self, scan, pd, refs):
        d = np.array([r["d"] for r in refs])
        phase_codes = np.array([r["phase"] for r in refs])
        angles = np.array([r["angle"] for r in refs])
        fields = {"ID": phase_codes, "h k l": [" ".join(r["hkl"]) for r in refs], "d (Å)": d,
                  "2θ (°)": angles}
        if is_two_theta(scan.axis_name):
            for i, (name, wave, _) in enumerate(pd["radiation"]):
                calculated = d_to_two_theta(d, wave)
                calculated = calculated*scan.metadata.get("x_scale", 1.) + scan.metadata.get("shift", 0.)
                fields[f"2θ(d) · {name}"] = calculated
                if i == 0:
                    angles = np.where(np.isfinite(angles), angles, calculated)
            ticks = angles
        elif scan.axis_name == "d":
            ticks = d
        else:
            ticks = np.full(len(refs), np.nan)
        self._table(tr("Reflections", "Réflexions", "Отражения"), fields)
        colours = ("#5d9cca", "#d6894e", "#8a74cb", "#308478")
        span = np.ptp(scan.y) or 1.
        for i, code in enumerate(dict.fromkeys(phase_codes)):
            x = ticks[(phase_codes == code) & (ticks >= scan.x[0]) & (ticks <= scan.x[-1])]
            if len(x):
                phase = next((p for p in pd["phases"] if p["id"] == code), {})
                label = str(phase.get("name") or code or f"#{i+1}")
                if phase.get("mass") not in (None, ".", "?"):
                    label += f"  {phase['mass']} %"
                self.plot.plot(x, np.full(len(x), scan.y.min() - span*.05*(i+1)),
                               pen=None, symbol="|", symbolSize=10,
                               symbolPen=colours[i % len(colours)], name=escape(label))
