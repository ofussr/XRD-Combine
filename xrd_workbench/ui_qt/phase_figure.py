"""One device-independent drawing for the phase plot, preview and both exports."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from ..localization import localised as tr

INK = "#162f48"
MUTED = "#506d88"
GRID = "#dbe6f0"
PHASES = ("#dc571f", "#008477", "#7351ab", "#be4071", "#3676bc", "#977311", "#596835")
CURVES = ("#8198ae", "#162f48", "#b78127", "#416fa6")
WIDTH = 1260


@dataclass(frozen=True)
class Mark:
    x: float
    intensity: float | None
    hkl: str
    line: str


@dataclass(frozen=True)
class Band:
    name: str
    marks: tuple[Mark, ...]
    curve: np.ndarray | None = None

    def visible(self, percent):
        threshold = max((m.intensity or 0. for m in self.marks), default=0.)*percent/100.
        return [m for m in self.marks if m.intensity is None or
                (m.intensity > 0 and m.intensity >= threshold)]


@dataclass(frozen=True)
class Figure:
    title: str
    x: np.ndarray
    measured: np.ndarray
    bands: tuple[Band, ...] = ()
    subtitle: str = ""
    axis: str = "2θ, °"
    calculated: np.ndarray | None = None
    background: np.ndarray | None = None
    difference: np.ndarray | None = None

    @classmethod
    def from_fit(cls, title, x, y, labels, fit, subtitle):
        bands = []
        for name, ticks, curve in zip(labels, fit.ticks, fit.phase_curves, strict=True):
            marks = tuple(Mark(pos, intensity, "("+" ".join(map(str, hkl))+")", line)
                          for line, pos, intensity, hkl in ticks)
            bands.append(Band(name, marks, np.array(curve, float)))
        return cls(title, np.array(x, float), np.array(y, float), tuple(bands), subtitle,
                   calculated=np.array(fit.calculated), background=np.array(fit.background),
                   difference=np.where(fit.used, fit.residual, np.nan))

    def detail_range(self):
        """Prefer a close pair of strong reflections from different phases."""
        lo, hi = self.x[0], self.x[-1]
        span = hi-lo
        centre = self.x[np.nanargmax(self.measured)]
        last, best = {}, 0.
        marks = []
        for i, band in enumerate(self.bands):
            visible = band.visible(1.)
            maximum = max((m.intensity or 1. for m in visible), default=1.)
            marks.extend((m.x, i, (m.intensity or 1.)/maximum) for m in visible if lo <= m.x <= hi)
        for pos, index, weight in sorted(marks):
            for other, (prev, strength) in last.items():
                if other != index and pos-prev < span*.02:
                    score = math.sqrt(strength*weight)/(1.+200*(pos-prev)/span)
                    if score > best:
                        best, centre = score, (pos+prev)*.5
            last[index] = pos, weight
        window = min(span, max(span*.055, 10*np.median(np.diff(self.x))))
        left = max(lo, min(hi-window, centre-window*.5))
        return float(left), float(left+window)


@dataclass(frozen=True)
class Style:
    title: str
    font: str
    stroke: float
    colours: tuple[str, ...]
    threshold: float
    detail: tuple[float, float] | None
    difference: bool
    parts: bool
    background: bool
    labels: bool
    ticks: bool

    def height(self, data):
        return (463 + (35*len(data.bands) if self.ticks else 0)
                + (95 if self.difference else 0) + (451 if self.detail else 0))


def _ticks(low, high, count):
    step = (high-low)/count
    if not 0 < step < math.inf:
        return []
    scale = 10.**math.floor(math.log10(step))
    step = min((m*scale for m in (1, 2, 2.5, 5, 10)), key=lambda a: abs(a-step))
    return np.arange(math.ceil(low/step-1e-8), math.floor(high/step+1e-8)+1)*step


def _range(curves, symmetric=False):
    limits = [(float(np.nanmin(y)), float(np.nanmax(y))) for y in curves
              if y is not None and len(y) and np.isfinite(y).any()]
    lower = min([0.] + [a for a, _ in limits])
    upper = max([0.] + [b for _, b in limits])
    if upper == lower:
        upper = 1.
    if symmetric:
        a = 1.05 * max(abs(lower), abs(upper))
        return -a, a
    return lower, upper+.055*(upper-lower)


def draw(p: QPainter, data: Figure, style: Style):
    """Render in logical print coordinates. Explicit path breaks respect masks in SVG."""
    height = style.height(data)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillRect(QRectF(0, 0, WIDTH, height), QColor("white"))
    left, right = 176., 1198.
    span = right-left
    obs, calc, bg, diff = style.colours[:4]
    colours = style.colours[4:]

    def line(x1, y1, x2, y2, colour, size=1, dashed=False):
        pen = QPen(QColor(colour), size)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def text(x, y, value, colour=MUTED, size=14, bold=False, align=0, limit=None):
        font = QFont(style.font)
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(colour))
        metrics = QFontMetricsF(font)
        if limit:
            value = metrics.elidedText(value, Qt.TextElideMode.ElideRight, int(limit))
        p.drawText(QPointF(x-align*metrics.horizontalAdvance(value),
                            y+(metrics.ascent()-metrics.descent())*.5), value)

    def xy_axis(top, bottom, low, high, a, b, delta=False):
        def px(x):
            return left+(x-a)*span/(b-a)

        def py(y):
            return bottom-(y-low)*(bottom-top)/(high-low)

        for val in _ticks(low, high, 3 if delta else 5):
            y = py(val)
            line(left, y, right, y, GRID if val else "#afc1d0")
            text(left-10, y, f"{val:.5g}", align=1)
        if delta:
            text(38, (top+bottom)/2, "ΔI", bold=True, align=.5)
        else:
            p.save()
            p.translate(49, (top+bottom)/2)
            p.rotate(-90)
            text(0, 0, tr("Intensity", "Intensité", "Интенсивность"), align=.5)
            p.restore()
        return px, py

    def x_axis(y, a, b, px):
        last = -math.inf
        for val in _ticks(a, b, 13):
            label = f"{val:.8g}"
            x = px(val)
            if x-last > max(45, len(label)*10):
                text(x, y+21, label, align=.5)
                last = x
        text((left+right)*.5, y+45, data.axis, bold=True, align=.5)

    def curve(x, values, px, py, colour, width=1., fill=False):
        if values is None:
            return
        path = QPainterPath()
        xx, yy = px(x), py(values)
        finite = np.isfinite(xx) & np.isfinite(yy)
        jumps = np.flatnonzero(np.diff(np.r_[False, finite, False]))
        p.setPen(QPen(QColor(colour), width*style.stroke))
        for start, end in zip(jumps[::2], jumps[1::2]):
            path.moveTo(xx[start], yy[start])
            for i in range(start+1, end):
                path.lineTo(xx[i], yy[i])
            if fill:
                part = QPainterPath(path)
                part.lineTo(xx[end-1], py(0))
                part.lineTo(xx[start], py(0))
                part.closeSubpath()
                ink = QColor(colour)
                ink.setAlpha(44)
                p.fillPath(part, ink)
        p.drawPath(path)

    text(48, 41, style.title, INK, 28, True, limit=1160)
    text(48, 78, data.subtitle, limit=1160)
    legend = [(obs, tr("Observed", "Mesure", "Измерение"))]
    if data.calculated is not None:
        legend.append((calc, tr("Calculated", "Calcul", "Расчёт")))
    if style.background:
        legend.append((bg, tr("Background", "Fond", "Фон")))
    if style.difference:
        legend.append((diff, tr("Difference", "Différence", "Разность")))
    for i, (colour, label) in enumerate(legend):
        start = 48+268*i
        line(start, 116, start+42, 116, colour, 2.4)
        text(start+54, 116, label, colour, bold=True)
    lo, hi = data.x[0], data.x[-1]
    y0, y1 = _range([data.measured, data.calculated, data.background if style.background else None])
    px, py = xy_axis(150, 382, y0, y1, lo, hi)
    rows = len(data.bands) if style.ticks else 0
    base = 385+rows*35
    if style.detail:
        a, b = style.detail
        p.fillRect(QRectF(px(a), 150, px(b)-px(a), base-150), QColor(90, 137, 182, 38))
        for edge in (a, b):
            line(px(edge), 150, px(edge), base, "#86aacc", .8, True)
    curve(data.x, data.measured, px, py, obs, 2.45)
    if style.background:
        curve(data.x, data.background, px, py, bg, 1.3)
    curve(data.x, data.calculated, px, py, calc, 1.4)
    for i, band in enumerate(data.bands[:rows]):
        y = 403+i*35
        p.fillRect(QRectF(left, y-15, span, 30), QColor(103, 140, 171, 24))
        text(left-14, y, band.name, colours[i], bold=True, align=1, limit=150)
        for mark in band.visible(style.threshold):
            if lo <= mark.x <= hi:
                line(px(mark.x), y-11, px(mark.x), y+11, colours[i], 1.9)
    x_axis(base, lo, hi, px)
    if style.difference:
        low, high = _range([data.difference], True)
        px, py = xy_axis(base+75, base+137, low, high, lo, hi, True)
        curve(data.x, data.difference, px, py, diff)
    if not style.detail:
        return

    divider = height-451
    line(48, divider, right, divider, GRID)
    text(48, divider+30, tr("Detail", "Agrandissement", "Увеличенный участок"), INK, 19, True)
    text(right, divider+30, f"{data.axis}    {a:.4f} – {b:.4f}", align=1)
    sl = slice(np.searchsorted(data.x, a), np.searchsorted(data.x, b, side="right"))
    xx = data.x[sl]
    values = [data.measured, data.calculated, data.background if style.background else None]
    if style.parts:
        values.extend(band.curve for band in data.bands)
    low, high = _range([v[sl] for v in values if v is not None])
    top, bottom = divider+(140 if style.labels else 63), height-80
    px, py = xy_axis(top, bottom, low, high, a, b)
    if style.parts:
        for i, band in enumerate(data.bands):
            if band.curve is not None:
                curve(xx, band.curve[sl], px, py, colours[i], 1.3, True)
    for v, colour, width in zip(values[:3], (obs, calc, bg), (2.3, 1.4, 1.2)):
        if v is not None:
            curve(xx, v[sl], px, py, colour, width)
    x_axis(bottom, a, b, px)
    if not style.labels:
        return
    # Allocate label lanes by relative intensity. Keep the order of the
    # underlying angles so that callouts for close reflections never cross.
    choices = []
    for i, band in enumerate(data.bands):
        marks = [m for m in band.visible(style.threshold) if a <= m.x <= b]
        maximum = max((m.intensity or 1. for m in marks), default=1.)
        choices.extend(((m.intensity or 1.)/maximum, i, m) for m in marks)
    strongest = sorted(choices, key=lambda row: -row[0])[:6]
    selected = sorted(strongest, key=lambda row: row[2].x)
    slots = [left+span*(j+.5)/6 for j in range(6)]
    first = 0
    for j, (_, i, mark) in enumerate(selected):
        x = px(mark.x)
        k = min(range(first, 7-len(selected)+j), key=lambda k: abs(slots[k]-x))
        first = k+1
        label = slots[k]
        part = data.bands[i].curve if style.parts else None
        signal = part if part is not None else data.measured
        target = np.interp(mark.x, xx, signal[sl])
        if not np.isfinite(target):
            continue
        colour = colours[i]
        text(label, top-40, f"{mark.hkl}  {mark.line}", colour, 14, True, align=.5, limit=164)
        text(label, top-21, f"{mark.x:.3f}", colour, align=.5)
        line(label, top-12, x, top-2, colour)
        line(x, top-2, x, py(target), colour, .9, True)
        p.setPen(QPen(QColor("white"), 1.))
        p.setBrush(QColor(colour))
        p.drawEllipse(QPointF(x, py(target)), 3.2, 3.2)
        p.setBrush(Qt.BrushStyle.NoBrush)
