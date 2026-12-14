"""Application setting: show calculated intensities with f′ and f″.

Stored in the application settings, not in projects, so saved projects stay
unchanged. Quantitative analysis and peak-to-phase assignment always use the
anomalous terms; this setting only changes what pages display.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QSettings, QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox

from ..localization import localised

SETTINGS_KEY = "diffraction/anomalous_scattering"


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
    if isinstance(value, int):
        return bool(value)
    return default


class AnomalousScatteringSetting(QObject):
    """One switch shared by every page; on by default.

    Without ``settings`` the value lives only in memory (pages built on
    their own, tests).
    """

    changed = Signal(bool)

    def __init__(self, settings: QSettings | None = None, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        saved = settings.value(SETTINGS_KEY, True) if settings is not None else True
        self.enabled = _as_bool(saved, True)

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        self.enabled = enabled
        if self.settings is not None:
            self.settings.setValue(SETTINGS_KEY, enabled)
            self.settings.sync()
        self.changed.emit(enabled)


def anomalous_check_text() -> str:
    return localised("Anomalous scattering (f′, f″)",
                     "Diffusion anomale (f′, f″)",
                     "Аномальное рассеяние (f′, f″)")


def anomalous_check_tooltip() -> str:
    return localised(
        "Calculated intensities include the dispersion terms f′ and f″ "
        "(EPDL97) for the preset spectral lines. A custom wavelength uses f₀ "
        "only. The setting applies to the whole application.",
        "Les intensités calculées incluent les termes de dispersion f′ et f″ "
        "(EPDL97) pour les raies prédéfinies. Une longueur d’onde personnalisée "
        "n’utilise que f₀. Le réglage s’applique à toute l’application.",
        "Расчётные интенсивности учитывают дисперсионные поправки f′ и f″ "
        "(EPDL97) для линий из списка излучений. Для своей длины волны "
        "используется только f₀. Настройка действует во всей программе.",
    )


class AnomalousCheckBox(QCheckBox):
    """Checkbox kept in step with an AnomalousScatteringSetting."""

    def __init__(self, setting: AnomalousScatteringSetting, parent=None) -> None:
        super().__init__(parent)
        self.setting = setting
        self.setChecked(setting.enabled)
        self.toggled.connect(setting.set_enabled)
        setting.changed.connect(self._sync)
        self.retranslate()

    def _sync(self, enabled: bool) -> None:
        with QSignalBlocker(self):
            self.setChecked(enabled)

    def retranslate(self) -> None:
        self.setText(anomalous_check_text())
        self.setToolTip(anomalous_check_tooltip())
