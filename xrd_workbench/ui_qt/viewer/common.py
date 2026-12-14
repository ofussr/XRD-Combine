"""Shared constants, small records and helpers of the Viewer page."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QSizePolicy, QTreeWidget, QWidget
from ...models.scan import Scan1D
from ...models.viewer import axis_key
from ...services.peak_fitting import VoigtRegionFit
from ...services.full_peak_search import PeakCandidate
from ..reference_peaks import reference_peak_path
from ..full_peak_search_dialog import FullPeakSearchDialog


# Values offered for the background change scale (source-axis units, degrees for 2θ).
BACKGROUND_SCALE_PRESETS = (1.0, 2.0, 3.0, 5.0, 8.0)
SCROLL_RESOLUTION = 10_000
DEFAULT_PHASE_LIMITS = (5.0, 120.0)
DISABLED_PLACEHOLDER_STYLE = "QPushButton:disabled { color: #c62828; }"


@dataclass(frozen=True)
class PendingPeakFit:
    uid: str
    axis_name: str
    result: VoigtRegionFit
    selected_source_x: np.ndarray
    selected_source_y: np.ndarray
    source_x: np.ndarray
    source_background: np.ndarray
    source_fitted: np.ndarray
    source_centers: tuple[float, ...]
    fit_x_scale: float
    fit_y_factor: float
    manual: bool = False
    replace_number: int | None = None
    # Background level marked by a drawn gesture (kept as the user's hint).
    hint_level: float | None = None


@dataclass(frozen=True)
class _FullPeakReview:
    uid: str
    scan: Scan1D
    axis: str
    candidates: tuple[PeakCandidate, ...]
    dialog: FullPeakSearchDialog
    measured_y: np.ndarray


def _reference_peak_path() -> Path:
    """Return the editable peak list used by the stable interface."""

    return reference_peak_path()


def _axis_label(name: str) -> str:
    labels = {
        "2theta": "2θ",
        "twotheta": "2θ",
        "2θ": "2θ",
        "theta": "θ",
        "omega": "ω",
        "chi": "χ",
        "phi": "φ",
        "xdrive": "X",
        "ydrive": "Y",
        "zdrive": "Z",
        "scanaxis": "X",
        "x": "X",
    }
    return labels.get(axis_key(name), name)


def _allow_horizontal_shrink(widget: QWidget) -> None:
    """Allow a control to follow the width of the scroll-area viewport."""

    widget.setMinimumWidth(0)
    policy = widget.sizePolicy()
    policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
    widget.setSizePolicy(policy)


class DocumentTree(QTreeWidget):
    """Tree with the small ``count`` compatibility used by the alpha shell tests."""

    def count(self) -> int:
        return self.topLevelItemCount()


__all__ = ["CollapsibleSection", "ViewerPage"]
