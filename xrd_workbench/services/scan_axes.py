"""Giving a two-column (XY) measurement its physical abscissa. No Qt imports."""

from __future__ import annotations

from ..models.analysis import LineSettings, MeasurementAnalysis
from ..models.scan import Scan1D, assign_text_axis

# θ and d are converted to 2θ (d with the radiation's first wavelength).
ASSIGNABLE_AXES = ("2Theta", "Theta", "Omega", "Phi", "Chi", "d")


def assign_measurement_axis(analysis: MeasurementAnalysis, uid: str, scan: Scan1D,
                            axis_name: str, *, wavelength: float | None = None) -> None:
    """Assign ``axis_name`` to the XY column and carry the accepted results.

    The column values are unchanged for an angle, so peaks, the background
    and line settings move to the new axis name. θ and d become 2θ: the
    coordinates change, so results of the old axis are removed.
    Raises XRDDataError (not an XY file, d out of range) without changes.
    """
    if axis_name not in ASSIGNABLE_AXES:
        raise ValueError(f"Unknown axis {axis_name!r}")
    old = scan.axis_name
    unchanged = scan.metadata.get("text_column_axis", old) == old
    assign_text_axis(scan, axis_name, assumed=False, wavelength=wavelength)
    if unchanged and scan.axis_name == axis_name:
        analysis.rename_axis(uid, old, axis_name)
    else:
        with analysis.batch():
            analysis.clear_peaks(uid, old)
            analysis.clear_background(uid, old)
            analysis.set_line_settings(uid, old, LineSettings())
            analysis.set_smoothing(uid, old, None)


__all__ = ["ASSIGNABLE_AXES", "assign_measurement_axis"]
