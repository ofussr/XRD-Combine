"""Use file provenance when setting up a new refinement, never as fitted values."""
import numpy as np

from ..models.scan_admission import refinement_error
from ..models.radiation import PRESETS


def apply_weights(scan, x, options):
    """Use the existing sigma/excluded inputs, without embedding arrays in a recipe."""
    data = scan.metadata.get("pdcif")
    if not data:
        return
    error = refinement_error(scan)
    if error:
        from ..localization import data_error_text
        raise ValueError(data_error_text(error))
    sigma = data["sigma"]
    if sigma is None:
        return
    excluded = sigma <= 0
    options["sigma"] = sigma.copy()
    if excluded.any():
        edges = np.flatnonzero(np.diff(np.r_[False, excluded, False])).reshape(-1, 2)
        options["excluded"] = [*options.get("excluded", ()),
                               *((float(x[i]), float(x[j-1])) for i, j in edges)]


def phase_selection(scan, phases):
    """Leave other user-supplied phases available. Restrict same-file links."""
    data = scan.metadata.get("pdcif")
    if not data or not (data["phase_ids"] or data["missing"]):
        return phases
    return [p for p in phases if not getattr(p.payload, "powder_source", False)
            or (p.source == scan.source and p.payload.block_id in data["phase_ids"])]


def initialize_series(state, documents, new_documents):
    """Apply links just once, without resetting manual choices on a refresh."""
    if not state.patterns:
        return
    for row in state.patterns:
        # A newly assigned phase enters all rows in the generic series model.
        # Apply its provenance only to new inputs. Keep prior manual choices.
        phases = [documents[k] for k in row.phase_uids]
        keep = {p.uid for p in phase_selection(documents[row.scan_uid].payload, phases)}
        row.phase_uids = [p.uid for p in phases if p.uid in keep or
                          (row.scan_uid not in new_documents and p.uid not in new_documents)]


def select_radiation(scans, settings, *, empty):
    """Return whether the user needs to review a conflict in this shared tab."""
    info = [scan.metadata.get("pdcif", {}) for scan in scans]
    lines = {d["radiation"] for d in info if d.get("radiation")}
    if any(d.get("radiation_conflict") for d in info) or len(lines) > 1:
        return True
    if not lines:
        return False
    values = lines.pop()
    if tuple(settings.lines()) == values:
        return False
    if not empty or not all(d.get("radiation") for d in info):
        return True
    preset = next((p for p in PRESETS if p.lines == values), None)
    if preset:
        settings.select_preset(preset.key)
    else:
        settings.select_custom(values)
    return False
