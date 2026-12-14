"""One-dimensional powder data on their original grids. No resampling."""
from __future__ import annotations

import math

import numpy as np

from ..models.crystal import cif_number
from ..models.data_errors import XRDDataError

MISSING = {"?", ".", "", None}
AXES = {
    "_pd_meas_2theta_scan": "2Theta", "_pd_meas_angle_2theta": "2Theta",
    "_pd_proc_2theta_corrected": "2Theta", "_pd_proc_d_spacing": "d",
    "_pd_proc_recip_len_q": "Q", "_pd_meas_time_of_flight": "TOF",
    "_pd_meas_energy_incident": "Energy", "_pd_meas_detector_position": "Position",
    "_pd_meas_position": "Position", "_pd_meas_channel": "Channel",
    "_pd_proc_energy_incident": "Energy", "_pd_proc_energy_detection": "Energy",
    "_pd_proc_wavelength": "Wavelength",
}
MEASURED = ("_pd_meas_counts_total", "_pd_meas_intensity_total")
PROCESSED = ("_pd_proc_intensity_total", "_pd_proc_intensity_net")
CALC = ("_pd_calc_intensity_total", "_pd_calc_intensity_net")
BACKGROUND = ("_pd_calc_intensity_bkg", "_pd_proc_intensity_bkg_calc",
              "_pd_proc_intensity_bkg_fix", "_pd_meas_counts_background",
              "_pd_meas_intensity_background")
WEIGHT = "_pd_proc_ls_weight"
TIME = "_pd_meas_step_count_time"
POINT = "_pd_data_point_id"
SIGNAL = MEASURED + PROCESSED + CALC


def number(token):
    if token in MISSING:
        return math.nan
    return cif_number(token)


def uncertainty(token):
    """Standard uncertainty in the last quoted digits, including exponents."""
    if token in MISSING or "(" not in token:
        return math.nan
    value, digits = token[:-1].split("(")
    mantissa, _, exponent = value.lower().partition("e")
    places = len(mantissa.partition(".")[2])
    return float(f"{digits}e{int(exponent or 0)-places}")


def _tables(block):
    """Split multiplexed loops, then join only on an explicit point key."""
    tables = []
    default = block.get("_pd_diffractogram_id", "_pd_data_diffractogram_id", default="")
    for loop in block.loops:
        names = [name.lower() for name in loop.tags]
        for suffix in ("point_id", "diffractogram_id"):
            for prefix in ("meas", "proc", "calc"):
                key = f"_pd_{prefix}_{suffix}"
                if key in names and "_pd_data_"+suffix not in names:
                    names[names.index(key)] = "_pd_data_"+suffix
        if not (set(names) & (set(SIGNAL + BACKGROUND + (WEIGHT, POINT, TIME)) | AXES.keys())):
            continue
        if len(set(names)) != len(names):
            raise XRDDataError("pdcif_grid", block=block.block_name)
        key = next((names.index(k) for k in ("_pd_data_diffractogram_id", "_pd_diffractogram_id")
                    if k in names), None)
        groups = {}
        for row in loop.rows:
            groups.setdefault(row[key] if key is not None else default, []).append(row)
        for group, rows in groups.items():
            cols = {k: list(v) for k, v in zip(names, zip(*rows))}
            if POINT in cols:
                ids = cols[POINT]
                order = {v: i for i, v in enumerate(ids)}
                if len(order) != len(ids) or set(order) & MISSING:
                    raise XRDDataError("pdcif_grid", block=block.block_name)
                target = next((t for g, t in tables if g == group and POINT in t), None)
                if target is not None:
                    if not set(order) == set(target[POINT]):
                        raise XRDDataError("pdcif_grid", block=block.block_name)
                    for tag, values in cols.items():
                        ordered = [values[order[i]] for i in target[POINT]]
                        if tag in target and target[tag] != ordered:
                            raise XRDDataError("pdcif_grid", block=block.block_name)
                        target[tag] = ordered
                    continue
            tables.append((group, cols))
    return tables


def _axis(block, cols, signal, n):
    raw = signal in MEASURED
    preferred = "_pd_meas_2theta_scan" if raw else "_pd_proc_2theta_corrected"
    axis = next((k for k in (preferred, *AXES) if k in cols), None)
    group = "meas" if raw else "proc"
    count = block.get(f"_pd_{group}_number_of_points", f"_pd_{group}_overall_number_of_points")
    if count not in MISSING and number(count) != n:
        raise XRDDataError("pdcif_grid", block=block.block_name)
    if axis:
        return AXES[axis], axis, np.array([number(v) for v in cols[axis]])
    for prefix in (("meas", "proc") if raw else ("proc", "meas")):
        stem = f"_pd_{prefix}_2theta_range_"
        values = [block.get(stem+suffix, f"_pd_{prefix}_overall_2theta_range_"+suffix)
                  for suffix in ("min", "inc", "max")]
        if all(v in MISSING for v in values):
            continue
        start, step, stop = map(number, values)
        if not np.isfinite([start, step, stop]).all() or step == 0 or not math.isclose(
                start + (n-1)*step, stop, rel_tol=1e-10, abs_tol=abs(step)*1e-4):
            raise XRDDataError("pdcif_grid", block=block.block_name)
        return "2Theta", stem+"min", start + np.arange(n)*step
    raise XRDDataError("pdcif_axis", block=block.block_name)


def _errors(cols, signal, take, use_weight):
    """Zero weights and missing/invalid individual error bars exclude a point."""
    source = next((k for k in (signal+"_su", signal+"_esd") if k in cols), None)
    if use_weight and WEIGHT in cols:
        source = WEIGHT
    if source:
        values = np.array([number(cols[source][i]) for i in take])
        if np.any(values < 0):
            raise XRDDataError("pdcif_weight", field=source)
        if source == WEIGHT:
            values = np.divide(1., np.sqrt(values), out=np.zeros_like(values), where=values > 0)
    elif any("(" in v for v in cols[signal]):
        source = signal+"(su)"
        values = np.array([uncertainty(cols[signal][i]) for i in take])
    elif signal == MEASURED[0]:
        return "counts", None
    else:
        return "unit", np.ones(len(take))
    return source, np.where(np.isfinite(values) & (values > 0), values, 0.)


def profiles(block):
    """Return one observed series per signal. Keep fit columns on their own grid."""
    tables = _tables(block)
    for group, cols in tables:
        observed = [k for k in MEASURED + PROCESSED if k in cols and any(
            v not in MISSING for v in cols[k])]
        signals = observed or [k for k in CALC if k in cols]
        if not signals and any(k in cols for k in SIGNAL):
            raise XRDDataError("scan_too_short")
        for signal in signals:
            y = np.array([number(v) for v in cols[signal]])
            axis, x_tag, x = _axis(block, cols, signal, len(y))
            valid = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
            if len(valid) < 2:
                raise XRDDataError("scan_too_short")
            take = valid[np.argsort(x[valid], kind="stable")]
            is_calc = signal in CALC
            fit_grid = signal not in MEASURED or not any(k in observed for k in PROCESSED)
            weight, sigma = _errors(cols, signal, take, fit_grid)
            net = signal.endswith("_net")
            info = dict(group=group, x_tag=x_tag, y_tag=signal, calculated_only=is_calc,
                        omitted=len(y)-len(take), weight_source=weight, sigma=sigma)

            def column(key):
                return np.array([number(cols[key][i]) for i in take])

            info["columns"] = {key: column(key) for key in cols
                               if key in {*AXES, *BACKGROUND, *CALC, WEIGHT, signal+"_su",
                                          "_pd_meas_counts_monitor", "_pd_meas_intensity_monitor",
                                          "_pd_meas_counts_container", "_pd_meas_intensity_container",
                                          "_pd_proc_intensity_norm", "_pd_proc_intensity_incident"}
                               and key not in (signal, x_tag)}
            if TIME in cols:
                info["count_time"] = column(TIME)
            else:
                time = block.get(TIME, "_pd_meas_overall_step_count_time")
                if time not in MISSING:
                    info["count_time"] = number(time)
            if POINT in cols:
                info["point_id"] = [cols[POINT][i] for i in take]
            if fit_grid and not is_calc:
                calc = CALC[int(net)]
                if calc in cols:
                    info["calculated"] = info["columns"][calc]
                    info["difference"] = y[take] - info["calculated"]
            bkg = next((k for k in BACKGROUND if k in cols), None)
            if bkg and (fit_grid or bkg.startswith("_pd_meas")):
                info["background"] = info["columns"][bkg]
                info["background_tag"] = bkg
            yield axis, x[take], y[take], info
