"""Portable refinement records for the existing optional schema-8 results array."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from uuid import uuid4

import numpy as np

from ..version import APP_VERSION


KIND = "xrd.whole_pattern"


def fingerprint(x, y, docs, lines, *, legacy=False):
    """Match the actual scanned data and phase models, independently of paths/UIDs."""
    h = sha256()
    for a in (x, y):
        h.update(np.asarray(a, dtype="<f8").tobytes())
    for doc in docs:
        m = doc.diffraction
        if not legacy:
            stars = [(i, a.u_star) for i, a in enumerate(m.atoms) if getattr(a, "u_star", None)]
            if stars:
                h.update(repr(stars).encode())
        h.update(repr((tuple(m.cell), m.symmetry_operations, m.atoms,
                       [a.label for a in doc.crystal.atoms])).encode())
    h.update(repr([tuple(r) for r in lines]).encode())
    return h.hexdigest()


def profile_statistics(data, group=None):
    """Expose scan and joint quantities separately, including in a12 replays.

    Older joint members stored the rank and condition of the internal
    reconstruction at fixed parameters. Never infer a group value from it.
    """
    diag = data.get("diagnostics", {})
    joint = diag.get("joint")
    if not joint:
        return data
    info = dict(joint)
    if group:
        for key in ("condition", "rexp", "shared", "common_fractions"):
            if key in group:
                info[key] = group[key]
        if "strongest" not in info:
            info["strongest"] = sorted(group.get("correlated", []), key=lambda p: -abs(p[2]))[:10]
    out = dict(data, diagnostics={**diag, "joint": info})
    out["statistics_scope"] = {
        "scan": ["rp", "rwp", "names", "esd", "covariance", "correlation", "correlated"],
        "series": ["rank", "dof", "gof", "rexp", "condition", "at_bounds", "evaluations"]}
    for key in ("rank", "dof", "gof", "rexp", "condition", "at_bounds"):
        out[key] = info.get(key)
    flags = list(data["warnings"])
    if info.get("at_bounds"):
        flags.append("at_bound")
        out["esd"] = {}
        out["fraction_esd"] = None
        out.pop("covariance", None)
        out.pop("correlation", None)
        out["correlated"] = []
    if info.get("condition") is not None and info["condition"] > 1.e5:
        flags.append("ill_conditioned")
    if info.get("strongest"):
        flags.append("high_correlation")
    out["warnings"] = list(dict.fromkeys(flags))
    return out


def record(fit, x, y, *, measurement, phases, lines, config):
    """A historical result with a restart recipe, independent of future edits."""
    uid, title = measurement
    def curve(name, values):
        return dict(kind="scan", version=1, name=name, axis="2θ", x_unit="°", y_unit="a.u.",
                    x=np.asarray(x, dtype=float).tolist(), y=np.asarray(values, dtype=float).tolist())

    data = dict(application=APP_VERSION, mode=fit.mode,
                fingerprint=fingerprint(x, y, [p[2] for p in phases], lines), fingerprint_version=2,
                lines=lines, config=config, parameters=fit.parameters,
                rp=fit.rp, rwp=fit.rwp, rexp=fit.rexp, gof=fit.gof, dof=fit.dof, rank=fit.rank,
                converged=fit.converged, evaluations=fit.evaluations, message=fit.message,
                warnings=fit.warnings, at_bounds=fit.bound_names,
                names=fit.names, esd=fit.esd, cells=fit.cells, fractions=fit.fractions,
                raw_fractions=fit.raw_fractions, condition=fit.condition, correlated=fit.correlated,
                absorption=asdict(fit.absorption) if fit.absorption else None,
                fraction_esd=fit.fraction_esd, amplitudes=fit.amplitudes.tolist(),
                background_coefficients=fit.background_coefficients.tolist(),
                atoms=[[{**asdict(a), "fractional": a.fractional.tolist()} for a in atoms]
                       for atoms in fit.atoms],
                ticks=fit.ticks, history=fit.history)
    if fit.diagnostics:
        data["diagnostics"] = fit.diagnostics
    if fit.covariance is not None and len(fit.names) <= 256:
        data["covariance"] = fit.covariance.tolist()
        data["correlation"] = fit.correlation.tolist()
    data = profile_statistics(data)
    result = dict(kind=KIND, id=uuid4().hex, version=1,
                  name=f"{title} · {fit.mode} · Rwp {fit.rwp:.3%}", data=data,
                  references=[dict(role="measurement", uid=uid)] +
                             [dict(role=f"p{i}", uid=p[0]) for i, p in enumerate(phases)],
                  curves=[curve("Calculated", fit.calculated), curve("Background", fit.background),
                          curve("Observed − calculated", fit.residual)] +
                         [curve(p[1], a) for p, a in zip(phases, fit.phase_curves)])
    return json.loads(json.dumps(result, allow_nan=False))


def write_profile(path, x, y, fit):
    labels = ["two_theta_deg", "observed", "calculated", "difference", "background", "included"]
    labels.extend(f"phase_{j}" for j in range(len(fit.phase_curves)))
    columns = [x, y, fit.calculated, fit.residual, fit.background, fit.used, *fit.phase_curves]
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=",".join(labels),
               fmt="%.12g", comments="", encoding="utf-8")


def stored_profile(row, x, phases):
    """Read plotting and export fields after checking the source fingerprint."""
    from types import SimpleNamespace
    from .session_records import display_curves

    data = row["data"]
    curves = list(display_curves(row))
    if (len(curves) != 3+phases or len(data["cells"]) != phases or len(data["ticks"]) != phases
            or any(not np.array_equal(c["x"], x) for c in curves)):
        raise ValueError("Invalid saved profile grid")
    used = np.ones(len(x), bool)
    for low, high in data["config"]["excluded"]:
        used &= (x < low) | (x > high)
    calc, bg, residual, *parts = (np.array(c["y"], float) for c in curves)
    return SimpleNamespace(calculated=calc, background=bg, residual=residual, used=used,
                           phase_curves=parts, cells=data["cells"], ticks=data["ticks"],
                           converged=data["converged"])


def instrument_record(values, lines, mono):
    """Make a transferable profile. Specimen displacement stays with the scan."""
    from ..services.whole_pattern import PROFILE_KEYS
    row = dict(version=2, instrument={k: float(values[k]) for k in sorted(PROFILE_KEYS)},
               lines=[list(line) for line in lines], monochromator=str(mono))
    read_instrument(row, lines)
    return row


def read_instrument(row, lines):
    """Validate before changing any editor field. v1 had no axial terms."""
    from ..services.whole_pattern import PROFILE_KEYS, Instrument, instrument_parameters
    if not isinstance(row, dict) or type(row.get("version")) is not int or row["version"] not in (1, 2):
        raise ValueError("Invalid instrument file")
    if row.get("lines") != [list(line) for line in lines]:
        raise ValueError("Instrument radiation does not match the scan")
    raw = row.get("instrument")
    required = PROFILE_KEYS if row["version"] == 2 else PROFILE_KEYS - {"fcj_s", "fcj_h"}
    allowed = required | {"displacement"} if row["version"] == 1 else required
    if not isinstance(raw, dict) or not required <= raw.keys() <= allowed:
        raise ValueError("Incomplete instrument profile")
    specs = instrument_parameters(Instrument())
    values = {k: float(raw.get(k, 0.)) for k in PROFILE_KEYS}
    if not all(specs[k].low <= v <= specs[k].high for k, v in values.items()):
        raise ValueError("Invalid instrument parameter")
    if values["asymmetry"] != 1 and (values["fcj_s"] or values["fcj_h"]):
        raise ValueError("Choose FCJ or split asymmetry")
    mono = str(row.get("monochromator", "")).strip()
    if mono and not 0 <= float(mono.replace(",", ".")) < 180:
        raise ValueError("Invalid monochromator")
    return values, mono


def parameter_rows(data):
    """Report the recorded model independently of later edits to the next start."""
    config = data["config"]
    joint = data.get("diagnostics", {}).get("joint", {})
    initial = {**config.get("initial", {}), **joint.get("initial", {})}
    linked = {link["target"] for link in config.get("extra", {}).get("links", [])}
    if config.get("equal_fcj") and config.get("profile_mode") != "fixed":
        linked.add("fcj_h")
    varied = set(data["names"])
    limits = {**config.get("bounds", {}), **joint.get("bounds", {})}
    for key, value in data["parameters"].items():
        role = "linked" if key in linked else "refined" if key in varied else "fixed"
        start = initial.get(key) if key not in linked else None
        low, high = limits.get(key, (None, None))
        if joint and role == "refined":
            # A pre-a13 member only recorded the requested local start and
            # bounds. They could differ from the actual shared values.
            if key not in joint.get("initial", {}):
                start = None
            if key not in joint.get("bounds", {}):
                low, high = None, None
        yield key, role, start, value, data["esd"].get(key), low, high
    for key, value in zip(data["names"], [*data["amplitudes"], *data["background_coefficients"]]):
        role = "derived" if joint.get("common_fractions") and key.endswith(".scale") else "linear"
        yield key, role, None, value, data["esd"].get(key), None, None
    errors = data.get("fraction_esd")
    for i, value in enumerate(data.get("fractions") or []):
        yield f"p{i}.wt_percent", "derived", None, 100*value, 100*errors[i] if errors else None, None, None


def write_parameters(path, data):
    """Machine-readable parameter table. The profile CSV retains its original layout."""
    import csv
    joint = data.get("diagnostics", {}).get("joint", {})
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        out = csv.writer(file)
        out.writerow(("parameter", "role", "initial", "result", "standard_uncertainty",
                      "lower", "upper", "converged", "scan_Rwp", "series_Rwp", "statistics_scope",
                      "GoF", "rank", "variable_count", "dof", "at_bounds", "warnings"))
        for row in parameter_rows(data):
            out.writerow([*row, data["converged"], data["rwp"], joint.get("rwp"),
                          "series" if joint else "scan", data["gof"], data["rank"],
                          joint.get("variables", len(data["names"])), data["dof"],
                          " | ".join(data["at_bounds"]), " | ".join(data["warnings"])])
