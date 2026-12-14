"""Resolve a powder CIF into independent project inputs, retaining source results."""
from __future__ import annotations

from collections import Counter
import json
import math

import numpy as np

from .cif import read_cif_blocks
from .pdcif_profile import SIGNAL, MISSING, number, profiles
from ..models.data_errors import XRDDataError
from ..models.radiation import PRESETS, validate_radiation_lines
from ..models.scan import Scan1D
from ..models.viewer import d_to_two_theta


def _identity(block):
    return next((v for v in (block.get("_pd_block_id"), block.get("_audit_block_code"),
                             block.block_name) if v not in MISSING), "1")


def _records(block, *keys):
    if any(k in block.values for k in keys):
        yield block.values
    for loop in block.loops:
        names = [tag.lower() for tag in loop.tags]
        if set(names).intersection(keys):
            for row in loop.rows:
                yield dict(zip(names, row))


def _ids(block, key):
    return {row[key] for row in _records(block, key) if row[key] not in MISSING}


def _has_profile(block):
    return any(tag.lower() in SIGNAL for loop in block.loops for tag in loop.tags)


def _has_cell(block):
    return all(block.get("_cell_length_"+k) not in MISSING for k in "abc")


def _links(block, group, structures):
    """Phase numbers are local to a pattern. Never infer them from file order."""
    keys = {_identity(block), block.block_name, group} - MISSING
    phases, linked, missing = [], [], []
    for row in _records(block, "_pd_phase_block_id", "_pd_phase_id", "_pd_phase_mass_%"):
        if row.get("_pd_phase_diffractogram_id") not in (*MISSING, group):
            continue
        ref = row.get("_pd_phase_block_id")
        code = row.get("_pd_phase_id", "")
        if ref not in MISSING:
            matches = [b for b in structures if ref == _identity(b)]
            if not matches:
                matches = [b for b in structures if ref == b.block_name]
        else:
            matches = [b for b in structures if b is block or
                       (code not in MISSING and b.get("_pd_phase_id") == code)]
        phase = matches[0] if len(matches) == 1 else None
        if phase is None and ref not in MISSING:
            missing.append(ref)
        if phase is not None:
            linked.append(phase)
        phases.append(dict(id=code, block=_identity(phase) if phase else ref,
                           name=row.get("_pd_phase_name") or (phase.get("_pd_phase_name")
                                if phase else None) or ref or code,
                           mass=row.get("_pd_phase_mass_%", row.get("_pd_phase_mass_percent"))))
    for phase in structures:
        if phase is block or keys.intersection(_ids(phase, "_pd_block_diffractogram_id")):
            if all(p is not phase for p in linked):
                linked.append(phase)
                phases.append(dict(id=phase.get("_pd_phase_id", default=""),
                                   block=_identity(phase), name=phase.get("_pd_phase_name")
                                   or _identity(phase), mass=phase.get("_pd_phase_mass_%")))
    return phases, linked, missing


def _lines(block):
    wave = "_diffrn_radiation_wavelength"
    rows = [r for r in _records(block, wave) if r[wave] not in MISSING]
    if not rows:
        return ()
    lines = []
    for i, row in enumerate(rows, 1):
        wt = row.get(wave+"_wt", row.get(wave+"_weight"))
        if wt in MISSING and len(rows) > 1:
            raise ValueError("weights")
        name = row.get(wave+"_id") or f"λ{i}"
        lines.append((name, number(row[wave]), 1. if wt in MISSING else number(wt)))
    valid = validate_radiation_lines(lines)
    for preset in PRESETS:
        if len(preset.lines) == len(valid) and all(
                w == pw and math.isclose(f/valid[0][2], pf)
                for (_, w, f), (_, pw, pf) in zip(valid, preset.lines)):
            return preset.lines
    return tuple(valid)


def _radiation(block, group, linked, blocks):
    """Explicit local values, linked experiment, phases, then global metadata."""
    keys = {_identity(block), group} - MISSING
    exp = block.get("_pd_diffractogram_diffrn_id")
    conditions = [b for b in blocks if exp not in MISSING and b.get("_diffrn_id") == exp
                  and b.get("_audit_dataset_id") == block.get("_audit_dataset_id")]
    overall = [b for b in blocks if not _has_profile(b) and not _has_cell(b) and
               (keys.intersection(_ids(b, "_pd_block_diffractogram_id")) or
                (b.block_name.lower() == "overall" and not _ids(b, "_pd_block_diffractogram_id")))]
    for candidates in ([block], conditions, linked, overall):
        try:
            values = {lines for b in candidates if (lines := _lines(b))}
        except ValueError:
            return (), True
        if values:
            return (values.pop(), False) if len(values) == 1 else ((), True)
    return (), False


def _reflections(block, group, phase_id=""):
    for row in _records(block, "_refln_index_h", "_pd_refln_index_h"):
        if row.get("_pd_refln_diffractogram_id") not in (*MISSING, group):
            continue
        indices = tuple(row.get("_refln_index_"+k, row.get("_pd_refln_index_"+k)) for k in "hkl")
        if any(v in MISSING for v in indices):
            continue
        yield dict(phase=row.get("_pd_refln_phase_id", phase_id), hkl=indices,
                   d=number(row.get("_refln_d_spacing", row.get("_pd_refln_d_spacing"))),
                   angle=number(row.get("_pd_refln_2theta", row.get("_refln_2theta"))))


def _angular_grid(axis, x, y, info):
    """Offer the original coordinates in the table when using a derived 2θ."""
    lines = info["radiation"]
    if (axis not in ("d", "Q") or len(lines) != 1
            or info["probe"] not in (None, "x-ray", "X-ray", "xray", "Xray")
            or np.any(x <= 0) or info["variable_wavelength"]):
        return axis, x, y
    spacing = x if axis == "d" else 2*np.pi/x
    angles = d_to_two_theta(spacing, lines[0][1])
    if not np.isfinite(angles).all():
        return axis, x, y
    order = np.argsort(angles, kind="stable")
    info["columns"][info["x_tag"]] = x
    # Keep every column aligned even for decreasing or permuted d-spacing.
    for table in (info, info["columns"]):
        for key, values in table.items():
            if isinstance(values, np.ndarray):
                table[key] = values[order]
    if "point_id" in info:
        info["point_id"] = [info["point_id"][i] for i in order]
    info["derived_angle"] = True
    return "2Theta", angles[order], y[order]


def _sections(blocks):
    """Some producers concatenate whole CIFs and restart every ID.

    Accept only repeated, complete sequences with the same block roles.
    A single duplicated phase in an otherwise unique file is ambiguous.
    """
    keys = [(_identity(b), _has_cell(b), _has_profile(b)) for b in blocks]
    if len(set(k[0] for k in keys)) == len(keys):
        return [blocks]
    period = next((i for i in range(1, len(keys)) if keys[i] == keys[0]), len(keys))
    names = [k[0] for k in keys[:period]]
    if (period == len(keys) or keys != keys[:period]*(len(keys)//period)
            or len(set(names)) != period or not any(k[2] for k in keys)):
        repeated = next(k for k, n in Counter(x[0] for x in keys).items() if n > 1)
        raise XRDDataError("pdcif_duplicate", block=repeated)
    return [blocks[i:i+period] for i in range(0, len(keys), period)]


def read_powder_blocks(blocks, *, scan_factory=Scan1D):
    """Collect profiles, separating explicitly repeated concatenated series."""
    structures, scans = [], []
    sections = _sections(blocks)
    for i, section in enumerate(sections, 1):
        prefix = f"[{i}] " if len(sections) > 1 else ""
        cells, patterns = _section(section, scan_factory, prefix)
        structures.extend((prefix+_identity(b), b) for b in cells)
        for scan in patterns:
            scan.metadata["scan_index"] = len(scans)
            scan.metadata["pdcif"]["repeated_ids"] = bool(prefix)
            scans.append(scan)
    return structures, scans


def _section(blocks, scan_factory, prefix):
    structures = [b for b in blocks if _has_cell(b)]
    scans, repeats = [], Counter()
    for block in blocks:
        if not (_has_profile(block) or _has_cell(block)):
            continue
        key = prefix + _identity(block)
        for axis, x, y, info in profiles(block):
            group = info["group"]
            phases, linked, missing = _links(block, group, structures)
            lines, conflict = _radiation(block, group, linked, blocks)
            reflections = list(_reflections(block, group))
            if not reflections:
                for phase in linked:
                    code = next((p["id"] for p in phases if p["block"] == _identity(phase)), "")
                    reflections.extend(_reflections(phase, group, code))
            for phase in phases:
                if phase["block"]:
                    phase["block"] = prefix + phase["block"]
            identity = (key, group, info["x_tag"], info["y_tag"])
            repeats[identity] += 1
            info.update(block_id=key, profile_id=json.dumps([*identity, repeats[identity]]),
                        phase_ids=[prefix+_identity(b) for b in linked], phases=phases,
                        missing=missing, reflections=reflections, radiation=lines,
                        radiation_conflict=conflict, probe=block.get("_diffrn_radiation_probe"),
                        statistics={k: v for k, v in block.values.items() if
                                    k.startswith(("_pd_proc_ls_", "_refine_ls_"))},
                        method=block.get("_pd_calc_method"))
            info["source_fields"] = {k: v for k, v in block.values.items() if k.startswith(
                ("_pd_meas_", "_pd_spec_", "_pd_instr_", "_diffrn_", "_pd_proc_info_"))}
            waves = info["columns"].get("_pd_proc_wavelength")
            info["variable_wavelength"] = waves is not None and len(np.unique(waves)) > 1
            axis, x, y = _angular_grid(axis, x, y, info)
            metadata = dict(format="pdCIF", scan_index=len(scans), pdcif=info)
            if len(lines) > 1 and any(p.lines == lines for p in PRESETS):
                metadata["powder_optics"] = dict(kAlpha1=lines[0][1], kAlpha2=lines[1][1],
                                                  ratioKAlpha2KAlpha1=lines[1][2])
            name = prefix+group if group else key
            if len(blocks) == 1 and not group:
                name = block.source.stem
            scans.append(scan_factory(name=name, x=x, y=y, source=block.source, axis_name=axis,
                                      metadata=metadata))
    names = Counter(scan.name for scan in scans)
    for scan in scans:
        if names[scan.name] > 1:
            scan.name += f" · {scan.metadata['pdcif']['y_tag'][4:]} #{scan.metadata['scan_index']+1}"
    return structures, scans


def read_pdcif(path, *, scan_factory=Scan1D):
    _, scans = read_powder_blocks(read_cif_blocks(path), scan_factory=scan_factory)
    if not scans:
        raise XRDDataError("pdcif_no_data")
    return scans
