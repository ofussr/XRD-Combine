"""Exploratory external checks on HKUST-A from opXRD v11 (see VALIDATION.md)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np

from xrd_workbench.cif_document import load_cif_document
from xrd_workbench.indexing.indexing_boultif_louer import BoultifLouerSettings
from xrd_workbench.indexing.models import Peak, IndexingRequest
from xrd_workbench.indexing.service import run_indexing
from xrd_workbench.models.radiation import RadiationSettings
from xrd_workbench.services.analysis import BackgroundSettings
from xrd_workbench.services.full_peak_search import search_full_scan
from xrd_workbench.services.whole_pattern import Phase, refine, attach_structure, indexed_phase
from xrd_workbench.space_groups import default_indexed_setting

LINES = RadiationSettings("cu_ka12").lines()


def lattice(phase):
    cell = tuple(float(v) for v in phase["lattice"].strip("()").split(","))
    if len(cell) != 6 or not np.isfinite(cell).all():
        raise ValueError("Invalid metric")
    return cell


def expanded_model(phase, file, group=None):
    # The label already contains expanded atoms, without a space group.
    # Convert validated numbers and element symbols in a temporary directory.
    fields = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    symbol = group.international_short if group else "P 1"
    rows = ["data_label", f"_space_group_name_H-M_alt '{symbol}'"]
    rows += [f"_cell_{key} {v}" for key, v in zip(fields, lattice(phase))]
    rows += ["loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
             "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    sites = {}
    for i, atom in enumerate(json.loads(phase["basis"])):
        site = json.loads(atom)
        match = re.fullmatch(r"([A-Z][a-z]?)[0-9.+-]*", site["symbol"])
        if not match:
            raise ValueError("Unknown species")
        element = match.group(1)
        coords = [float(site[k]) for k in ("x", "y", "z", "occupancy")]
        if not np.isfinite(coords).all():
            raise ValueError("Invalid atom")
        key = (element, coords[3], *np.round(coords[:3], 6)%1)
        if key in sites:
            raise ValueError("Duplicate label site")
        sites[key] = f"{element}{i} {element} " + " ".join(map(str, coords))
    if group:
        # Keep one site per orbit only if re-expansion exactly matches the label.
        from xrd_workbench.models.crystal import parse_symmetry_operation
        ops = [parse_symmetry_operation(op) for op in group.operations]
        while sites:
            first = next(iter(sites))
            rows.append(sites[first])
            images = {(*first[:2], *np.round(r @ first[2:] + t, 6)%1) for r, t in ops}
            if not images.issubset(sites):
                raise ValueError("Indexed setting incompatible with the external basis")
            for image in images:
                del sites[image]
    else:
        rows.extend(sites.values())
    file.write_text("\n".join(rows)+"\n", encoding="ascii")
    return Phase(load_cif_document(file))


def index(x, y, phase, work):
    reference = lattice(phase)[0]
    found = search_full_scan(x, y, settings=BackgroundSettings(.3), axis_name="2Theta")
    uncertainty = max(.03, float(np.median(np.diff(x)))/2)
    peaks = tuple(Peak(p.center, uncertainty=uncertainty, peak_id=i) for i, p in enumerate(found))
    settings = BoultifLouerSettings(systems=("cubic",))
    if len(peaks) < settings.min_required_peaks:
        return dict(peaks=len(peaks), status="too_few")
    result = run_indexing(IndexingRequest(peaks, "boultif_louer", "two_theta",
                                          LINES[0][1], settings))
    errors = [abs(c.cell.a/reference-1) for c in result.candidates]
    row = dict(peaks=len(peaks), status="searched", candidates=len(errors),
               first_error=errors[0] if errors else None, best_error=min(errors, default=None))
    if result.candidates:
        candidate = result.candidates[0]
        row.update(centring=candidate.centring, indexed_a=candidate.cell.a)
        try:
            empty = indexed_phase(candidate)
            vary = ("zero", "W", "X", "U", "p0.a")
            free = refine(x, y, [empty], LINES, mode="pawley", vary=vary)
            row.update(pawley=free.rwp, pawley_ok=free.converged, pawley_a=free.cells[0][0])
            if free.converged:
                group = default_indexed_setting(candidate.crystal_system, free.cells[0],
                                                centring=candidate.centring)
                model = expanded_model(phase, Path(work) / "model.cif", group)
                attached = attach_structure(replace(empty, cell=free.cells[0]), model.document)
                structural = refine(x, y, [attached], LINES, vary=vary, initial=free.parameters)
                row.update(rietveld=structural.rwp, rietveld_ok=structural.converged,
                           final_a=structural.cells[0][0], warnings=structural.warnings)
        except (ValueError, RuntimeError) as exc:
            row.update(model_error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("--structure", action="store_true")
    args = parser.parse_args()
    with ZipFile(args.external / "opxrd.zip") as archive, tempfile.TemporaryDirectory() as work:
        for name in sorted(archive.namelist()):
            if not name.startswith("HKUST/HKUST-A/") or not name.endswith(".json"):
                continue
            data = json.loads(archive.read(name))
            x, y = (np.asarray(data[k], float) for k in ("two_theta_values", "intensities"))
            phases = [json.loads(p) for p in json.loads(data["label"])["phases"]]
            cell = lattice(phases[0])
            try:
                if args.structure:
                    models = [expanded_model(p, Path(work) / f"p{i}.cif") for i, p in enumerate(phases)]
                    fit = refine(x, y, models, LINES, vary=("zero", "W", "X", "U"),
                                 background_degree=5, max_nfev=60)
                    row = dict(rwp=fit.rwp, converged=fit.converged, warnings=fit.warnings,
                               bounds=fit.bound_names)
                elif len(phases) == 1 and np.allclose(cell, (cell[0],)*3+(90.,)*3):
                    row = index(x, y, phases[0], work)
                else:
                    continue
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                row = dict(error=str(exc))
            print(json.dumps(dict(sample=name, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
