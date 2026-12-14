"""Write a new, checked structural CIF from an accepted powder result."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math

import numpy as np

from ..cif_document import load_cif_document
from ..models.crystal import direct_basis, cif_number
from ..models.displacement import factors, NAMES
from ..services.cell_refinement import setting_for_operations
from ..services.powder_model import _orbits
from ..version import APP_VERSION


def _text(value):
    if not value or any(c in value for c in "\n\r\x00"):
        raise ValueError("Invalid CIF text")
    for delimiter in ("'", '"'):
        if delimiter not in value:
            return delimiter+value+delimiter
    raise ValueError("Unsupported CIF label")


def _number(value):
    if not math.isfinite(value):
        raise ValueError("Non-finite CIF parameter")
    return f"{float(value):.15g}"


def _build(document, cell, atoms):
    direct = direct_basis(*cell)
    scales = factors(direct)
    if not atoms or len(atoms) != len(document.crystal.atoms):
        raise ValueError("Missing or incomplete structural model")
    lines = ["data_refined", "_audit_creation_method "+_text("XRD Combine "+APP_VERSION)]
    for key, value in zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta",
                           "angle_gamma"), cell):
        lines.append("_cell_"+key+" "+_number(value))
    setting = setting_for_operations(document.crystal.symmetry)
    if setting:
        lines.append("_space_group_name_Hall "+_text(setting.hall_symbol))
        lines.append("_space_group_IT_number "+str(setting.number))
    z = document.data.get("_cell_formula_units_z")
    z = cif_number(z) if z not in (None, "?", ".") else 1.
    if z <= 0:
        raise ValueError("Invalid Z")
    counts = {}
    for atom in atoms:
        element = atom["element"]
        counts[element] = counts.get(element, 0.)+atom["occupancy"]/z
    formula = " ".join(f"{e}{v:.10g}" for e, v in counts.items() if v > 0)
    lines += ["_cell_formula_units_Z "+_number(z), "_chemical_formula_sum "+_text(formula),
              "", "loop_", "_space_group_symop_operation_xyz"]
    lines += [_text(op) for op in document.crystal.symmetry_expressions]
    lines += ["", "loop_"]+["_atom_site_"+tag for tag in
              ("label", "type_symbol", "fract_x", "fract_y", "fract_z",
               "occupancy", "adp_type", "B_iso_or_equiv")]
    adps = []
    for site, _, _, _, _, origin in _orbits(document):
        atom = atoms[origin]
        if atom["label"] != site.label or atom["element"] != site.element:
            raise ValueError("Structural model has changed")
        star = atom.get("u_star")
        label = _text(site.label)
        lines.append(" ".join([label, site.element, *map(_number, atom["fractional"]),
                               _number(atom["occupancy"]), "Uani" if star else "Biso",
                               _number(atom["b_iso"])]))
        if star:
            adps.append(" ".join([label, *map(_number, np.asarray(star)/scales)]))
    if adps:
        lines += ["", "loop_", "_atom_site_aniso_label"]
        lines += ["_atom_site_aniso_U_"+name[1:] for name in NAMES]
        lines += adps
    return "\n".join(lines)+"\n"


def write_refined_cif(path, document, data, index):
    """Use the stored fit, never pending edits. Do not overwrite any file."""
    path = Path(path)
    if path.suffix.lower() != ".cif":
        raise ValueError("Choose a new .cif file")
    if (data["mode"] != "rietveld" or not data["converged"] or
            "rank_deficient" in data["warnings"] or not 0 <= index < len(data["cells"])):
        raise ValueError("An accepted full-rank structural result is required")
    cell, atoms = data["cells"][index], data["atoms"][index]
    content = _build(document, cell, atoms)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)/"check.cif"
        tmp.write_text(content, encoding="utf-8")
        check = load_cif_document(tmp)
        if not np.allclose(check.diffraction.cell, cell, atol=1e-10, rtol=1e-12):
            raise ValueError("CIF cell verification failed")
        if len(check.crystal.atoms) != len(atoms) or check.crystal.issues:
            raise ValueError("CIF multiplicity or composition mismatch")
        for a, b in zip(check.crystal.atoms, atoms):
            dx = a.fractional-np.asarray(b["fractional"])
            if (a.label != b["label"] or a.element != b["element"]
                    or not np.allclose(dx, np.rint(dx), atol=1e-8, rtol=0.)
                    or abs(a.occupancy-b["occupancy"]) > 1e-9
                    or abs(a.b_iso-b["b_iso"]) > 1e-8
                    or bool(a.u_star) != bool(b.get("u_star"))
                    or (a.u_star and not np.allclose(a.u_star, b["u_star"], atol=1e-10, rtol=1e-8))):
                raise ValueError("CIF site verification failed for "+a.label)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    return path
