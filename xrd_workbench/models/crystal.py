"""GUI-independent crystallographic structure and unit-cell geometry."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

from .cif_symmetry import HM_TAGS, HALL_TAGS, cif_symmetry
from .structure_factors import is_absent
from .data_errors import XRDDataError
from .elements import ELEMENTS
from .displacement import EIGHT_PI2, components, matrix, factors, stabilize


FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?(?:\(\d+\))?$"
)


@dataclass
class CifLoop:
    tags: list[str]
    rows: list[list[str]]


@dataclass
class CifData:
    source: Path
    values: dict[str, str]
    loops: list[CifLoop]
    block_name: str = ""

    def get(self, *names: str, default: str | None = None) -> str | None:
        for name in names:
            value = self.values.get(name.lower())
            if value is not None:
                return value
        return default

    def loop_column(self, *names: str) -> list[str]:
        wanted = {name.lower() for name in names}
        for loop in self.loops:
            lower = [tag.lower() for tag in loop.tags]
            for column, tag in enumerate(lower):
                if tag in wanted:
                    return [row[column] for row in loop.rows]
        return []


def cif_number(value: str) -> float:
    """Parse a CIF number while discarding its parenthesized uncertainty."""

    value = value.strip()
    if value in {".", "?"}:
        raise XRDDataError("crystal_cif_number_undefined")
    value = re.sub(r"\(\d+\)$", "", value)
    if not FLOAT_RE.match(value):
        raise XRDDataError("crystal_cif_number_invalid", value=value)
    number = float(value)
    if not math.isfinite(number):
        raise XRDDataError("crystal_cif_number_invalid", value=value)
    return number


Affine = tuple[np.ndarray, Fraction]


def _affine_from_ast(node: ast.AST) -> Affine:
    if isinstance(node, ast.Expression):
        return _affine_from_ast(node.body)
    if isinstance(node, ast.Name) and node.id in {"x", "y", "z"}:
        coeff = np.array([Fraction(0), Fraction(0), Fraction(0)], dtype=object)
        coeff[{"x": 0, "y": 1, "z": 2}[node.id]] = Fraction(1)
        return coeff, Fraction(0)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return (
            np.array([Fraction(0), Fraction(0), Fraction(0)], dtype=object),
            Fraction(str(node.value)),
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        coeff, const = _affine_from_ast(node.operand)
        return (-coeff, -const) if isinstance(node.op, ast.USub) else (coeff, const)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left_coeff, left_const = _affine_from_ast(node.left)
        right_coeff, right_const = _affine_from_ast(node.right)
        sign = -1 if isinstance(node.op, ast.Sub) else 1
        return (
            left_coeff + sign * right_coeff,
            left_const + sign * right_const,
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_coeff, left_const = _affine_from_ast(node.left)
        right_coeff, right_const = _affine_from_ast(node.right)
        left_scalar = all(value == 0 for value in left_coeff)
        right_scalar = all(value == 0 for value in right_coeff)
        if left_scalar:
            return right_coeff * left_const, right_const * left_const
        if right_scalar:
            return left_coeff * right_const, left_const * right_const
        raise ValueError("Variables cannot be multiplied")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left_coeff, left_const = _affine_from_ast(node.left)
        right_coeff, right_const = _affine_from_ast(node.right)
        if any(value != 0 for value in right_coeff) or right_const == 0:
            raise ValueError("Invalid divisor")
        return left_coeff / right_const, left_const / right_const
    raise ValueError("Unsupported symmetry expression")


def parse_symmetry_operation(expression: str, *, metric: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parse a finite-order unimodular lattice operation, optionally checking its cell."""

    try:
        components = [item.strip().lower() for item in expression.strip("'\"").split(",")]
        if len(components) != 3:
            raise ValueError("Three coordinates are required")
        matrix = np.zeros((3, 3), dtype=float)
        translation = np.zeros(3, dtype=float)
        for row, component in enumerate(components):
            tree = ast.parse(component.replace("^", "**"), mode="eval")
            coeff, const = _affine_from_ast(tree)
            if any(value.denominator != 1 for value in coeff):
                raise ValueError("Rotation coefficients must preserve the lattice")
            matrix[row] = [float(value) for value in coeff]
            translation[row] = float(const % 1)
        if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(translation)):
            raise ValueError("Symmetry parameters must be finite")
        with np.errstate(over="raise", invalid="raise"):
            if not np.isclose(abs(np.linalg.det(matrix)), 1., rtol=0., atol=1e-8):
                raise ValueError("Rotation must be unimodular")
            if not any(np.allclose(np.linalg.matrix_power(matrix, order), np.eye(3), rtol=0., atol=1e-8)
                       for order in (1, 2, 3, 4, 6)):
                raise ValueError("Rotation must have crystallographic finite order")
            if metric is not None:
                scale = np.sqrt(np.outer(np.diag(metric), np.diag(metric)))
                if not np.all(np.abs((matrix.T @ metric @ matrix - metric) / scale) <= 1e-4):
                    raise ValueError("Rotation is incompatible with the cell metric")
    except (SyntaxError, ValueError, ArithmeticError, RecursionError, np.linalg.LinAlgError) as exc:
        raise XRDDataError("crystal_symmetry", expression=expression) from exc
    return matrix, translation


def validate_cell_parameters(cell: Sequence[float]) -> None:
    """Apply the same physical cell checks to CIFs and manually entered cells."""
    if len(cell) != 6 or not all(math.isfinite(value) for value in cell):
        raise XRDDataError("crystal_cell_finite")
    if any(value <= 0 for value in cell[:3]):
        raise XRDDataError("crystal_cell_lengths")
    if any(not 0 < value < 180 for value in cell[3:]):
        raise XRDDataError("crystal_cell_angles")
    alpha, beta, gamma = np.radians(cell[3:])
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    gram = np.array([[1., cg, cb], [cg, 1., ca], [cb, ca, 1.]])
    if np.min(np.linalg.eigvalsh(gram)) <= 1e-12:
        raise XRDDataError("crystal_cell_degenerate")


def direct_basis(
    a: float,
    b: float,
    c: float,
    alpha_deg: float,
    beta_deg: float,
    gamma_deg: float,
) -> np.ndarray:
    """Return direct-basis vectors as columns in a Cartesian frame."""

    validate_cell_parameters((a, b, c, alpha_deg, beta_deg, gamma_deg))
    alpha, beta, gamma = np.radians([alpha_deg, beta_deg, gamma_deg])
    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-12:
        raise XRDDataError("crystal_cell_degenerate_gamma")
    vector_a = np.array([a, 0.0, 0.0])
    vector_b = np.array([b * math.cos(gamma), b * sin_gamma, 0.0])
    cx_fraction = math.cos(beta)
    cy_fraction = (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sin_gamma
    cz_squared = 1.0 - cx_fraction * cx_fraction - cy_fraction * cy_fraction
    if cz_squared <= 0:
        raise XRDDataError("crystal_cell_degenerate")
    vector_c = c * np.array([cx_fraction, cy_fraction, math.sqrt(cz_squared)])
    return np.column_stack([vector_a, vector_b, vector_c])


@dataclass
class CrystalAtom:
    label: str
    element: str
    fractional: np.ndarray
    occupancy: float
    b_iso: float = 0.0
    u_star: tuple[float, ...] | None = None


# Images of one site closer than this are the same atom (Å). CIF coordinates
# are rounded (0.3333 for 1/3), so exact comparison would multiply atoms on
# special positions; real split sites are much further apart.
SITE_TOLERANCE = 0.02
# Without a cell, the same test in fractional units.
FRACTIONAL_TOLERANCE = 2e-3
_FRACTION_RE = re.compile(r"^([+-]?\d+)/(\d+)$")
_DUMMY_FLAGS = {"dum", "dummy"}


def _element_symbol(value: str, preferred: frozenset[str] | set[str] = frozenset()) -> str:
    """Element of a CIF type symbol or atom label.

    'Fe3+', 'O2-' and 'Ca1' read naturally. An upper-case label such as
    'CA1' is ambiguous: an element of the declared formula is preferred, then
    a valid two-letter symbol.
    """
    letters = re.match(r"\s*([A-Za-z]{1,2})", value)
    if not letters:
        return "X"
    text = letters.group(1)
    one = text[0].upper()
    two = one + text[1:].lower() if len(text) == 2 else None
    if two is not None and text[1].islower() and two in ELEMENTS:
        return two
    if two is not None and text[1].isupper():
        if two in preferred and one not in preferred:
            return two
        if one in preferred and two not in preferred:
            return one
        if two in ELEMENTS:
            return two
    return one


def formula_elements(cif: CifData) -> dict[str, float]:
    """Element counts of _chemical_formula_sum (empty when absent or unreadable)."""
    text = cif.get("_chemical_formula_sum") or ""
    if text.strip() in {"", "?", "."}:
        return {}
    counts: dict[str, float] = {}
    for token in text.replace("'", " ").replace('"', " ").split():
        match = re.fullmatch(r"([A-Z][a-z]?)(\d*\.?\d*)", token)
        if not match or match.group(1) not in ELEMENTS:
            return {}
        number = match.group(2)
        counts[match.group(1)] = counts.get(match.group(1), 0.0) + (float(number) if number else 1.0)
    return counts


def _coordinate(value: str) -> float:
    """Fractional coordinate; a plain fraction such as 1/3 is accepted."""
    match = _FRACTION_RE.match(value.strip())
    if match and int(match.group(2)) != 0:
        return int(match.group(1)) / int(match.group(2))
    return cif_number(value)


def _defined(row: list[str], column: int | None) -> bool:
    return column is not None and row[column] not in {".", "?"}


def _anisotropic(cif: CifData, direct: np.ndarray | None):
    """B equivalent to the anisotropic U_ij or B_ij of each labelled site.

    Ueq = 1/3 Σ U_ij a*_i a*_j (a_i·a_j) (Fischer & Tillmanns, 1988);
    B = 8π² Ueq. Without a cell, the mean of the diagonal is used.
    """
    result, tensors = {}, {}
    metric = reciprocal_lengths = None
    if direct is not None:
        metric = direct.T @ direct
        reciprocal_lengths = np.linalg.norm(np.linalg.inv(direct), axis=1)
    for loop in cif.loops:
        tags = [tag.lower() for tag in loop.tags]
        if "_atom_site_aniso_label" not in tags:
            continue
        for kind, scale in (("u", 8.0 * math.pi * math.pi), ("b", 1.0)):
            names = [f"_atom_site_aniso_{kind}_{i}{j}" for i, j in
                     ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))]
            if not all(name in tags for name in names[:3]):
                continue
            columns = [tags.index(name) if name in tags else None for name in names]
            label_column = tags.index("_atom_site_aniso_label")
            for row in loop.rows:
                try:
                    values = [cif_number(row[c]) if _defined(row, c) else 0.0 for c in columns]
                except XRDDataError:
                    continue
                tensor = np.array([[values[0], values[3], values[4]],
                                   [values[3], values[1], values[5]],
                                   [values[4], values[5], values[2]]])
                if metric is None:
                    equivalent = float(np.trace(tensor)) / 3.0
                else:
                    scaled = tensor * np.outer(reciprocal_lengths, reciprocal_lengths)
                    equivalent = float(np.sum(scaled * metric)) / 3.0
                label = row[label_column]
                result[label] = scale * equivalent
                # A partial loop supplies an equivalent B only. Never infer
                # zero covariances from absent or unknown CIF fields.
                if direct is not None and all(_defined(row, c) for c in columns):
                    tensors[label] = matrix(np.asarray(values)*factors(direct)*(scale/EIGHT_PI2))
            break
    return result, tensors


def expanded_atoms(
    cif: CifData,
    symmetry: Sequence[tuple[np.ndarray, np.ndarray]],
    direct: np.ndarray | None = None,
) -> list[CrystalAtom]:
    """Expand the asymmetric unit with explicit CIF symmetry operations.

    ``direct`` (basis vectors as columns) lets coincident images be detected
    in Å; without it a fractional tolerance is used.
    """

    asymmetric: list[CrystalAtom] = []
    preferred = set(formula_elements(cif))
    anisotropic, tensors = _anisotropic(cif, direct)
    for loop in cif.loops:
        tags = [tag.lower() for tag in loop.tags]
        required = (
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        )
        if not all(name in tags for name in required):
            continue
        x_column, y_column, z_column = (tags.index(name) for name in required)

        def column(name: str) -> int | None:
            return tags.index(name) if name in tags else None

        label_column = column("_atom_site_label")
        element_column = column("_atom_site_type_symbol")
        if element_column is None:
            element_column = label_column
        occupancy_column = column("_atom_site_occupancy")
        b_iso_column = column("_atom_site_b_iso_or_equiv")
        u_iso_column = column("_atom_site_u_iso_or_equiv")
        flag_column = column("_atom_site_calc_flag")
        for number, row in enumerate(loop.rows, start=1):
            if _defined(row, flag_column) and row[flag_column].lower() in _DUMMY_FLAGS:
                continue  # residual peaks and other dummy sites carry no scattering
            label = row[label_column] if label_column is not None else f"A{number}"
            raw_element = row[element_column] if element_column is not None else label
            occupancy = cif_number(row[occupancy_column]) if _defined(row, occupancy_column) else 1.0
            if _defined(row, b_iso_column):
                b_iso = cif_number(row[b_iso_column])
            elif _defined(row, u_iso_column):
                b_iso = 8.0 * math.pi * math.pi * cif_number(row[u_iso_column])
            else:
                b_iso = anisotropic.get(label, 0.0)
            asymmetric.append(
                CrystalAtom(
                    label=label,
                    element=_element_symbol(raw_element, preferred),
                    fractional=np.array(
                        [_coordinate(row[x_column]), _coordinate(row[y_column]),
                         _coordinate(row[z_column])],
                        dtype=float,
                    ),
                    occupancy=occupancy,
                    b_iso=b_iso,
                )
            )
        break

    def same(difference: np.ndarray) -> bool:
        difference = difference - np.rint(difference)
        if direct is None:
            return float(np.linalg.norm(difference)) < FRACTIONAL_TOLERANCE
        return float(np.linalg.norm(direct @ difference)) < SITE_TOLERANCE

    result: list[CrystalAtom] = []
    for atom in asymmetric:
        # Remove repeated images of this source site only. Independent disorder
        # components retain their own occupancy and displacement parameters.
        images: list[np.ndarray] = []
        tensor = tensors.get(atom.label)
        if tensor is not None:
            rotations = [r for r, t in symmetry
                         if same(r @ atom.fractional + t - atom.fractional)]
            if rotations:
                tensor = stabilize(tensor, rotations)
        for matrix, translation in symmetry:
            fractional = matrix @ atom.fractional + translation
            fractional = fractional - np.floor(fractional)
            fractional[np.isclose(fractional, 1.0, rtol=0., atol=1e-9)] = 0.0
            if any(same(fractional - existing) for existing in images):
                continue
            images.append(fractional)
            result.append(
                CrystalAtom(
                    label=atom.label,
                    element=atom.element,
                    fractional=fractional,
                    occupancy=atom.occupancy,
                    b_iso=atom.b_iso,
                    u_star=components(matrix @ tensor @ matrix.T) if tensor is not None else None,
                )
            )
    return result


def composition_issues(cif: CifData, atoms: Sequence[CrystalAtom],
                       *, relative: float = 0.02) -> tuple[dict, ...]:
    """Disagreements between the expanded cell and _chemical_formula_sum × Z.

    Each issue is a dict with ``code`` and context. Without Z only the
    proportions are compared.
    """
    formula = formula_elements(cif)
    if not formula or not atoms:
        return ()
    found: dict[str, float] = {}
    for atom in atoms:
        found[atom.element] = found.get(atom.element, 0.0) + atom.occupancy
    z_text = cif.get("_cell_formula_units_z") or ""
    try:
        z = cif_number(z_text) if z_text.strip() not in {"", "?", "."} else None
    except XRDDataError:
        z = None
    if z is not None and z <= 0:
        z = None
    if z is None:
        # The ratio found/formula must be the same for every element.
        ratios = [found.get(element, 0.0) / count for element, count in formula.items() if count > 0]
        z = sum(ratios) / len(ratios) if ratios else 0.0
        if z <= 0:
            return ({"code": "composition", "found": found, "expected": formula, "z": None},)
        estimated = True
    else:
        estimated = False
    expected = {element: count * z for element, count in formula.items()}
    mismatched = any(
        abs(found.get(element, 0.0) - expected.get(element, 0.0))
        > max(relative * expected.get(element, 0.0), 0.05)
        for element in set(found) | set(expected)
    )
    if not mismatched:
        return ()
    return ({"code": "composition", "found": found, "expected": expected,
             "z": None if estimated else z},)


@dataclass
class CrystalStructure:
    cif: CifData
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    direct: np.ndarray
    reciprocal: np.ndarray
    symmetry: list[tuple[np.ndarray, np.ndarray]]
    atoms: list[CrystalAtom]
    space_group: str
    formula: str
    symmetry_expressions: tuple[str, ...] = ()
    # Non-fatal problems found while reading (see composition_issues).
    issues: tuple[dict, ...] = ()

    @classmethod
    def from_cif(cls, cif: CifData) -> "CrystalStructure":
        required = [
            "_cell_length_a",
            "_cell_length_b",
            "_cell_length_c",
            "_cell_angle_alpha",
            "_cell_angle_beta",
            "_cell_angle_gamma",
        ]
        missing = [name for name in required if cif.get(name) is None]
        if missing:
            raise XRDDataError("crystal_cell_missing", fields=tuple(missing))
        a, b, c = (cif_number(cif.get(name) or "") for name in required[:3])
        alpha, beta, gamma = (
            cif_number(cif.get(name) or "") for name in required[3:]
        )
        direct = direct_basis(a, b, c, alpha, beta, gamma)
        reciprocal = np.linalg.inv(direct).T
        space_group = next(
            (text for tag in (*HM_TAGS, *HALL_TAGS)
             if (text := cif.get(tag)) and text.strip().casefold() not in {".", "?", "not specified"}),
            "not specified",
        )
        expressions, symmetry = cif_symmetry(cif, direct.T @ direct)
        atoms = expanded_atoms(cif, symmetry, direct)
        formula = cif.get("_chemical_formula_sum", default="not specified") or "not specified"
        return cls(
            cif,
            a,
            b,
            c,
            alpha,
            beta,
            gamma,
            direct,
            reciprocal,
            symmetry,
            atoms,
            space_group,
            formula,
            expressions,
            composition_issues(cif, atoms),
        )

    def reciprocal_vector(self, hkl: Sequence[int]) -> np.ndarray:
        return self.reciprocal @ np.asarray(hkl, dtype=float)

    def d_spacing(self, hkl: Sequence[int]) -> float:
        length = float(np.linalg.norm(self.reciprocal_vector(hkl)))
        if length < 1e-14:
            raise XRDDataError("crystal_d_000")
        return 1.0 / length

    def two_theta(self, hkl: Sequence[int], wavelength: float) -> float | None:
        argument = wavelength / (2.0 * self.d_spacing(hkl))
        if argument > 1.0 + 1e-12:
            return None
        return math.degrees(2.0 * math.asin(min(1.0, argument)))

    def equivalent_reflections(self, hkl: Sequence[int]) -> list[tuple[int, int, int]]:
        source = np.asarray(hkl, dtype=float)
        result: set[tuple[int, int, int]] = set()
        for matrix, _translation in self.symmetry:
            transformed = np.linalg.solve(matrix.T, source)
            rounded = np.rint(transformed).astype(int)
            if not np.allclose(transformed, rounded, atol=1e-7):
                continue
            item = tuple(int(value) for value in rounded)
            result.add(item)
            result.add(tuple(-value for value in item))
        if not result:
            item = tuple(int(value) for value in hkl)
            result = {item, tuple(-value for value in item)}
        return sorted(result)

    def is_systematically_absent(self, hkl: Sequence[int]) -> bool:
        return is_absent(hkl, self.symmetry)


@dataclass(frozen=True)
class DisplayAtom:
    element: str
    fractional: np.ndarray
    cartesian: np.ndarray
    occupancy: float


def unit_cell_display_atoms(crystal: CrystalStructure) -> list[DisplayAtom]:
    """Include opposite-boundary copies of atoms on a unit-cell face."""

    result: list[DisplayAtom] = []
    for atom in crystal.atoms:
        choices: list[list[float]] = []
        for coordinate in atom.fractional:
            choices.append([0.0, 1.0] if abs(coordinate) < 1e-8 else [float(coordinate)])
        for x in choices[0]:
            for y in choices[1]:
                for z in choices[2]:
                    fractional = np.array([x, y, z], dtype=float)
                    result.append(
                        DisplayAtom(
                            atom.element,
                            fractional,
                            crystal.direct @ fractional,
                            atom.occupancy,
                        )
                    )
    return result


# Historical public names retained for compatibility.
Atom = CrystalAtom
Crystal = CrystalStructure


__all__ = [
    "Atom",
    "CifData",
    "CifLoop",
    "Crystal",
    "CrystalAtom",
    "CrystalStructure",
    "DisplayAtom",
    "cif_number",
    "direct_basis",
    "composition_issues",
    "expanded_atoms",
    "formula_elements",
    "parse_symmetry_operation",
    "unit_cell_display_atoms",
]
