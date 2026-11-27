"""Resolve a CIF space-group setting without guessing axes or origin."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from ..space_groups import SETTINGS
from .data_errors import XRDDataError

if TYPE_CHECKING:
    from .crystal import CifData

OPERATION_TAGS = (
    "_space_group_symop_operation_xyz", "_space_group.symop_operation_xyz",
    "_space_group_symop.operation_xyz",
    "_symmetry_equiv_pos_as_xyz", "_symmetry_equiv.pos_as_xyz",
)
HM_TAGS = (
    "_space_group_name_h-m_alt", "_space_group.name_h-m_alt",
    "_symmetry_space_group_name_h-m", "_symmetry.space_group_name_h-m",
    "_space_group_name_h-m_full", "_space_group.name_h-m_full",
)
HALL_TAGS = (
    "_space_group_name_hall", "_space_group.name_hall",
    "_symmetry_space_group_name_hall", "_symmetry.space_group_name_hall",
)
NUMBER_TAGS = (
    "_space_group_it_number", "_space_group.it_number",
    "_symmetry_int_tables_number", "_symmetry.int_tables_number",
)
CHOICE_TAGS = (
    "_space_group_it_coordinate_system_code", "_space_group.it_coordinate_system_code",
)
TRANSFORM_TAGS = (
    "_space_group.transform_pp_abc", "_space_group_transform_pp_abc",
    "_space_group.transform_qq_xyz", "_space_group_transform_qq_xyz",
)


def _values(cif: CifData, tags: tuple[str, ...]) -> tuple[str, ...]:
    values = []
    for tag in tags:
        for value in (cif.get(tag) or "", *cif.loop_column(tag)):
            text = value.strip()
            if text.casefold() not in {"", "?", ".", "not specified"}:
                values.append(text)
    return tuple(dict.fromkeys(values))


def _key(value: str) -> str:
    return re.sub(r"[\s_]", "", value.replace("−", "-")).casefold()


def _hall_key(value: str) -> str:
    # Whitespace separates Hall tokens: a screw axis and two distinct axes
    # must not become the same symbol.
    return " ".join(value.replace("_", " ").replace("−", "-").casefold().split())


def _matches_choice(choice: str, code: str) -> bool:
    choice, code = _key(choice), _key(code)
    if choice == code or (not choice and code == "abc"):
        return True
    if code in {"1", "2"}:
        return choice.startswith(code)
    if code in {"a", "b", "c"}:
        return choice.lstrip("-").startswith(code) and choice[-1:] in {"1", "2", "3"}
    if code in {"abc", "ba-c", "cab", "-cba", "bca", "a-cb"}:
        return choice.lstrip("12") == ("" if code == "abc" else code)
    return False


def cif_symmetry(cif: CifData, metric: np.ndarray):
    """Return the operation text and parsed operations used by every CIF consumer."""
    from .crystal import parse_symmetry_operation

    def parse(expressions):
        return [parse_symmetry_operation(item, metric=metric) for item in expressions]

    explicit = tuple(cif.loop_column(*OPERATION_TAGS))
    if not explicit:
        explicit = tuple(value for tag in OPERATION_TAGS if (value := cif.get(tag)) is not None)
    if explicit:
        return explicit, parse(explicit)

    hall = _values(cif, HALL_TAGS)
    names = _values(cif, HM_TAGS)
    numbers = _values(cif, NUMBER_TAGS)
    choices = _values(cif, CHOICE_TAGS)
    transforms = _values(cif, TRANSFORM_TAGS)
    metadata = (*hall, *names, *numbers, *choices, *transforms)

    def fail(reason):
        raise XRDDataError("crystal_symmetry_" + reason, space_group=" / ".join(metadata))

    if not metadata:
        identity = ("x,y,z",)
        return identity, parse(identity)

    if not (hall or names or numbers) or (
        not hall and any(_key(value) not in {"a,b,c", "x,y,z"} for value in transforms)
    ):
        fail("unsupported")

    # Intersect each declaration separately. An unrecognised field must not
    # disappear merely because a different field names a known setting.
    selectors = [
        {s.hall_number for s in SETTINGS if _hall_key(s.hall_symbol) == _hall_key(value)}
        for value in hall
    ]
    for value in numbers:
        if not re.fullmatch(r"\d+(?:\.0+)?", value):
            fail("unsupported")
        number = int(value.split(".")[0])
        selectors.append({s.hall_number for s in SETTINGS if s.number == number})
    for value in names:
        symbol, separator, code = _key(value).partition(":")
        for legacy, modern in (("abm2", "aem2"), ("aba2", "aea2"),
                               ("cmca", "cmce"), ("cmma", "cmme"), ("ccca", "ccce")):
            if symbol == legacy:
                symbol = modern
        if symbol.startswith("h") and not separator:
            symbol, separator, code = "r" + symbol[1:], ":", "h"
        matching = {s.hall_number for s in SETTINGS
                    if symbol in {_key(s.international_full), _key(s.international_short)}
                    or (symbol == "1" and s.number == 1)}
        selectors.append(matching)
        if separator:
            selectors.append({s.hall_number for s in SETTINGS if _matches_choice(s.choice, code)})
    for value in choices:
        selectors.append({s.hall_number for s in SETTINGS if _matches_choice(s.choice, value)})
    if any(not selector for selector in selectors):
        fail("unsupported")
    allowed = set.intersection(*selectors)
    if not allowed:
        fail("conflict")

    compatible = {}
    evaluated = set()
    for setting in SETTINGS:
        expressions = setting.operations
        key = frozenset(expressions)
        if setting.hall_number not in allowed or key in evaluated:
            continue
        evaluated.add(key)
        try:
            compatible[key] = expressions, parse(expressions)
        except XRDDataError as error:
            if error.code != "crystal_symmetry":
                raise
    if not compatible:
        fail("metric")
    if len(compatible) > 1:
        fail("ambiguous")
    return next(iter(compatible.values()))
