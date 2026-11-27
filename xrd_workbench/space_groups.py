"""Runtime access to the compact spglib-derived space-group table."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys

try:
    from .localization import localised
except ImportError:  # pragma: no cover
    from localization import localised


@dataclass(frozen=True)
class SpaceGroupSetting:
    hall_number: int
    number: int
    international_short: str
    international_full: str
    choice: str
    hall_symbol: str
    operations: tuple[str, ...]

    @property
    def label(self) -> str:
        suffix = f" [{self.choice}]" if self.choice else ""
        return f"{self.number}: {self.international_short}{suffix}"

    @property
    def crystal_system(self) -> str:
        for maximum, name in ((2, "triclinic"), (15, "monoclinic"),
                              (74, "orthorhombic"), (142, "tetragonal"),
                              (167, "trigonal"), (194, "hexagonal"), (230, "cubic")):
            if self.number <= maximum:
                return name
        raise ValueError(f"Invalid space-group number: {self.number}")


CRYSTAL_SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal",
                   "trigonal", "hexagonal", "cubic")


def cell_parameter_rules(setting: SpaceGroupSetting) -> tuple[int | float, ...]:
    """Sources for a,b,c,alpha,beta,gamma: integer index or fixed float value.

    An index equal to its position denotes an independent parameter. Monoclinic
    unique axes and rhombohedral versus hexagonal settings are retained.
    """
    system = setting.crystal_system
    if system == "triclinic":
        return (0, 1, 2, 3, 4, 5)
    if system == "monoclinic":
        angles: list[int | float] = [90., 90., 90.]
        unique_axis = setting.choice.lstrip("-")[:1] or "b"
        angle = "abc".index(unique_axis)
        angles[angle] = angle + 3
        return (0, 1, 2, *angles)
    if system == "orthorhombic":
        return (0, 1, 2, 90., 90., 90.)
    if system == "cubic":
        return (0, 0, 0, 90., 90., 90.)
    if system == "trigonal" and setting.choice == "R":
        return (0, 0, 0, 3, 3, 3)
    return (0, 0, 2, 90., 90., 90. if system == "tetragonal" else 120.)


def _data_path() -> Path:
    candidates = (
        Path(__file__).resolve().parent / "resources" / "space_groups.json",
        Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        / "space_groups.json",
        Path(sys.executable).resolve().parent / "space_groups.json",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("space_groups.json was not found")


def _load() -> tuple[SpaceGroupSetting, ...]:
    data = json.loads(_data_path().read_text(encoding="utf-8"))
    return tuple(
        SpaceGroupSetting(
            hall_number=int(item["hall_number"]),
            number=int(item["number"]),
            international_short=item["international_short"],
            international_full=item["international_full"],
            choice=item["choice"],
            hall_symbol=item["hall_symbol"],
            operations=tuple(item["operations"]),
        )
        for item in data["settings"]
    )


SETTINGS = _load()
BY_HALL_NUMBER = {item.hall_number: item for item in SETTINGS}
BY_LABEL = {item.label: item for item in SETTINGS}


# Symmorphic starting points only: peak indexing does not establish a space group.
_INDEXED_GROUPS = {
    "triclinic": {"P": 1},
    "monoclinic": {"P": 10, "A": 12, "B": 12, "C": 12, "I": 12},
    "orthorhombic": {"P": 47, "A": 65, "B": 65, "C": 65, "F": 69, "I": 71},
    "tetragonal": {"P": 123, "I": 139},
    "trigonal": {"P": 164, "R": 166},
    # Visser reports trigonal lattices in hexagonal axes as "hexagonal".
    "hexagonal": {"P": 191, "R": 166},
    "cubic": {"P": 221, "F": 225, "I": 229},
}


def default_indexed_setting(
    system: str, cell: tuple[float, ...], *, centring: str = "P",
) -> SpaceGroupSetting | None:
    """Choose an editor default that preserves the indexed basis and centring."""
    number = _INDEXED_GROUPS.get(system, {}).get(centring)
    settings = sorted(
        (setting for setting in SETTINGS
         if setting.number == number
         # The full symbol gives the actual centring of a nonstandard setting.
         and setting.international_full.startswith(centring)
         and (centring != "R" or setting.choice == "H")),
        key=lambda setting: not setting.choice.lstrip("-").startswith("b"),
    )
    for setting in settings:
        rules = cell_parameter_rules(setting)
        constrained = (cell[rule] if isinstance(rule, int) else rule for rule in rules)
        if all(math.isclose(value, required, rel_tol=1e-7, abs_tol=1e-6)
               for value, required in zip(cell, constrained, strict=True)):
            return setting
    return None


def setting_from_label(label: str) -> SpaceGroupSetting:
    try:
        return BY_LABEL[label]
    except KeyError as exc:
        raise ValueError(f"Unknown space-group setting: {label}") from exc


def _normalise_setting_text(value: str) -> str:
    return re.sub(r"[\s_]", "", value).casefold()


def setting_from_user_text(value: str) -> SpaceGroupSetting:
    """Resolve a typed IT number, Hermann-Mauguin symbol, or Hall setting.

    When a short Hermann-Mauguin symbol has several axis/origin choices, the
    first spglib setting is the conventional default.  A choice in brackets or
    a full symbol selects the requested non-default setting explicitly.
    """
    text = value.strip()
    if text in BY_LABEL:
        return BY_LABEL[text]
    if not text:
        raise ValueError(localised(
            "Enter a space group.",
            "Saisissez un groupe d’espace.",
            "Введите пространственную группу.",
        ))

    hall_match = re.fullmatch(r"hall\s*(?:no\.?|number|№|#)?\s*[:=]?\s*(\d+)", text, re.I)
    if hall_match:
        setting = BY_HALL_NUMBER.get(int(hall_match.group(1)))
        if setting is not None:
            return setting

    if text.isdecimal():
        number = int(text)
        match = next((item for item in SETTINGS if item.number == number), None)
        if match is not None:
            return match

    needle = _normalise_setting_text(text)
    matches: list[SpaceGroupSetting] = []
    for item in SETTINGS:
        suffix = f"[{item.choice}]" if item.choice else ""
        aliases = {
            item.label,
            item.international_short,
            item.international_full,
            item.hall_symbol,
            f"{item.number}:{item.international_short}",
            f"{item.international_short}{suffix}",
            f"{item.number}:{item.international_short}{suffix}",
        }
        if needle in {_normalise_setting_text(alias) for alias in aliases}:
            matches.append(item)
    if matches:
        return matches[0]

    raise ValueError(localised(
        f"Unknown space group or setting: {value!r}.",
        f"Groupe d’espace ou choix inconnu : {value!r}.",
        f"Неизвестная пространственная группа или установка: {value!r}.",
    ))
