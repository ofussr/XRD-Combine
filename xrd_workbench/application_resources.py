"""Locate application-owned files in source and frozen distributions."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
import sys


def resource_path(filename: str) -> Path | None:
    """Return the first existing copy of an application resource."""

    package = Path(__file__).resolve().parent
    candidates = (
        package / "resources" / filename,
        Path(getattr(sys, "_MEIPASS", package)) / filename,
        Path(sys.executable).resolve().parent / filename,
        Path(sys.executable).resolve().parent / "xrd_workbench" / "resources" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


REFINEMENT_EXAMPLES = "examples/refinement"
EXAMPLE_PROJECTS = {"start": "Start.xrdproject", "solved": "Solved.xrdproject"}


def example_project(key: str) -> Path | None:
    return resource_path(f"{REFINEMENT_EXAMPLES}/{EXAMPLE_PROJECTS[key]}")


def is_example_path(path: Path) -> bool:
    """Protect templates and inputs even if opened through the regular file dialog."""
    location = path.resolve()
    return any(template is not None and location.is_relative_to(template.resolve().parent)
               for template in (example_project(key) for key in EXAMPLE_PROJECTS))


def legacy_refinement_example(path: Path, digest: str) -> Path | None:
    """Only substitute the known synthetic RC1 input, never another measurement."""
    old = "764c0f55eda673d4da1b08d06989cd97329c2ee55c04c24d13f54d09c5f5aa07"
    saved = PureWindowsPath(path).as_posix()
    name = f"{REFINEMENT_EXAMPLES}/01_Input/00_Mixture.xrdml"
    if not path.exists() and digest == old and saved.endswith("/"+name):
        return resource_path(f"{REFINEMENT_EXAMPLES}/01_Input/00_Mixture.pdcif")
    return None


def relocated_example_input(path: Path) -> Path | None:
    """Find a saved example's input after moving or updating the installation."""
    # A Windows project may be reopened on Linux or macOS.
    saved = PureWindowsPath(path)
    relative = f"{REFINEMENT_EXAMPLES}/01_Input/{saved.name}"
    if saved.as_posix().endswith("/" + relative) and not path.exists():
        return resource_path(relative)
    return None


__all__ = ["resource_path", "EXAMPLE_PROJECTS", "example_project", "is_example_path",
           "relocated_example_input"]
