"""Translated text for coded data errors (``models.data_errors.XRDDataError``).

A code with a ``data_error.<code>`` catalogue entry is translated here; other
codes keep the English text the error was raised with. A context value that is
itself a coded error is translated in turn, and a ``(key, values)`` pair names a
catalogue phrase, such as the part of a file that could not be read.
"""

from __future__ import annotations

from .catalog import ENGLISH, tr


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return ""


def has_data_error_text(code: object) -> bool:
    return isinstance(code, str) and f"data_error.{code}" in ENGLISH


def data_error_text(error: BaseException, language: str | None = None) -> str:
    """Return the message of ``error`` in ``language`` (default: current)."""

    code = getattr(error, "code", None)
    if not has_data_error_text(code):
        return str(error)
    values = {
        name: _context_text(value, language)
        for name, value in getattr(error, "context", {}).items()
    }
    return tr(f"data_error.{code}", language).format_map(_Blank(values)).strip()


def _context_text(value: object, language: str | None) -> object:
    if isinstance(value, BaseException):
        return data_error_text(value, language)
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], str)
        and value[0] in ENGLISH
        and isinstance(value[1], dict)
    ):
        return tr(value[0], language).format_map(_Blank(value[1]))
    return value
