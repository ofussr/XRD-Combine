"""Toolkit-independent CIF tokenisation and basic data-block parsing."""

from __future__ import annotations

from pathlib import Path

from ..cif_lexer import CifLexError, CifToken, iter_cif_tokens, lex_cif_text
from ..models.crystal import CifData, CifLoop
from ..models.data_errors import XRDDataError


def tokenize_cif(text: str) -> list[str]:
    """Tokenize CIF 1.1 text and report a structured parse error."""
    return [token.value for token in _tokens(text)]


def _tokens(text: str) -> list[CifToken]:
    try:
        return lex_cif_text(text)
    except CifLexError as exc:
        raise XRDDataError(
            "cif_lex",
            line_number=exc.line_number,
            reason=exc.reason,
        ) from exc


def _tag(name):
    """Match DDLm category.item spellings with the existing CIF model."""
    if "." not in name:
        return name
    tag = name.lower().replace(".", "_", 1)
    return {
        "_diffrn_radiation_wavelength_value": "_diffrn_radiation_wavelength",
        "_space_group_name_h_m_alt": "_space_group_name_h-m_alt",
        "_pd_meas_angle_2theta": "_pd_meas_2theta_scan",
    }.get(tag, tag)


def _blocks(source, tokens):
    data = CifData(source, {}, [])
    seen = False
    token = next(tokens, None)
    while token is not None:
        if token.kind == "data":
            if seen or data.values or data.loops:
                yield data
            seen = True
            data = CifData(source, {}, [], token.value[5:])
        elif token.kind == "loop":
            tags = []
            token = next(tokens, None)
            while token is not None and token.kind == "tag":
                tags.append(_tag(token.value))
                token = next(tokens, None)
            if not tags:
                raise XRDDataError("cif_loop_no_columns")
            rows, row = [], []
            while token is not None and token.kind == "value":
                row.append(token.value)
                if len(row) == len(tags):
                    rows.append(row)
                    row = []
                token = next(tokens, None)
            if row:
                raise XRDDataError("cif_loop_width", value_count=len(rows)*len(tags)+len(row),
                                   column_count=len(tags))
            data.loops.append(CifLoop(tags, rows))
            continue
        elif token.kind == "tag":
            value = next(tokens, None)
            if value is None or value.kind != "value":
                raise XRDDataError("cif_field_missing", field=token.value)
            data.values[_tag(token.value).lower()] = value.value
        token = next(tokens, None)
    yield data


def read_cif_blocks(path: str | Path, *, single=False) -> list[CifData]:
    """Read independent named blocks with one token of lookahead."""
    source = Path(path).expanduser().resolve()
    try:
        with source.open(encoding="utf-8-sig", errors="replace") as stream:
            blocks = _blocks(source, iter_cif_tokens(stream))
            first = next(blocks)
            if single and next(blocks, None) is not None:
                raise XRDDataError("cif_multiple_blocks")
            return [first, *blocks]
    except CifLexError as exc:
        raise XRDDataError("cif_lex", line_number=exc.line_number, reason=exc.reason) from exc


def read_cif_data(path: str | Path) -> CifData:
    """Strict single-structure API. Never merge unrelated blocks."""
    return read_cif_blocks(path, single=True)[0]


__all__ = ["read_cif_blocks", "read_cif_data", "tokenize_cif"]
