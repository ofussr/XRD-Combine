"""Command-line tool for Bruker RAW files: summary, CSV, JSON and plots."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from qt_test_support import PYSIDE_AVAILABLE
from test_bruker_raw_geometry import make_v3_range, write_v3
from xrd_workbench.tools.bruker_raw import main

SIGNATURES = {".png": b"\x89PNG", ".svg": b"<?xml", ".pdf": b"%PDF"}


def scan_file(folder: Path) -> Path:
    path = folder / "scan.raw"
    write_v3(path, [make_v3_range(axis_code=0, theta=10.0, two_theta=20.0,
                                  values=tuple(float(v) for v in range(1, 41)))])
    return path


def pole_file(folder: Path) -> Path:
    path = folder / "pole.raw"
    write_v3(path, [make_v3_range(axis_code=5, theta=11.0, two_theta=22.0, chi=10.0 * i,
                                  phi=0.0, step=10.0,
                                  values=tuple(float(1 + i + j) for j in range(36)))
                    for i in range(4)])
    return path


def test_summary_csv_and_json(tmp_path, capsys):
    source = scan_file(tmp_path)
    main([str(source), "--csv", str(tmp_path / "out.csv"), "--json", str(tmp_path / "out.json")])
    printed = capsys.readouterr().out
    assert "scan.raw" in printed
    assert (tmp_path / "out.csv").read_text(encoding="utf-8").startswith("2Theta_deg")
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert report["geometry"]["kind"] == "single_scan"


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
@pytest.mark.parametrize("make", [scan_file, pole_file], ids=["scan", "pole"])
@pytest.mark.parametrize("suffix", [".png", ".svg", ".pdf"])
def test_plot_is_saved_in_each_format(tmp_path, make, suffix):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    source = make(tmp_path)
    target = tmp_path / f"plot{suffix}"
    main([str(source), "--plot", str(target)])
    assert target.read_bytes()[:5].startswith(SIGNATURES[suffix])
    assert target.stat().st_size > 1000


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 is unavailable")
def test_logarithmic_single_range_plot(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    source = pole_file(tmp_path)
    target = tmp_path / "range.png"
    main([str(source), "--plot", str(target), "--range", "1", "--log"])
    assert target.read_bytes().startswith(b"\x89PNG")


def test_unknown_plot_format_is_refused(tmp_path):
    source = scan_file(tmp_path)
    with pytest.raises(SystemExit):
        main([str(source), "--plot", str(tmp_path / "plot.jpg")])


# ------------------------------------------------------------ languages and errors

import re
import subprocess
import sys

from xrd_workbench.io.bruker_raw import read_bruker_raw
from xrd_workbench.localization import data_error_text, set_language
from xrd_workbench.models.data_errors import XRDDataError

ROOT = Path(__file__).resolve().parents[1]
CYRILLIC = re.compile("[А-Яа-яЁё]")


@pytest.fixture(autouse=True)
def english_afterwards():
    yield
    set_language("en")


def test_reader_export_and_tool_sources_hold_no_russian_text():
    for name in ("io/bruker_raw.py", "io/bruker_raw_export.py", "tools/bruker_raw.py"):
        text = (ROOT / "xrd_workbench" / name).read_text(encoding="utf-8")
        assert not CYRILLIC.search(text), name


@pytest.mark.parametrize("content, code", [
    (b"RAW", "raw_too_short"),
    (b"NOTARAW!" + bytes(800), "raw_signature"),
    (b"RAW1.01\x00" + bytes(100), "raw_truncated"),
])
def test_reader_errors_are_coded_and_translated(tmp_path, content, code):
    path = tmp_path / "bad.raw"
    path.write_bytes(content)
    with pytest.raises(XRDDataError) as caught:
        read_bruker_raw(path)
    error = caught.value
    assert error.code == code
    english = data_error_text(error, "en")
    assert english == str(error) and not CYRILLIC.search(english)
    assert CYRILLIC.search(data_error_text(error, "ru"))
    assert data_error_text(error, "fr") != english


def test_unknown_range_and_channel_are_coded(tmp_path):
    from xrd_workbench.io.bruker_raw import select_ranges
    from xrd_workbench.io.bruker_raw_export import export_csv
    raw = read_bruker_raw(scan_file(tmp_path))
    with pytest.raises(XRDDataError) as caught:
        select_ranges(raw, 5)
    assert caught.value.code == "raw_no_range"
    pole = read_bruker_raw(pole_file(tmp_path))
    with pytest.raises(XRDDataError) as caught:
        export_csv(pole, tmp_path / "x.csv", channel=3)
    assert caught.value.code == "raw_missing_channel"


@pytest.mark.parametrize("language, word", [("en", "Ranges"), ("fr", "Plages"),
                                            ("ru", "Диапазонов")])
def test_summary_follows_the_language_option(tmp_path, capsys, language, word):
    main([str(scan_file(tmp_path)), "--lang", language])
    assert word in capsys.readouterr().out


def test_summary_uses_the_saved_application_language(tmp_path, capsys, monkeypatch):
    import xrd_workbench.tools.bruker_raw as tool
    monkeypatch.setattr(tool, "load_language", lambda: "fr")
    main([str(scan_file(tmp_path))])
    assert "Plages" in capsys.readouterr().out


def test_unreadable_file_reports_a_message_not_a_traceback(tmp_path, capsys):
    path = tmp_path / "bad.raw"
    path.write_bytes(b"RAW")
    with pytest.raises(SystemExit) as caught:
        main([str(path), "--lang", "en"])
    assert caught.value.code == 1
    assert "too short" in capsys.readouterr().err


def test_russian_summary_survives_a_console_without_cyrillic(tmp_path):
    source = scan_file(tmp_path)
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(ROOT)}
    result = subprocess.run([sys.executable, "-m", "xrd_workbench.tools.bruker_raw", str(source),
                             "--lang", "ru"], cwd=ROOT, env=environment, capture_output=True)
    assert result.returncode == 0, result.stderr.decode("cp1252", "replace")
