"""Command-line tool for Siemens/Bruker RAW files.

    python -m xrd_workbench.tools.bruker_raw scan.raw
    python -m xrd_workbench.tools.bruker_raw scan.raw --csv scan.csv
    python -m xrd_workbench.tools.bruker_raw scan.raw --json report.json
    python -m xrd_workbench.tools.bruker_raw scan.raw --plot scan.png --log
    python -m xrd_workbench.tools.bruker_raw multi_range.raw --range 4 --csv range_4.csv

Reading and export use ``xrd_workbench.io``; ``--plot`` draws with the
application's own plots (Qt is loaded only for it). Output follows the
language saved by the application unless ``--lang en|fr|ru`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..io.bruker_raw import BrukerRawFile, read_bruker_raw
from ..io.bruker_raw_export import export_csv, raw_metadata_report
from ..localization import (
    LANGUAGES,
    data_error_text,
    get_language,
    load_language,
    set_language,
    tr,
)

PLOT_FORMATS = (".png", ".svg", ".pdf")


def print_summary(raw: BrukerRawFile) -> None:
    metadata = raw.metadata
    print(tr("raw_tool.file", path=raw.path))
    print(tr("raw_tool.format", magic=raw.magic, version=raw.version))
    print(tr("raw_tool.date", date=raw.date, time=raw.time))
    for field in ("status", "user", "site", "creator"):
        if metadata.get(field):
            print(tr(f"raw_tool.{field}", value=metadata[field]))
    if metadata.get("anode"):
        wavelength = metadata.get("alpha1")
        suffix = f"; Kα1 = {wavelength:g} Å" if wavelength is not None else ""
        print(tr("raw_tool.anode", anode=metadata["anode"], suffix=suffix))
    print(tr("raw_tool.ranges", count=len(raw.ranges)))
    print(tr("raw_tool.measurement", kind=raw.measurement_type))

    if raw.is_pole_figure:
        sizes = np.array([scan.point_count for scan in raw.ranges])
        maximum = int(sizes.max(initial=0))
        full = int(np.count_nonzero(sizes == maximum)) if maximum else 0
        partial = int(np.count_nonzero((sizes > 0) & (sizes < maximum)))
        empty = int(np.count_nonzero(sizes == 0))
        first = next(scan for scan in raw.ranges if scan.point_count)
        print(tr("raw_tool.pole_ranges", full=full, partial=partial, empty=empty,
                 points=maximum))
        print(
            f"2θ = {first.two_theta:g}°; θ = {first.theta:g}°; "
            f"χ = {min(scan.chi for scan in raw.ranges):g}–"
            f"{max(scan.chi for scan in raw.ranges):g}°"
        )
        print(tr("raw_tool.phi", start=f"{first.start_angle:g}",
                 step=f"{first.step_size:g}"))
        return

    if raw.is_rsm:
        nonempty = [scan for scan in raw.ranges if scan.point_count]
        sizes = np.asarray([scan.point_count for scan in raw.ranges], dtype=int)
        maximum = int(sizes.max(initial=0))
        partial = int(np.count_nonzero((sizes > 0) & (sizes < maximum)))
        empty = int(np.count_nonzero(sizes == 0))
        two_theta = np.asarray(
            [scan.drives["2Theta"] for scan in nonempty], dtype=float
        )
        print(tr("raw_tool.rsm", recorded=len(nonempty), partial=partial, empty=empty,
                 low=f"{two_theta.min():g}", high=f"{two_theta.max():g}"))

    shown = raw.ranges if len(raw.ranges) <= 10 else raw.ranges[:5] + raw.ranges[-2:]
    for scan in shown:
        end = float(scan.axis[-1]) if scan.point_count else scan.start_angle
        channels = ", ".join(scan.channel_names) or "-"
        print(tr(
            "raw_tool.range", index=scan.index, scan_type=scan.scan_type,
            axis=scan.axis_name, start=f"{scan.start_angle:g}", end=f"{end:g}",
            step=f"{scan.step_size:g}", points=scan.point_count, channels=channels,
        ))
        fixed = [
            f"{name}={value:g}°"
            for name, value in scan.drives.items()
            if name not in scan.scan_path.moving_drives and np.isfinite(value)
        ]
        if fixed:
            print(tr("raw_tool.fixed", values="; ".join(fixed)))
    if len(raw.ranges) > len(shown):
        print(tr("raw_tool.skipped", count=len(raw.ranges) - len(shown)))


def _tolerant_console() -> None:
    """Replace characters the console cannot show instead of failing."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def _language(argv: list[str] | None) -> str:
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lang", choices=tuple(LANGUAGES))
    known, _rest = early.parse_known_args(argv)
    return known.lang or load_language()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=tr("raw_tool.description"))
    parser.add_argument("raw", type=Path, help=tr("raw_tool.help_raw"))
    parser.add_argument("--csv", type=Path, help=tr("raw_tool.help_csv"))
    parser.add_argument("--plot", nargs="?", const="show", help=tr("raw_tool.help_plot"))
    parser.add_argument("--range", type=int, dest="range_index",
                        help=tr("raw_tool.help_range"))
    parser.add_argument("--channel", type=int, default=0, help=tr("raw_tool.help_channel"))
    parser.add_argument("--log", action="store_true", help=tr("raw_tool.help_log"))
    parser.add_argument("--json", type=Path, dest="json_output", help=tr("raw_tool.help_json"))
    parser.add_argument("--lang", choices=tuple(LANGUAGES), help=tr("raw_tool.help_lang"))
    return parser


def main(argv: list[str] | None = None) -> None:
    _tolerant_console()
    previous = get_language()
    set_language(_language(argv))
    try:
        _run(_parser(), argv)
    finally:
        set_language(previous)


def _run(parser: argparse.ArgumentParser, argv: list[str] | None) -> None:
    args = parser.parse_args(argv)
    if args.plot and args.plot != "show" and Path(args.plot).suffix.lower() not in PLOT_FORMATS:
        parser.error(tr("raw_tool.plot_format"))

    try:
        raw = read_bruker_raw(args.raw)
        print_summary(raw)

        if args.csv:
            export_csv(raw, args.csv, args.range_index, args.channel)
            print(tr("raw_tool.csv_saved", path=args.csv))

        if args.json_output:
            args.json_output.write_text(
                json.dumps(raw_metadata_report(raw), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(tr("raw_tool.json_saved", path=args.json_output))
    except (OSError, ValueError) as error:
        print(tr("raw_tool.error", message=data_error_text(error)), file=sys.stderr)
        raise SystemExit(1) from error

    if args.plot:
        # The interface is loaded only here: reading and export need no Qt.
        from ..ui_qt.raw_preview import save_raw_plot, show_raw_plot
        if args.plot == "show":
            show_raw_plot(raw, args.range_index, args.channel, args.log)
        else:
            output = Path(args.plot)
            save_raw_plot(raw, output, args.range_index, args.channel, args.log)
            print(tr("raw_tool.plot_saved", path=output))


if __name__ == "__main__":
    main()
