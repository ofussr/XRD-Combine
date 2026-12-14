"""CSV export and JSON diagnostic report of Bruker RAW files. No Qt imports."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from ..models.data_errors import XRDDataError
from .bruker_raw import BrukerRawFile, pole_grid, select_ranges


def export_csv(
    raw: BrukerRawFile,
    output: str | Path,
    range_index: int | None = None,
    channel: int = 0,
) -> None:
    """
    Write the data as CSV.

    Pole figure with no range selected:
        chi_deg, phi_deg, intensity

    One selected range, or the only one:
        the scan axis and every measurement channel

    Several ranges otherwise:
        range, x, intensity and the starting drive positions
    """
    output = Path(output)
    selected = select_ranges(raw, range_index)

    if raw.is_pole_figure and range_index is None:
        phi, chi, intensity = pole_grid(raw, channel)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["chi_deg", "phi_deg", "intensity"])
            for row, chi_value in enumerate(chi):
                valid = np.isfinite(intensity[row])
                for phi_value, value in zip(phi[valid], intensity[row, valid]):
                    writer.writerow((f"{chi_value:.12g}", f"{phi_value:.12g}", f"{value:.12g}"))
        return

    if len(selected) == 1:
        scan = selected[0]
        table = np.column_stack((scan.axis, scan.data))
        axis_label = f"{scan.axis_name}_deg"
        header = ",".join([axis_label, *scan.channel_names])
        np.savetxt(
            output,
            table,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.12g",
        )
        return

    drive_names = sorted({name for scan in selected for name in scan.drives})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["range", "scan_axis", "x", "intensity", *drive_names]
        )
        for scan in selected:
            if channel >= scan.channel_count:
                raise XRDDataError(
                    "raw_missing_channel", index=scan.index, channel=channel
                )
            drive_coordinates = {
                name: scan.coordinate(name) for name in drive_names
            }
            for point_index, (point, value) in enumerate(
                zip(scan.axis, scan.data[:, channel])
            ):
                coordinates = [
                    drive_coordinates[name][point_index]
                    for name in drive_names
                ]
                writer.writerow(
                    [
                        scan.index,
                        scan.axis_name,
                        f"{point:.12g}",
                        f"{value:.12g}",
                        *[f"{coordinate:.12g}" for coordinate in coordinates],
                    ]
                )


def raw_metadata_report(raw: BrukerRawFile) -> dict[str, Any]:
    """Build a JSON-ready diagnostic report without intensity arrays."""
    ranges: list[dict[str, Any]] = []
    for scan in raw.ranges:
        ranges.append(
            {
                "index": scan.index,
                "scan_type": scan.scan_type,
                "axis_name": scan.axis_name,
                "axis_start": float(scan.axis[0]) if scan.point_count else None,
                "axis_end": float(scan.axis[-1]) if scan.point_count else None,
                "point_count": int(scan.point_count),
                "channel_count": int(scan.channel_count),
                "channel_names": scan.channel_names,
                "step_size": scan.step_size,
                "time_per_step": scan.time_per_step,
                "drives": scan.drives,
                "generator_voltage": scan.generator_voltage,
                "generator_current": scan.generator_current,
                "wavelength": scan.wavelength,
                "scan_path": {
                    "primary_drive": scan.scan_path.primary_drive,
                    "drive_steps": scan.scan_path.drive_steps,
                    "source": scan.scan_path.source,
                    "reason": scan.scan_path.reason,
                },
                "metadata": scan.metadata,
            }
        )
    return {
        "path": str(raw.path),
        "version": raw.version,
        "magic": raw.magic,
        "date": raw.date,
        "time": raw.time,
        "measurement_type": raw.measurement_type,
        "geometry": {
            "kind": raw.geometry.kind,
            "inner_drives": raw.geometry.inner_drives,
            "outer_drives": raw.geometry.outer_drives,
            "source": raw.geometry.source,
            "reason": raw.geometry.reason,
        },
        "metadata": raw.metadata,
        "ranges": ranges,
    }


__all__ = ["export_csv", "raw_metadata_report"]
