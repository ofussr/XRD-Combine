"""Offline external powder checks. Only aggregate metrics and sample IDs leave memory.

Dara, Fei et al. doi:10.1021/acs.chemmater.5c02820, precursor_mixture.
opXRD v11, Hollarek et al. doi:10.5281/zenodo.15298026 (CC BY 4.0).
See VALIDATION.md for holdout and provenance. Run as python -m tools.validate_powder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from xrd_workbench.io.xrdml import read_xrdml
from xrd_workbench.services.analysis import BackgroundSettings
from xrd_workbench.services.background import estimate_background, estimate_search_background
from xrd_workbench.services.full_peak_search import search_full_scan
from xrd_workbench.services.spectral_lines import Companion


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def dara_files(root, final):
    # Split by specimen, stratified by component count. Never by exposure.
    files = sorted((root / "dara").glob("*.xrdml"))
    pairs = {}
    for path in files:
        key, exposure = path.stem.rsplit("--", 1)
        pairs.setdefault(key, set()).add(exposure)
    if len(files) != 40 or any(v != {"2min", "8min"} for v in pairs.values()):
        raise ValueError("Expected 20 complete paired Dara specimens")
    reserved = set()
    for n in (2, 3):
        group = [k for k in pairs if len(k.split("-")) == n]
        if len(group) != 10:
            raise ValueError("Unexpected specimen count")
        reserved.update(sorted(group, key=digest)[:2])
    return [f for f in files if (f.stem.rsplit("--", 1)[0] in reserved) == final]


def scans(root, final, cnrs):
    for path in dara_files(root, final):
        scan, = read_xrdml(path)
        yield "Dara/" + path.stem, scan.x, scan.y, Companion(1.544426 / 1.540598, .5), scan.metadata.get("powder_optics")
    with ZipFile(root / "opxrd.zip") as archive:
        prefix = "HKUST/HKUST-A/" if final else "CNRS/"
        names = sorted((n for n in archive.namelist()
                        if n.startswith(prefix) and n.endswith(".json")), key=digest)
        for name in names if final else names[:cnrs]:
            data = json.loads(archive.read(name))
            yield name, np.array(data["two_theta_values"], float), np.array(data["intensities"], float), None


def check(name, x, y, doublet, optics=None):
    result = dict(sample=name, points=len(x))
    if (y.shape != x.shape or not np.isfinite(x + y).all()
            or np.any(np.diff(x) <= 0)):
        return dict(result, error="invalid input axis or data")
    background = estimate_background(x, y, axis_name="2Theta", spacing=.3).values(x)
    search = estimate_search_background(x, y)
    result["background_finite"] = bool(np.isfinite(background).all())
    result["search_finite"] = search is not None and bool(np.isfinite(search).all())
    peaks = search_full_scan(x, y, axis_name="2Theta", settings=BackgroundSettings(.3),
                             companion=doublet, optics=optics)
    result["peaks"] = len(peaks)
    result["invalid"] = sum(1 for p in peaks if not (x[0] <= p.center <= x[-1]
                            and 0 < p.area < np.inf and 0 < p.fwhm < np.inf))
    return result


def audit(root, final=False):
    """Count basic input issues before any sorting, interpolation or other preprocessing."""
    from collections import Counter
    counts = Counter()
    with ZipFile(root / "opxrd.zip") as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or name.startswith("HKUST/HKUST-A/") != final:
                continue
            data = json.loads(archive.read(name))
            x, y = (np.array(data[k], float) for k in ("two_theta_values", "intensities"))
            if len(x) < 12 or x.shape != y.shape or not np.isfinite(x+y).all():
                status = "invalid"
            elif np.any(np.diff(x) <= 0):
                status = "axis"
            elif np.ptp(y) == 0:
                status = "flat"
            else:
                status = "ok"
            counts[name.split("/")[0]+"/"+status] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--cnrs", type=int, default=32)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.external, args.final)))
        return
    for i, sample in enumerate(scans(args.external, args.final, args.cnrs)):
        if i % args.parts != args.part:
            continue
        try:
            row = check(*sample)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            row = dict(sample=sample[0], error=str(error))
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
