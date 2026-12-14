"""Portable, ordered refinement inputs. No Qt objects, worker or raw measurement."""
from dataclasses import dataclass, field
import math
from .background import BackgroundAnchors, FittedBackground


@dataclass
class RietveldState:
    scan_uid: str | None = None
    phase_uids: list[str] = field(default_factory=list)
    x_scale: float = 1.
    x_shift: float = 0.
    background: BackgroundAnchors | FittedBackground | None = None
    peaks: list[tuple[float, float]] = field(default_factory=list)
    draft: dict = field(default_factory=dict)
    last_result: str | None = None

    patterns: list["RietveldState"] = field(default_factory=list)
    series_options: dict = field(default_factory=dict)

    def reset_model(self):
        self.draft.clear()
        self.last_result = None

    def clear_scan(self):
        self.scan_uid = None
        self.x_scale, self.x_shift = 1., 0.
        self.background = None
        self.peaks.clear()
        self.reset_model()

    @property
    def scans(self):
        if self.patterns:
            return [r.scan_uid for r in self.patterns]
        return [self.scan_uid] if self.scan_uid else []

    def invalidate_series(self):
        self.series_options.pop("result", None)

    def add_scan(self, uid):
        if uid in self.scans:
            return
        if not self.scan_uid:
            self.scan_uid = uid
            return
        if not self.patterns:
            first = RietveldState(self.scan_uid, self.phase_uids.copy(), self.x_scale,
                                  self.x_shift, self.background, self.peaks.copy(),
                                  self.draft, self.last_result)
            self.draft = {}
            self.clear_scan()
            self.patterns = [first]
            self.scan_uid = first.scan_uid
        self.patterns.append(RietveldState(uid, self.phase_uids.copy()))
        self.invalidate_series()

    def sync_document(self, document):
        uid = document.uid
        if document.kind == 'scan':
            if self.patterns:
                for row in self.patterns:
                    if row.scan_uid == uid:
                        row.sync_document(document)
                self.invalidate_series()
            else:
                self.clear_scan()
                self.scan_uid = uid
        elif document.kind in ('cif', 'cell_phase'):
            new = uid not in self.phase_uids
            if new:
                self.phase_uids.append(uid)
            for row in self.patterns:
                if new or uid in row.phase_uids:
                    row.sync_document(document)
            self.reset_model()
            self.invalidate_series()

    def remove(self, uid, *, assigned=None):
        """Keep the surviving scan's actual model when leaving series mode."""
        if self.patterns and uid in self.scans:
            self.patterns = [r for r in self.patterns if r.scan_uid != uid]
            self.series_options.get("axis", {}).pop(uid, None)
            self.invalidate_series()
            self.scan_uid = self.patterns[0].scan_uid
            if len(self.patterns) == 1:
                last = self.patterns[0]
                if assigned is not None:
                    assigned.difference_update(set(self.phase_uids) - set(last.phase_uids))
                vars(self).update(vars(last))
        elif self.scan_uid == uid:
            self.clear_scan()
        if uid in self.phase_uids:
            self.phase_uids.remove(uid)
            for row in self.patterns:
                row.remove(uid)
            self.reset_model()
            self.series_options.pop("shared", None)
            self.invalidate_series()

    def __post_init__(self):
        if not isinstance(self.patterns, list) or not isinstance(self.series_options, dict):
            raise ValueError("Invalid series")
        if self.patterns:
            if (len(self.patterns) < 2 or any(type(r) is not RietveldState or r.patterns
                    or r.series_options or not r.scan_uid or not set(r.phase_uids) <= set(self.phase_uids)
                    for r in self.patterns) or self.scan_uid != self.patterns[0].scan_uid
                    or len(set(self.scans)) != len(self.scans)):
                raise ValueError("Invalid series inputs")
            d = self.series_options
            if (d.get("mode", "joint") not in ("joint", "sequential")
                    or any(type(d.get(k, False)) is not bool for k in ("common", "auto"))
                    or not isinstance(d.get("shared", []), list)
                    or not all(isinstance(k, str) for k in d.get("shared", []))
                    or not isinstance(d.get("axis", {}), dict)
                    or not all(k in self.scans and isinstance(v, str) for k,v in d.get("axis", {}).items())
                    or not all(isinstance(d.get(k, ""), str) for k in ("label", "result", "metric"))):
                raise ValueError("Invalid series controls")
        elif self.series_options:
            raise ValueError("Unexpected series controls")
        if (not isinstance(self.phase_uids, list) or not all(isinstance(s, str) for s in self.phase_uids)
                or len(set(self.phase_uids)) != len(self.phase_uids)
                or (self.scan_uid is not None and not isinstance(self.scan_uid, str))
                or not math.isfinite(self.x_scale) or self.x_scale <= 0 or not math.isfinite(self.x_shift)
                or not isinstance(self.background, (type(None), BackgroundAnchors, FittedBackground))
                or not isinstance(self.peaks, list)
                or not all(math.isfinite(x) and math.isfinite(w) and w > 0 for x, w in self.peaks)
                or not isinstance(self.draft, dict)
                or self.last_result is not None and not isinstance(self.last_result, str)):
            raise ValueError("Invalid refinement state")
        if self.draft:
            d = self.draft
            if (d.get("mode") not in ("rietveld", "pawley", "le_bail")
                    or d.get("profile_mode", "free") not in ("free", "calibrate", "fixed")
                    or ("adp" in d and (not isinstance(d["adp"], list)
                        or len(d["adp"]) != len(self.phase_uids)
                        or any(mode not in ("cif", "B", "U", "tensor") for mode in d["adp"])))
                    or type(d.get("stability", False)) is not bool
                    or type(d.get("equal_fcj", False)) is not bool
                    or not isinstance(d.get("stephens", []), list)
                    or any(type(i) is not int or not 0 <= i < len(self.phase_uids)
                           for i in d.get("stephens", []))
                    or not isinstance(d.get("parameters"), dict)
                    or not isinstance(d.get("phases"), list)
                    or len(d["phases"]) != len(self.phase_uids)
                    or not all(isinstance(row, list) and len(row) == n and all(isinstance(v, str) for v in row)
                               for rows, n in [(d["phases"], 5), (d["parameters"].values(), 4)]
                               for row in rows)
                    or not all(isinstance(d.get(k), str) for k in ("mono", "exclude", "extra", "slit"))
                    or type(d.get("hint")) is not bool
                    or type(d.get("degree")) is not int or not 0 <= d["degree"] <= 30
                    or type(d.get("budget")) is not int or not 1 <= d["budget"] <= 2000):
                raise ValueError("Invalid refinement controls")
