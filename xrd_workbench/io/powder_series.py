"""One series references ordinary profile records, without duplicating their curves."""
import json
from uuid import uuid4

from .powder_result import KIND, fingerprint, record, profile_statistics

SERIES = "xrd.powder_series"


def snapshots(state, run, prepared):
    records = []
    for i, (row, fit, entry) in enumerate(zip(state.patterns, run.fits, prepared, strict=True)):
        item, title, sources, recipe = entry
        recipe = dict(recipe, series_mode=run.mode, automatic=state.series_options.get("auto", True))
        if run.mode == "sequential":
            recipe["initial"] = {**recipe["initial"], **run.statistics["carried"][i]}
        records.append(record(fit, item.x, item.y, measurement=(row.scan_uid, title),
                              phases=sources, lines=item.lines, config=recipe))
    result = dict(kind=SERIES, version=1, id=uuid4().hex,
                  name=f'{run.mode} · {len(records)} · Rwp {run.statistics["rwp"]:.3%}',
                  references=[dict(role=f"scan{i}", uid=uid) for i, uid in enumerate(state.scans)]
                  + [dict(role=f"p{i}", uid=uid) for i, uid in enumerate(state.phase_uids)],
                  data=dict(mode=run.mode, ids=[r["id"] for r in records], statistics=run.statistics))
    return records, json.loads(json.dumps(result, allow_nan=False))


def read_series(state, documents, lines, history):
    by_id = {r["id"]: r for r in history}
    group = by_id.get(state.series_options.get("result"))
    if (not group or group["kind"] != SERIES or group["version"] != 1
            or [r["uid"] for r in group["references"]] != state.scans+state.phase_uids):
        return None
    profiles = []
    for row, key in zip(state.patterns, group["data"]["ids"], strict=True):
        result = by_id[key]
        scan = documents[row.scan_uid].payload
        phases = [documents[uid].payload for uid in row.phase_uids]
        if (result["kind"] != KIND or result["version"] != 1
                or [r["uid"] for r in result["references"]] != [row.scan_uid, *row.phase_uids]
                or result["data"]["fingerprint"] != fingerprint(
                    scan.x*row.x_scale+row.x_shift, scan.y, phases, lines)):
            return None
        profiles.append(profile_statistics(result["data"], group["data"]["statistics"]))
    return group["data"], profiles
