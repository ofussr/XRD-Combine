"""Diagnostic fits never replace the requested solution. See POWDER_REFINEMENT.md."""
from __future__ import annotations

import numpy as np

from .joint_fit import FitCancelled


def residual_statistics(x, used, residual, weights, rwp):
    """Use only adjacent observations inside continuous measured intervals."""
    ids = np.flatnonzero(used)
    steps = np.diff(x)
    adjacent = (np.diff(ids) == 1) & (steps[ids[:-1]] <= 3*np.median(steps))
    summary = dict(pairs=int(adjacent.sum()), dw=None, lag1=None, structured=False)
    if not adjacent.any() or rwp < 1e-10:
        return summary
    weighted = residual[used]*weights
    a, b = weighted[:-1][adjacent], weighted[1:][adjacent]
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if den > 0:
        rho = float(np.clip((a @ b)/den, -1., 1.))
        summary.update(lag1=rho, structured=bool(summary["pairs"] >= 30 and abs(rho) >= .5))
    # A segmented version of d. Never difference across a missing interval.
    present = np.r_[False, adjacent] | np.r_[adjacent, False]
    power = weighted[present] @ weighted[present]
    if power > 0:
        summary["dw"] = float(np.sum((a-b)**2)/power)
    return summary


def _start(original, keys, specs, bounds, sign):
    """Small deterministic perturbations in physical units. Never change fixed entries."""
    alt = original.copy()
    for name in keys:
        v = original[name]
        lo, hi = bounds.get(name, (specs[name].low, specs[name].high))
        suffix = name.split(".")[-1]
        if name in ("zero", "displacement"):
            delta = .025
        elif suffix in ("a", "b", "c"):
            delta = .00045*v
        elif suffix in ("alpha", "beta", "gamma"):
            delta = .025
        elif suffix in ("x", "y", "z"):
            delta = .002
        elif suffix == "occ":
            delta = .015
        else:
            delta = .15*max(abs(v), min(.001, (hi-lo)*.01))
        alt[name] = float(np.clip(v+sign*min(delta, .15*(hi-lo)), lo, hi))
    return alt


def _control_mask(x, used):
    # Repeated angular windows. Short scans still get up to twenty blocks.
    observed = x[used]
    width = min(1., (observed[-1]-observed[0])/20)
    block = np.minimum(np.floor((x-observed[0])/width), np.ceil((observed[-1]-observed[0])/width)-1)
    return used & (block % 5 == 4)


def _windows(x, mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return [(float(x[i]), float(x[j-1])) for i, j in zip(np.flatnonzero(changes == 1),
                                                         np.flatnonzero(changes == -1))]


def _accept(result):
    return result.converged and "rank_deficient" not in result.warnings and result.fractions is not None


def _score(result, y, mask, sigma):
    w = 1/np.maximum(y[mask], 1.) if sigma is None else 1/np.asarray(sigma)[mask]**2
    return float(np.sqrt(np.sum(w*result.residual[mask]**2)/np.sum(w*y[mask]**2)))


def check_stability(result, x, y, phases, lines, *, on_check=None, **options):
    """Repeat the accepted model from two other starts and check a simpler model.

    Inputs are the original fit options. For a staged fit the penultimate
    accepted group defines the simpler model. No reference mass is accepted.
    """
    from .whole_pattern import Instrument, parameters, refine

    x, y = np.asarray(x, float), np.asarray(y, float)
    if result.mode != "rietveld" or not _accept(result):
        return dict(skipped="no_solution")
    history = [h for h in result.history if h.get("accepted")]
    chosen = tuple(history[-1]["vary"] if history else options.get("vary", ()))
    if not chosen:
        return dict(skipped="linear_only")
    earlier = tuple(history[-2]["vary"] if len(history) > 1 else ())
    specs = parameters(phases, options.get("instrument", Instrument()))
    original = {k: v.value for k, v in specs.items()}
    original.update(options.get("initial") or {})
    bounds = options.get("bounds") or {}
    opts = {k: v for k, v in options.items() if k not in ("initial", "vary", "on_stage")}
    rows = []
    report = dict(variables=list(chosen), simpler=list(earlier), restarts=rows,
                  objective=float(result.objective), spread=None, control={}, flags=[])
    flags = report["flags"]

    def solve(index, start, keys, **updates):
        if opts.get("cancel") and opts["cancel"]():
            raise FitCancelled()
        if on_check:
            on_check(index, 4)
        return refine(x, y, phases, lines, vary=keys, initial=start, **{**opts, **updates})

    trials = [result]
    for i, sign in enumerate((-1, 1), 1):
        alt = _start(original, chosen, specs, bounds, sign)
        if all(original[k] == alt[k] for k in chosen):
            # All free parameters start on the same side of their intervals.
            # Use two distinct inward starts, even for one occupancy at unity.
            inward = _start(original, chosen, specs, bounds, -sign)
            for k in chosen:
                alt[k] = .5*(original[k]+inward[k])
        row = dict(initial={k: alt[k] for k in chosen}, ok=False)
        rows.append(row)
        if (all(original[k] == alt[k] for k in chosen)
                or any(previous["initial"] == row["initial"] for previous in rows[:-1])):
            row["reason"] = "unchanged"
            continue
        try:
            trial = solve(i, alt, chosen)
        except FitCancelled:
            raise
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["reason"] = str(exc)
            continue
        row.update(ok=_accept(trial), rwp=float(trial.rwp), objective=float(trial.objective),
                   warnings=trial.warnings,
                   at_bounds=trial.bound_names, fractions=trial.fractions,
                   values={k: trial.parameters[k] for k in chosen})
        if row["ok"]:
            trials.append(trial)
    if len(trials) != 3:
        flags.append("incomplete_restarts")
    if len(trials) > 1:
        spread = np.ptp([r.fractions for r in trials], axis=0)
        report["spread"] = spread.tolist()
        if np.max(spread) > .01:
            flags.append("unstable_fractions")
        if min(t.objective for t in trials) < result.objective*.99-1e-10:
            flags.append("lower_objective")
    control = report["control"]
    if opts.get("background_hint") is not None:
        control["skipped"] = "external_background"
        return report
    hold = _control_mask(x, result.used)
    if hold.sum() < 10 or np.count_nonzero(result.used & ~hold) <= len(result.names) or not np.any(y[hold] > 0):
        control["skipped"] = "too_short"
        return report
    windows = _windows(x, hold)
    excluded = [*opts.get("excluded", ()), *windows]
    control.update(intervals=windows, points=int(hold.sum()))
    start = original
    for j, (role, keys) in enumerate((("simple", earlier), ("full", chosen)), 3):
        try:
            trial = solve(j, start, keys, excluded=excluded)
        except FitCancelled:
            raise
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            control[role] = dict(ok=False, reason=str(exc))
            flags.append("control_failed")
            return report
        row = dict(ok=_accept(trial), train=float(trial.rwp), warnings=trial.warnings,
                   at_bounds=trial.bound_names, fractions=trial.fractions)
        control[role] = row
        if not row["ok"]:
            flags.append("control_failed")
            return report
        row["held"] = _score(trial, y, hold, opts.get("sigma"))
        start = trial.parameters
    simple, full = control["simple"], control["full"]
    if full["train"] < simple["train"]-1e-10 and full["held"] > simple["held"]+1e-10:
        flags.append("control_worse")
    return report
