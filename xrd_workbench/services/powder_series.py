"""Simultaneous variable projection and ordered warm starts for powder scans."""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import least_squares

from .joint_fit import FitCancelled
from .powder_corrections import brindley, _paths
from .quantitative import hill_howard_fractions
from .whole_pattern import _linear, _stats, automatic_plan, automatic_refine, refine


def global_key(ids, name):
    head, sep, tail = name.partition(".")
    if sep and head.startswith("p") and head[1:].isdigit():
        return f"p{ids[int(head[1:])]}.{tail}"
    return name


@dataclass
class Pattern:
    x: np.ndarray
    y: np.ndarray
    phases: list
    lines: tuple
    phase_ids: tuple[int, ...]
    options: dict = field(default_factory=dict)

    def key(self, name):
        return global_key(self.phase_ids, name)

    def selections(self, auto):
        if not auto:
            return tuple(self.options.get("vary", ()))
        opts = {k: v for k,v in self.options.items()
                if k in ("vary", "links", "profile_mode", "mode", "initial", "instrument")}
        return automatic_plan(self.phases, **opts)[-1][1]


@dataclass
class SeriesResult:
    mode: str
    fits: list
    statistics: dict


def _check(cancel):
    if cancel and cancel():
        raise FitCancelled()


def _sequential(items, auto, cancel, progress):
    fits, seeds = [], []
    previous = {}
    for i, item in enumerate(items):
        _check(cancel)
        opts = dict(item.options)
        start = dict(opts.get("initial") or {})
        carried = {}
        for key in item.selections(auto):
            name = item.key(key)
            if name in previous:
                lo, hi = (opts.get("bounds") or {}).get(key, (-np.inf, np.inf))
                carried[key] = float(np.clip(previous[name], lo, hi))
        start.update(carried)
        if progress:
            progress(i+1, len(items))
        method = automatic_refine if auto else refine
        try:
            fit = method(item.x, item.y, item.phases, item.lines,
                         **{**opts, "initial": start, "cancel": cancel})
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"#{i+1} — {exc}") from exc
        if not fit.converged or "rank_deficient" in fit.warnings or not fit.fractions:
            raise ValueError(f"#{i+1} — {fit.message} ({', '.join(fit.warnings)})")
        chosen = next((h["vary"] for h in reversed(fit.history) if h["accepted"]),
                      opts.get("vary", ()))
        previous = {item.key(k): fit.parameters[k] for k in chosen}
        fits.append(fit)
        seeds.append(carried)
    num = sum(f.gof**2*f.dof for f in fits)
    den = sum(f.dof/f.rexp**2 for f in fits)
    dof = sum(f.dof for f in fits)
    return SeriesResult("sequential", fits, dict(rwp=math.sqrt(num/den), gof=math.sqrt(num/dof),
                                                dof=dof, carried=seeds))


def _ratio(weights, cells, absorption):
    """S_i = K_scan w_i tau_i / (ZM_i V_i), including optional particle contrast."""
    if not all(c.usable for c in cells):
        raise ValueError("Shared composition needs valid cell contents")
    raw = weights.copy()
    if absorption is not None:
        mu, diameter = absorption
        v = weights/np.array([c.mass/c.volume for c in cells])
        contrast = (mu-mu @ v/v.sum())*diameter*1.e-4
        if np.any(np.abs(contrast) >= 1):
            raise ValueError("Brindley contrast outside the model")
        path, volume = _paths()
        raw *= np.exp(-.5*contrast[:, None]*path) @ volume
    return raw/np.array([c.mass*c.volume for c in cells])


def _fraction(values, block, scales):
    cells = [m.mass(m.local(values)) for m in block.models]
    raw = hill_howard_fractions(scales.tolist(), cells).fractions
    if not raw:
        raise ValueError("Unresolved composition")
    if block.absorption is not None:
        return brindley(raw, [c.mass/c.volume for c in cells], *block.absorption).fractions
    return raw


class _Part:
    def __init__(self, item, auto, cancel):
        self.item = item
        self.vary = item.selections(auto)
        opts = {**item.options, "vary": self.vary, "cancel": cancel}
        self.block = refine(item.x, item.y, item.phases, item.lines, _prepare=True, **opts)
        self.n = int(self.block.use.sum())
        self.length = self.n + len(opts.get("restraints", ()))
        self.cancel = cancel
        self.indices = []

    def evaluate(self, vector, weights=None, fixed=None):
        b = self.block
        values = b.decode(vector[self.indices])
        design = b.matrices(values)[0][b.use]
        ratio = None
        if weights is not None:
            cells = [m.mass(m.local(values)) for m in b.models]
            ratio = _ratio(weights, cells, b.absorption)
            design = (design @ ratio)[:, None]
        if fixed is None:
            a, coefs, _ = _linear(design, b.bg, b.net, b.weights, "rietveld", 1, self.cancel)
            fixed = np.r_[a, coefs]
        k = design.shape[1]
        scales = fixed[:k] if ratio is None else ratio*fixed[0]
        residue = b.weights*(b.net-design @ fixed[:k]-b.bg @ fixed[k:])
        return np.r_[residue, b.penalties(values)], fixed, values, scales, ratio, design


def _variables(parts, shared, common):
    names, start, lower, upper = [], [], [], []
    lookup = {}
    for i, part in enumerate(parts):
        for k, v in zip(part.vary, part.block.x0):
            key = part.item.key(k)
            name = ("*." if key in shared else f"#{i+1}.")+key
            lo, hi = part.block.limits[k]
            if name not in lookup:
                lookup[name] = len(start)
                names.append(name)
                start.append(v)
                lower.append(lo)
                upper.append(hi)
            j = lookup[name]
            lower[j], upper[j] = max(lo, lower[j]), min(hi, upper[j])
            if lower[j] >= upper[j]:
                raise ValueError("No common interval for "+key)
            part.indices.append(j)
    # Anchor the log-ratios at the last phase, with an overall scale per scan.
    split = len(names)
    if common:
        ids = parts[0].item.phase_ids
        for pid in ids[:-1]:
            names.append(f"ln(w{pid}/w{ids[-1]})")
            lower.append(-25.)
            upper.append(25.)
            start.append(0.)
    return names, np.clip(start, lower, upper), np.array([lower, upper]), split


def _global_fit(parts, shared, common, cancel, progress, max_nfev):
    names, start, limits, split = _variables(parts, shared, common)
    reference = parts[0].item.phase_ids
    orders = [[reference.index(pid) for pid in p.item.phase_ids] if common else [] for p in parts]
    calls = 0

    def evaluate(z, fixed=None):
        _check(cancel)
        logits = np.r_[z[split:], 0.]
        e = np.exp(logits-logits.max())
        weights = e/e.sum()
        return [p.evaluate(z, weights[order] if common else None,
                           None if fixed is None else fixed[i])
                for i, (p, order) in enumerate(zip(parts, orders))]

    def objective(z):
        nonlocal calls
        calls += 1
        if progress and (calls == 1 or calls % 5 == 0):
            progress(calls, 0)
        try:
            return np.concatenate([r[0] for r in evaluate(z)])
        except (ValueError, ArithmeticError):
            return np.full(sum(p.length for p in parts), 1.e15)

    seed = evaluate(start)
    size = len(names)+sum(len(s[1]) for s in seed)
    n = sum(p.n for p in parts)
    if n <= size or size*sum(p.length+len(p.block.limits) for p in parts) > 25_000_000:
        raise ValueError("Too many series variables for the observations or work array")
    active = []
    z = start
    if len(start):
        opt = least_squares(objective, start, bounds=limits, x_scale="jac",
                            ftol=1.e-8, xtol=1.e-9, max_nfev=max_nfev)
        if not opt.success:
            raise ValueError(opt.message)
        z = opt.x
        active = [k for k, flag in zip(names, opt.active_mask) if flag]
    rows = evaluate(z)
    fixed = [row[1] for row in rows]
    if any(not np.any(r[3] > 0) for r in rows):
        raise ValueError("No positive intensity for a pattern")
    # Include the linear coefficients in the full covariance matrix.
    jac = np.zeros((sum(p.length for p in parts), size))
    cursor = 0
    fits = []
    chi = 0.
    for i, (p, row) in enumerate(zip(parts, rows)):
        _check(cancel)
        residual, coeff, values, scales, ratio, design = row
        b, item = p.block, p.item
        chi += float(residual[:p.n] @ residual[:p.n])
        j = len(names)
        keys = (["K"] if common else [f"p{pid}.scale" for pid in item.phase_ids])
        keys += [f"bg{k}" for k in range(b.bg.shape[1])]
        names.extend(f"#{i+1}."+k for k in keys)
        jac[cursor:cursor+p.n, j:j+len(coeff)] = -b.weights[:, None]*np.column_stack((design, b.bg))
        cursor += p.length
        opts = {**item.options, "initial": values, "vary": (), "cancel": cancel}
        fit = refine(item.x, item.y, item.phases, item.lines, _scale_ratio=ratio, **opts)
        if not np.allclose(fit.amplitudes, scales, rtol=1e-8, atol=1e-12):
            raise ValueError("Inconsistent reconstructed series scales")
        if "rank_deficient" in fit.warnings and not common:
            raise ValueError(f"Rank deficient linear model in #{i+1}")
        if not fit.fractions:
            raise ValueError(f"#{i+1} — unresolved composition")
        active.extend(f"#{i+1}."+item.key(k) for k in fit.bound_names+b.constrained(values))
        fits.append(fit)

    def output(data):
        derived = [np.r_[list(values.values()), scales, coeff[design.shape[1]:],
                         _fraction(values, p.block, scales)]
                   for p, (_, coeff, values, scales, _, design) in zip(parts, data)]
        return np.concatenate([*(row[0] for row in data), *derived])

    base = output(rows)
    grad = np.zeros((len(base)-len(jac), size))
    # Differentiate physical parameters and phase fractions through all links.
    noise = 64*np.finfo(float).eps*math.sqrt(sum(
        np.linalg.norm(p.block.weights*(r[-1] @ r[1][:r[-1].shape[1]]))**2 for p,r in zip(parts,rows)))
    for j in range(len(z)):
        step = min(1e-6*max(.01, abs(z[j])), (limits[1,j]-limits[0,j])/5)
        slopes = []
        for sign in (-1, 1):
            probe = z.copy()
            probe[j] += sign*step
            if limits[0,j] <= probe[j] <= limits[1,j]:
                try:
                    slopes.append((output(evaluate(probe, fixed))-base)/(sign*step))
                except (ValueError, ArithmeticError):
                    continue
        if slopes:
            derivative = np.mean(slopes, axis=0)
            jac[:, j], grad[:, j] = derivative[:len(jac)], derivative[len(jac):]
            if np.linalg.norm(jac[:,j])*step <= noise:
                jac[:,j] = 0.
    j = len(z)
    offset = 0
    for i, (p, row) in enumerate(zip(parts, rows)):
        _, coeff, values, scales, ratio, design = row
        k = design.shape[1]
        offset += len(values)
        grad[offset:offset+len(scales), j:j+k] = np.eye(k) if ratio is None else ratio[:, None]
        offset += len(scales)
        width = len(coeff)-k
        grad[offset:offset+width, j+k:j+len(coeff)] = np.eye(width)
        offset += width
        if not common:
            for a, scale in enumerate(scales):
                h = 1.e-6*max(scale, 1.e-12)
                trial = scales.copy()
                trial[a] += h
                grad[offset:offset+k, j+a] = (np.array(_fraction(values, p.block, trial))-fits[i].fractions)/h
        offset += len(scales)
        j += len(coeff)
    dof = n-size
    rank, cov, corr, condition = _stats(jac, chi, dof)
    if rank != size:
        raise ValueError(f"Rank deficient series ({rank}/{size})")
    active = list(dict.fromkeys(active))
    if active:
        cov = corr = None
    pairs = [] if corr is None else [(names[i], names[j], float(corr[i,j]))
             for i, j in zip(*np.where(np.abs(np.triu(corr, 1)) > .98))]
    stats = dict(names=names, rank=rank, dof=dof, gof=math.sqrt(chi/dof), condition=condition,
                 rwp=math.sqrt(chi/sum(p.block.denominator**2 for p in parts)),
                 rexp=math.sqrt(dof/sum(p.block.denominator**2 for p in parts)),
                 at_bounds=active, correlated=pairs, evaluations=calls, common_fractions=common,
                 shared=sorted(shared), initial=dict(zip(names, start.tolist())),
                 values=np.concatenate([z,*fixed]).tolist(),
                 esd={} if cov is None else dict(zip(names, np.sqrt(np.maximum(0., cov.diagonal())).tolist())))
    if cov is not None and size <= 256:
        stats.update(covariance=cov.tolist(), correlation=corr.tolist())
    offset = 0
    for index, (p, fit, row) in enumerate(zip(parts, fits, rows)):
        _, coeff, values, scale, _, design = row
        end = offset+len(values)+len(scale)+len(coeff)-design.shape[1]
        fit.names = fit.names+tuple(p.vary)
        fit.covariance = fit.correlation = fit.fraction_esd = None
        fit.linked_esd = {}
        fit.correlated = ()
        fit.evaluations = calls
        fit.message = "Joint fit"
        # Only Rp and Rwp are scan statistics. Independent variable count,
        # active limits, goodness of fit and conditioning refer to the joint
        # solution. The fixed-parameter replay is not a second fit.
        fit.rank, fit.dof, fit.condition = rank, dof, condition
        fit.gof, fit.rexp = stats["gof"], stats["rexp"]
        fit.bound_names = tuple(active)
        warnings = [k for k in fit.warnings if k not in
                    ("rank_deficient", "ill_conditioned", "high_correlation", "at_bound")]
        if active:
            warnings.append("at_bound")
        if condition is not None and condition > 1e5:
            warnings.append("ill_conditioned")
        if pairs:
            warnings.append("high_correlation")
        fit.warnings = tuple(warnings)
        fit.diagnostics["joint"] = dict(rank=rank, variables=size, dof=dof, gof=stats["gof"],
            rwp=stats["rwp"], rexp=stats["rexp"], condition=condition, at_bounds=active,
            scan=index+1, phase_ids=list(p.item.phase_ids),
            initial={k: float(start[j]) for k,j in zip(p.vary,p.indices)},
            bounds={k: limits[:, j].tolist() for k,j in zip(p.vary,p.indices)},
            shared=stats["shared"], common_fractions=common,
            strongest=sorted(pairs, key=lambda pair: -abs(pair[2]))[:10])
        if cov is not None:
            ids = [*range(offset+len(values), end), *(offset+list(values).index(k) for k in p.vary)]
            mat = grad[ids]
            fit.covariance = mat @ cov @ mat.T
            sd = np.sqrt(np.maximum(0., fit.covariance.diagonal()))
            den = np.outer(sd,sd)
            fit.correlation = np.divide(fit.covariance, den, out=np.zeros_like(den), where=den>0)
            fit.correlated = tuple((fit.names[i], fit.names[j], float(fit.correlation[i,j]))
                for i,j in zip(*np.where(np.abs(np.triu(fit.correlation, 1)) > .98)))
            g = grad[end:end+len(scale)]
            fit.fraction_esd = tuple(np.sqrt(np.maximum(0., (g @ cov @ g.T).diagonal())))
            for link in p.item.options.get("links", ()):
                g = grad[offset+list(values).index(link.target)]
                if np.any(g):
                    fit.linked_esd[link.target] = math.sqrt(max(0., g @ cov @ g))
        offset = end+len(scale)
    return SeriesResult("joint", fits, stats)


def refine_series(items, *, mode="joint", shared=(), common_fractions=False, auto=False,
                  cancel=None, progress=None, max_nfev=None):
    """Use pN keys in series order. The order of phases may differ by scan."""
    items = list(items)
    if len(items) < 2 or mode not in ("joint", "sequential"):
        raise ValueError("Choose at least two measurements and a series mode")
    for item in items:
        if (len(set(item.phase_ids)) != len(item.phases) or len(item.phase_ids) != len(item.phases)
                or not item.phases or item.options.get("mode", "rietveld") != "rietveld"):
            raise ValueError("Each scan needs a unique set of structural Rietveld phases")
    _check(cancel)
    if mode == "sequential":
        if shared or common_fractions:
            raise ValueError("Sequential fits cannot impose shared variables")
        return _sequential(items, auto, cancel, progress)
    if common_fractions and any(set(p.phase_ids) != set(items[0].phase_ids) for p in items):
        raise ValueError("Shared composition requires identical phase sets")
    parts = [_Part(item, auto, cancel) for item in items]
    for name in shared:
        included = [p for p in parts if name in {p.item.key(k) for k in p.block.limits}]
        if len(included) < 2 or any(name not in {p.item.key(k) for k in p.vary} for p in included):
            raise ValueError("Shared parameter must be free in each applicable scan — "+name)
    budget = max_nfev or min(item.options.get("max_nfev", 100) for item in items)
    return _global_fit(parts, set(shared), common_fractions, cancel, progress, budget)
