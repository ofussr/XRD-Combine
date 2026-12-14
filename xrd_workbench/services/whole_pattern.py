"""Weighted whole-pattern least squares, Pawley, Le Bail and Rietveld.

Only numerical arrays and project models cross the API. No executable expressions,
third-party refinement engines, network requests or files are involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, nnls

from ..io.reflections import read_scattering_factors, scattering_factor_path
from ..models.crystal import direct_basis
from ..models.radiation import validate_radiation_lines
from ..models.structure_factors import dispersion_for
from ..models.displacement import factors as adp_factors
from .joint_fit import FitCancelled
from .powder_diagnostics import residual_statistics
from .powder_corrections import Absorption, Footprint, absorption_inputs, brindley
from .powder_model import Instrument, Phase, PhaseModel, instrument_parameters
from .quantitative import hill_howard_fractions


@dataclass(frozen=True)
class Link:
    """target = offset + multiplier * sum(sources). Links are applied in order."""
    target: str
    source: str
    multiplier: float = 1.
    offset: float = 0.
    others: tuple[str, ...] = ()

    @property
    def sources(self):
        return (self.source, *self.others)

    def evaluate(self, values):
        return self.offset + self.multiplier*sum(values[k] for k in self.sources)


@dataclass(frozen=True)
class Restraint:
    """A linear combination of parameters with an independent standard deviation."""
    terms: dict[str, float]
    target: float
    sigma: float

    def residual(self, params, models):
        return (sum(c * params[k] for k, c in self.terms.items()) - self.target)/self.sigma


@dataclass(frozen=True)
class Geometry:
    """Two or three expanded-atom indices and fixed cell translations, Å or degrees."""
    phase: int
    atoms: tuple[int, ...]
    shifts: tuple[tuple[int, int, int], ...]
    target: float
    sigma: float

    def residual(self, params, models):
        if not isinstance(self.phase, int) or not 0 <= self.phase < len(models):
            raise ValueError("Invalid phase in geometry restraint")
        model = models[self.phase]
        values = model.local(params)
        translations = np.asarray(self.shifts)
        if (not model.structural or len(self.atoms) not in (2, 3)
                or translations.shape != (len(self.atoms), 3) or translations.dtype.kind not in "iu"):
            raise ValueError("Invalid distance or angle restraint")
        atoms = model.atoms(values)
        if any(not isinstance(i, int) or not 0 <= i < len(atoms) for i in self.atoms):
            raise ValueError("Invalid atom in geometry restraint")
        coords = np.array([atoms[i].fractional for i in self.atoms]) + np.asarray(self.shifts)
        xyz = coords @ direct_basis(*model.cell(values)).T
        a = xyz[0]-xyz[1]
        if len(xyz) == 2:
            if self.target <= 0 or np.linalg.norm(a) < 1e-10:
                raise ValueError("Invalid distance restraint")
            value = np.linalg.norm(a)
        else:
            b = xyz[2]-xyz[1]
            if not 0 < self.target <= 180 or min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-10:
                raise ValueError("Undefined angle in geometry restraint")
            value = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
        return (value-self.target)/self.sigma


@dataclass
class Result:
    mode: str
    converged: bool
    message: str
    evaluations: int
    parameters: dict[str, float]
    cells: tuple
    atoms: tuple
    scale_names: tuple[str, ...]
    amplitudes: np.ndarray
    background_coefficients: np.ndarray
    fractions: tuple | None
    fraction_esd: tuple | None
    calculated: np.ndarray
    residual: np.ndarray
    background: np.ndarray
    phase_curves: tuple
    used: np.ndarray
    ticks: tuple
    rp: float
    rwp: float
    rexp: float | None
    gof: float | None
    dof: int
    rank: int
    names: tuple[str, ...]
    covariance: np.ndarray | None
    correlation: np.ndarray | None
    warnings: tuple[str, ...]
    bound_names: tuple[str, ...]
    history: list = field(default_factory=list)

    raw_fractions: tuple | None = None
    absorption: Absorption | None = None
    condition: float | None = None
    linked_esd: dict = field(default_factory=dict)
    correlated: tuple = ()
    objective: float = 0.
    diagnostics: dict = field(default_factory=dict)

    @property
    def esd(self):
        if self.covariance is None:
            return {}
        return {**dict(zip(self.names, np.sqrt(np.maximum(0, self.covariance.diagonal())))), **self.linked_esd}


@lru_cache(maxsize=1)
def _factors():
    return read_scattering_factors(scattering_factor_path())


def parameters(phases, instrument=Instrument(), mode="rietveld"):
    """Discover the actual independent parameters, including special positions."""
    return _catalog([PhaseModel(p, i, mode) for i, p in enumerate(phases)], instrument)


def _catalog(models, instrument):
    specs = instrument_parameters(instrument)
    for model in models:
        specs.update({model.prefix+k: v for k, v in model.params.items()})
    return specs


def _linear(design, background, y, w, method, iterations, cancel):
    """Eliminate signed Chebyshev coefficients before solving positive amplitudes."""
    a, b, obs = design*w[:, None], background*w[:, None], y*w
    norm = np.linalg.norm(a, axis=0)
    if np.any(norm == 0):
        raise ValueError("Unobserved phase or reflection in the selected range")
    a = a/norm
    q, r = np.linalg.qr(b, mode="reduced")
    rhs = q.T @ obs
    projection = q.T @ a
    clean = a - q @ projection
    reduced = obs - q @ rhs
    ok = True
    if method == "le_bail":
        # Equal initial structure factors. Each cycle apportions the net counts
        # by the current fractional contributions and integrates on the input grid.
        net = np.maximum(y - np.percentile(y, 10), 0.)
        scale = np.full(len(norm), net.sum()/max(design.sum(), 1e-30))
        weights = design.sum(axis=0)
        # Iterations involve repeated sparse products of the same sampled peaks.
        from scipy.sparse import csc_matrix
        design = csc_matrix(design)
        ok = False
        for _ in range(iterations):
            if cancel and cancel():
                raise FitCancelled()
            total = design @ scale
            baseline = background @ np.linalg.solve(r, rhs - projection @ (scale*norm))
            ratio = np.maximum(y - baseline, 0.) / np.maximum(total, 1e-100)
            new = scale * (design.T @ ratio)/weights
            if np.linalg.norm(design @ (new-scale)) <= 1e-7*max(1., np.linalg.norm(total)):
                scale, ok = new, True
                break
            scale = new
        solution = scale*norm
    else:
        solution = nnls(clean, reduced, maxiter=max(100, 5*len(norm)))[0]
    return solution/norm, np.linalg.solve(r, rhs-projection @ solution), ok


def _stats(jac, chisq, dof):
    # SVD on normalized columns so e.g. scales and cell lengths are comparable.
    norm = np.linalg.norm(jac, axis=0)
    _, s, vt = np.linalg.svd(jac/np.where(norm > 0, norm, 1.), full_matrices=False)
    # Do not interpret finite-difference noise as an independent direction.
    rank = int(np.sum(s > 1e-7*s[0]))
    condition = float(s[0]/s[-1]) if s[-1] > np.finfo(float).tiny else None
    if rank < jac.shape[1] or dof <= 0:
        return rank, None, None, condition
    inverse = (vt.T / s) / norm[:, None]
    cov = inverse @ inverse.T
    sigma = np.sqrt(np.diag(cov))
    return rank, cov*(chisq/dof), cov/np.outer(sigma, sigma), condition


def _validated_input(x, y, sigma, excluded):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 6 or not np.isfinite(x).all()
            or np.any(np.diff(x) <= 0) or x[0] < 0 or x[-1] >= 180):
        raise ValueError("Expected a strictly increasing 2theta axis and matching intensities")
    use = np.ones(len(x), bool)
    for lo, hi in excluded:
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Invalid excluded interval")
        use &= (x < lo) | (x > hi)
    if not np.isfinite(y[use]).all() or not np.any(y[use] > 0):
        raise ValueError("No valid positive signal")
    if sigma is None:
        sigma = np.sqrt(np.maximum(1., y))
    sigma = np.asarray(sigma, float)
    if sigma.shape != x.shape or not np.all(np.isfinite(sigma[use]) & (sigma[use] > 0)):
        raise ValueError("Invalid counting uncertainties")
    return x, y, use, 1/sigma[use]


# Sample displacement is not an instrument property. It can be varied on a
# specimen even when zero and the instrument line shape are locked.
PROFILE_KEYS = frozenset(vars(Instrument())) - {"displacement"}


def _is_stephens(key):
    return key.count(".") == 1 and ".S" in key and key[-3:].isdigit()


def _profile_rules(profile_mode, phases, start, vary, links):
    if profile_mode not in ("free", "calibrate", "fixed"):
        raise ValueError("Invalid instrument profile mode")
    affected = set(vary) | {c.target for c in links}
    if profile_mode == "fixed" and affected & PROFILE_KEYS:
        raise ValueError("The instrument profile is locked")
    if profile_mode == "calibrate":
        if len(phases) != 1 or affected - PROFILE_KEYS:
            raise ValueError("Calibration requires one standard with a fixed cell and structure")
        if (phases[0].size_nm is not None or phases[0].stephens or start["p0.strain"] != 0
                or start["displacement"] != 0):
            raise ValueError("Remove specimen broadening and displacement for calibration")
    axial = start["fcj_s"] or start["fcj_h"] or affected & {"fcj_s", "fcj_h"}
    if axial and ("asymmetry" in affected or start["asymmetry"] != 1.):
        raise ValueError("Choose FCJ or split asymmetry")
    if any(start[k] <= 0 for k in ("fcj_s", "fcj_h") if k in vary):
        raise ValueError("Start refined FCJ ratios above zero")


def broadening_conflicts(phases, vary, specs, lines, values, restraints=()):
    """Identify exact shared dependencies before interpreting a small singular value."""
    free = set(vary)
    for restraint in restraints:
        if isinstance(restraint, Restraint):
            free.difference_update(k for k, v in restraint.terms.items() if v)
    problems = []
    if {"fcj_h", "fcj_s"} <= free and np.isclose(values["fcj_h"], values["fcj_s"],
                                               rtol=1e-7, atol=1e-10):
        problems.append("axial_ratios_degenerate")
    if "X" in free and all(f"p{i}.size_nm" in free for i in range(len(phases))):
        problems.append("size_x_degenerate" if len({w for _, w, _ in lines}) == 1
                        else "size_x_coupled")
    if "Y" in free and all(f"p{i}.strain" in free for i in range(len(phases))):
        problems.append("strain_y_degenerate")
    if ("U" in free and all(p.stephens for p in phases)
            and all(k in free for k in specs if _is_stephens(k))):
        problems.append("stephens_u_degenerate")
    return problems


@dataclass
class _PatternBlock:
    """Compiled forward model shared with the series solver."""
    x0: np.ndarray
    limits: dict
    decode: object
    matrices: object
    penalties: object
    models: list
    use: np.ndarray
    bg: np.ndarray
    net: np.ndarray
    weights: np.ndarray
    denominator: float
    absorption: object
    constrained: object


def refine(x, y, phases, lines, *, instrument=Instrument(), mode="rietveld", profile_mode="free",
           vary=(), initial=None, bounds=None, links=(), restraints=(),
           background_degree=5, sigma=None, excluded=(), monochromator=None,
           footprint: Footprint | None = None, background_hint=None,
           max_nfev=100, extraction_cycles=2000, margin=8., cancel=None, progress=None,
           _prepare=False, _scale_ratio=None):
    """Fit raw counts with nonnegative amplitudes and a common signed background.

    Phase names are p0, p1, ... . A parameter not in vary remains fixed.
    The input value of a linked target is ignored. Ratios Rp, Rwp and Rexp are
    returned as fractions (not percentages). See POWDER_REFINEMENT.md.
    """
    if mode not in ("rietveld", "pawley", "le_bail") or not phases:
        raise ValueError("Choose a method and at least one phase")
    if monochromator is not None and not 0 <= monochromator < 180:
        raise ValueError("Invalid monochromator angle")
    if not (0 <= background_degree <= 30 and 0 < margin < 180
            and extraction_cycles > 0 and max_nfev > 0):
        raise ValueError("Invalid fit settings")
    lines = validate_radiation_lines(lines)
    x, y, use, w = _validated_input(x, y, sigma, excluded)
    obs = y[use]
    absorption = absorption_inputs(phases, mode)
    hint = np.zeros_like(y) if background_hint is None else np.asarray(background_hint, float)
    if hint.shape != y.shape or not np.isfinite(hint).all():
        raise ValueError("Invalid background curve")
    net = obs - hint[use]
    if mode == "le_bail" and not np.allclose(np.diff(x), np.median(np.diff(x)), rtol=.002):
        raise ValueError("Le Bail requires uniformly spaced data")
    models = [PhaseModel(p, i, mode) for i, p in enumerate(phases)]
    specs = _catalog(models, instrument)
    start = {k: v.value for k, v in specs.items()}
    start.update(initial or {})
    bounds = bounds or {}
    vary = tuple(vary)
    if len(set(vary)) != len(vary):
        raise ValueError("Duplicate refinement parameter")
    unknown = (set(start) | set(vary) | set(bounds)) - specs.keys()
    if unknown:
        raise ValueError("Unknown or symmetry-fixed parameters: " + ", ".join(sorted(unknown)))
    destinations = {c.target for c in links}
    if len(destinations) != len(links) or destinations.intersection(vary):
        raise ValueError("A linked target cannot be independently refined")
    remaining = set(destinations)
    for c in links:
        if (c.target not in specs or len(set(c.sources)) != len(c.sources)
                or any(k not in specs or k in remaining for k in c.sources)):
            raise ValueError("Invalid, cyclic or out-of-order parameter link")
        remaining.remove(c.target)
    if any(not (np.isfinite(c.sigma) and c.sigma > 0 and np.isfinite(c.target)) for c in restraints):
        raise ValueError("Invalid restraint")
    for item in restraints:
        if isinstance(item, Restraint) and (not item.terms or item.terms.keys() - specs.keys()
                or not all(np.isfinite(v) for v in item.terms.values())):
            raise ValueError("Invalid parameter in restraint")
    limits = {}
    for k, spec in specs.items():
        lo, hi = bounds.get(k, (spec.low, spec.high))
        if not spec.low <= lo < hi <= spec.high:
            raise ValueError(f"Invalid parameter bounds for {k}")
        limits[k] = (lo, hi)

    def decode(vector):
        values = {**start, **dict(zip(vary, map(float, vector)))}
        for c in links:
            values[c.target] = c.evaluate(values)
        for k, value in values.items():
            low, high = limits[k]
            if not low <= value <= high:
                raise ValueError(f"{k} outside [{low}, {high}]")
        return values

    # Intersect the actual admissible ranges before taking finite differences.
    # A linked target can be much more restrictive than its source.
    for link in reversed(links):
        if not np.isfinite([link.multiplier, link.offset]).all():
            raise ValueError("Invalid parameter link")
        if link.multiplier == 0 or link.others:
            continue
        a, b = sorted((v-link.offset)/link.multiplier for v in limits[link.target])
        low, high = limits[link.source]
        low, high = max(low, a), min(high, b)
        if low >= high:
            raise ValueError("Incompatible linked parameter bounds")
        limits[link.source] = (low, high)
    # Propagate affine links once. The same derivatives describe sums on a
    # shared site and the covariance of every dependent parameter.
    gradients = {k: row for k, row in zip(vary, np.eye(len(vary)))}
    for link in links:
        g = np.zeros(len(vary))
        for source in link.sources:
            if source in gradients:
                g += gradients[source]
        gradients[link.target] = link.multiplier*g
    x0 = np.array([start[k] for k in vary], dtype=float)
    initial_values = decode(x0)
    site_limits = []
    for model in models:
        for group in model.shared:
            keys = [model.prefix+k for k in group]
            total = sum(initial_values[k] for k in keys)
            if total > 1+1e-8:
                raise ValueError("Excess site occupancy: "+", ".join(keys))
            slope = sum((gradients[k] for k in keys if k in gradients), np.zeros(len(vary)))
            nz = np.flatnonzero(abs(slope) > 1e-14)
            if len(nz):
                site_limits.append((keys, nz))
            if len(nz) == 1:
                j = nz[0]
                k = vary[j]
                # Keep the optimizer's first finite difference feasible
                # even if a single component starts at a filled site.
                edge = x0[j] + max(0., 1-total)/slope[j]
                low, high = limits[k]
                limits[k] = (low, min(high, edge)) if slope[j] > 0 else (max(low, edge), high)
                if limits[k][0] >= limits[k][1]:
                    raise ValueError("No free occupancy range: "+k)
    _profile_rules(profile_mode, phases, decode(x0), vary, links)
    names = []
    slices = []
    for m in models:
        if cancel and cancel():
            raise FitCancelled()
        m.footprint = footprint
        m.prepare(x, lines, _factors(), monochromator, margin)
        first = len(names)
        if not len(m.active):
            raise ValueError("No accessible reflections")
        if mode == "rietveld":
            names.append(m.prefix+"scale")
        else:
            names.extend(m.prefix+str(tuple(map(int, hkl))) for hkl in m.rep[m.active])
        slices.append(slice(first, len(names)))
    n = len(names)
    linear = tuple(names) + tuple(f"bg{j}" for j in range(background_degree+1))
    dof = len(obs)-len(linear)-len(vary)
    if dof <= 0 or n*len(x) > 25_000_000:
        raise ValueError("Too many independent intensities for the scan or work array")
    bg = np.polynomial.chebyshev.chebvander(2*(x-x[0])/(x[-1]-x[0])-1, background_degree)
    cache = [None]*len(models)
    calls = 0

    tangent_lo, tangent_hi = np.tan(np.deg2rad(x[[0, -1]] / 2))

    def matrices(values):
        if cancel and cancel():
            raise FitCancelled()
        inst = Instrument(**{k: values[k] for k in vars(instrument)})
        # A negative V can put a minimum between adjacent reflections.
        # U is nonnegative, so check the vertex clamped to the scan interval.
        if inst.V < 0:
            t = (min(tangent_hi, max(tangent_lo, -inst.V/(2*inst.U)))
                 if inst.U else tangent_hi)
            if (inst.U*t + inst.V)*t + inst.W <= 0:
                raise ValueError("Non-positive Gaussian width within scan")
        parts, ticks = [], []
        for i, model in enumerate(models):
            local = model.local(values)
            key = inst, tuple(local.values())
            if cache[i] is None or cache[i][0] != key:
                columns, marks = model.columns(x, local, inst)
                cache[i] = key, columns, marks
            parts.append(cache[i][1])
            ticks.append(cache[i][2])
        return np.hstack(parts), ticks

    def penalties(values):
        return np.array([item.residual(values, models) for item in restraints])

    dependent = set(vary)
    for link in links:
        if link.multiplier and dependent.intersection(link.sources):
            dependent.add(link.target)

    def constrained(values):
        active = ()
        for link in links:
            if link.target in dependent:
                if any(np.isclose(values[link.target], b, atol=1e-8, rtol=1e-8)
                       for b in limits[link.target]):
                    active += (link.target,)
        for keys, nz in site_limits:
            if sum(values[k] for k in keys) >= 1.-1e-8:
                active += tuple(vary[j] for j in nz)
        for model in models:
            if not model.tensors:
                continue
            local = model.local(values)
            direct = direct_basis(*model.cell(local))
            for tensor in model.tensors.values():
                names_here = tuple(model.prefix+k for k in tensor.names if model.prefix+k in dependent)
                if names_here:
                    star = tensor.tensor(local, adp_factors(direct))
                    if np.linalg.eigvalsh(direct @ star @ direct.T)[0] <= 1e-10:
                        active += names_here
        return active

    if _prepare:
        return _PatternBlock(x0, limits, decode, matrices, penalties, models, use, bg[use],
                             net, w, float(np.linalg.norm(w*obs)), absorption, constrained)

    def evaluate(vector):
        nonlocal calls
        values = decode(vector)
        design, ticks = matrices(values)
        columns = design[use]
        if _scale_ratio is not None:
            columns = (columns @ _scale_ratio)[:, None]
        amp, coefs, extracted = _linear(columns, bg[use], net, w, mode, extraction_cycles, cancel)
        if _scale_ratio is not None:
            amp = amp[0]*_scale_ratio
        residual = y - hint - design @ amp - bg @ coefs
        calls += 1
        if progress:
            progress(calls, float(np.linalg.norm(w*residual[use])))
        return np.r_[w*residual[use], penalties(values)], design, ticks, amp, coefs, extracted

    def objective(vector):
        try:
            return evaluate(vector)[0]
        except ValueError as exc:
            # Trust-region trials can violate a linked bound or make U,V,W
            # nonphysical. Invalid initial and final models always raise.
            if not any(term in str(exc) for term in ("outside [", "Gaussian width", "texture density",
                                                        "Stephens variance", "FCJ span",
                                                        "Nonphysical displacement tensor",
                                                        "Excess site occupancy", "Orbit collapse")):
                raise
            return np.full(len(obs)+len(restraints), 1.e15)

    vector = x0
    success, message = True, "Linear fit"
    if vary:
        evaluate(vector)
        fit = least_squares(objective, x0, bounds=np.array([limits[k] for k in vary]).T,
                            x_scale="jac", max_nfev=max_nfev, ftol=1e-8, xtol=1e-9)
        vector, success, message = fit.x, bool(fit.success), fit.message
    residuals, design, marks, amp, coefs, extracted = evaluate(vector)
    values = decode(vector)
    curves = tuple(design[:, s] @ amp[s] for s in slices)
    baseline = hint + bg @ coefs
    calc = baseline + sum(curves)
    diff = y - calc
    chisq = np.sum((w*diff[use])**2)
    denom = np.linalg.norm(w*obs)
    warnings = broadening_conflicts(phases, vary, specs, lines, values, restraints)
    if mode == "rietveld" and any(dispersion_for(wave) is None for _, wave, _ in lines):
        warnings.append("untabulated_dispersion")
    if not extracted:
        warnings.append("extraction_limit")
    if not success:
        warnings.append("optimizer_limit")
    active = tuple(k for k, a in zip(names, amp) if a == 0)
    if vary:
        active += tuple(k for k, flag in zip(vary, fit.active_mask) if flag)
    active += constrained(values)
    active = tuple(dict.fromkeys(active))
    if active:
        warnings.append("at_bound")
    if sigma is None and np.any((obs < 0) | (obs != np.rint(obs))):
        warnings.append("estimated_count_weights")
    # Full Jacobian at fixed linear coefficients. Variable-projection derivatives
    # alone would lose the correlations of scales and background with the model.
    jac = np.zeros((len(residuals), len(linear)+len(vary)))
    jac[:len(obs), :len(linear)] = -w[:, None]*np.hstack((design[use], bg[use]))
    steps = []
    # Before column normalization, compare each actual finite change with
    # floating-point noise. E.g. cubic powder at March r=1 has an exactly
    # zero first derivative after summing symmetry-equivalent reflections.
    roundoff = 64*np.finfo(float).eps*np.linalg.norm(w*(design[use] @ amp))
    for j, k in enumerate(vary):
        # Central differences preserve exact cancellations (e.g. simultaneous
        # rescaling of every occupancy against a free phase scale). Near a
        # physical boundary use a second-order one-sided derivative.
        lo, hi = limits[k]
        h = min(1e-6 * max(.01, abs(vector[j])), (hi-lo)/5)
        def shifted(step):
            trial = vector.copy()
            trial[j] += step
            alt = decode(trial)
            delta = matrices(alt)[0]-design
            return alt, np.r_[-w*(delta[use] @ amp), penalties(alt)-penalties(values)]

        if vector[j]+h > hi:
            h = -h
        try:
            alt, first = shifted(h)
        except ValueError:
            h = -h
            try:
                alt, first = shifted(h)
            except ValueError:
                # A mixed quartic coefficient can have no feasible direction
                # at a zero-variance boundary. Leave a zero Jacobian column.
                steps.append((values, h))
                continue
        steps.append((alt, h))
        try:
            _, opposite = shifted(-h)
            deriv = (first-opposite)/(2*h)
        except ValueError:
            try:
                _, second = shifted(2*h)
                deriv = (4*first-second)/(2*h)
            except ValueError:
                deriv = first/h
        if np.linalg.norm(deriv[:len(obs)]) * abs(h) <= roundoff:
            deriv[:len(obs)] = 0.
        jac[:, len(linear)+j] = deriv
    rank, cov, corr, condition = _stats(jac, chisq, dof)
    all_names = linear+vary
    pairs = ()
    if condition is not None and condition > 1e5:
        warnings.append("ill_conditioned")
    if corr is not None:
        pairs = tuple((all_names[i], all_names[j], float(corr[i, j]))
                      for i, j in zip(*np.where(np.abs(np.triu(corr, 1)) > .98)))
    if rank != jac.shape[1] or any(k.endswith("_degenerate") for k in warnings):
        warnings.append("rank_deficient")
        cov = corr = None
    if corr is not None and np.any(np.abs(np.triu(corr, 1)) > .98):
        warnings.append("high_correlation")
    if active or not success or not extracted:
        cov = corr = None
    if mode == "le_bail":
        cov = corr = None  # not a simultaneous least-squares fit of amplitudes
    linked = {}
    if cov is not None:
        errors = dict(zip(all_names, np.sqrt(np.maximum(0, cov.diagonal()))))
        # Propagate all covariance terms, including correlations between
        # multiple occupants and chains of dependent parameters.
        for link in links:
            if link.target in dependent:
                g = gradients[link.target]
                linked[link.target] = float(np.sqrt(max(0., g @ cov[len(linear):, len(linear):] @ g)))
        # A formally full-rank fit can still have no measurable width
        # contribution. Keep the fit but flag weak relative precision.
        for group, warning in ((("fcj_s", "fcj_h"), "weak_axial_effect"),
                               ((".strain",), "weak_strain"),
                               ((".size_nm",), "weak_size")):
            if any(k.endswith(group) and errors[k] >= abs(values[k]) for k in vary):
                warnings.append(warning)
    diagnostics = {}
    if mode == "rietveld":
        diagnostics["residual"] = residual_statistics(x, use, diff, w, np.sqrt(chisq)/denom)
    fractions = esd = raw = correction = None
    if mode == "rietveld" and ("rank_deficient" not in warnings or _scale_ratio is not None) and success:
        def weights(p, a):
            masses = [m.mass(m.local(p)) for m in models]
            original = hill_howard_fractions(a.tolist(), masses)
            corrected = None
            if absorption is not None and original.fractions:
                corrected = brindley(original.fractions, [m.mass/m.volume for m in masses], *absorption)
            return corrected or original, original
        final, result = weights(values, amp)
        raw, fractions = result.fractions, final.fractions
        if fractions:
            diagnostics["phases"] = []
            for model, scale in zip(models, amp):
                mass = model.mass(model.local(values))
                diagnostics["phases"].append(dict(scale=float(scale), mass=float(mass.mass),
                    volume=float(mass.volume), product=float(scale*mass.mass*mass.volume)))
        if isinstance(final, Absorption):
            correction = final
            warnings.extend(final.warnings)
        warnings.extend(item.code for item in result.problems)
        if fractions and cov is not None:
            grad = np.zeros((len(amp), len(linear)+len(vary)))
            for j in range(len(amp)):
                h = 1.e-6*amp[j]
                q = amp.copy()
                q[j] += h
                grad[:, j] = (np.array(weights(values, q)[0].fractions)-fractions)/h
            for j, (alt, h) in enumerate(steps):
                grad[:, len(linear)+j] = (np.array(weights(alt, amp)[0].fractions)-fractions)/h
            esd = tuple(np.sqrt(np.maximum(0., np.diag(grad @ cov @ grad.T))))
    ticks = []
    for model, phase_marks, s in zip(models, marks, slices):
        group = []
        for label, centers, area, idx in phase_marks:
            amplitudes = amp[s][0] if mode == "rietveld" else amp[s][np.searchsorted(model.active, idx)]
            for pos, intensity, hkl in zip(centers, area*amplitudes, model.rep[idx]):
                if x[0] <= pos <= x[-1]:
                    group.append((label, float(pos), float(intensity), tuple(map(int, hkl))))
        ticks.append(tuple(group))
    return Result(mode, success and extracted, message, calls, values,
                  tuple(m.cell(m.local(values)) for m in models),
                  tuple(m.atoms(m.local(values)) if m.structural else [] for m in models),
                  tuple(names), amp, coefs, fractions, esd, calc, diff, baseline, curves, use,
                  tuple(ticks), np.abs(diff[use]).sum()/np.abs(obs).sum(), np.sqrt(chisq)/denom,
                  np.sqrt(dof)/denom, np.sqrt(chisq/dof), dof, rank, linear+vary, cov, corr,
                  tuple(warnings), active, raw_fractions=raw, absorption=correction,
                  condition=condition, linked_esd=linked, correlated=pairs,
                  objective=float(residuals @ residuals), diagnostics=diagnostics)


def automatic_plan(phases, *, vary=(), instrument=Instrument(), mode="rietveld", links=(),
                   profile_mode="free", initial=None):
    """Build cumulative steps. Explicit selections replace the default list."""
    specs = parameters(phases, instrument, mode)
    cells = {k for k in specs if k.split(".")[-1] in ("a", "b", "c", "alpha", "beta", "gamma")}
    linked = {link.target for link in links}
    chosen = tuple(vary)
    if not chosen:
        default = {"zero", "W", "X", "U", "V", "Y"}
        start = {**vars(instrument), **(initial or {})}
        if not (start["fcj_s"] or start["fcj_h"] or linked & {"fcj_s", "fcj_h"}):
            default.add("asymmetry")
        elif any(c.target == "fcj_h" and c.source == "fcj_s" for c in links):
            default.add("fcj_s")
        if profile_mode == "fixed":
            default = set(cells)
            for i, phase in enumerate(phases):
                if phase.size_nm is not None:
                    default.add(f"p{i}.size_nm")
                    if not phase.stephens:
                        default.add(f"p{i}.strain")
                if phase.stephens:
                    default.update(k for k in specs if k.startswith(f"p{i}.") and _is_stephens(k))
        elif profile_mode == "free":
            default |= cells
        chosen = tuple(k for k in specs if k in default and k not in linked)
    if len(set(chosen)) != len(chosen) or set(chosen) - specs.keys() or linked.intersection(chosen):
        raise ValueError("Invalid, duplicate or linked automatic refinement parameter")
    groups = (
        ("positions", cells | {"zero", "displacement"}),
        ("width", {"W", "X"}),
        ("asymmetry", {"asymmetry", "fcj_s", "fcj_h"}),
        ("gaussian", {"U", "V"}),
        ("lorentzian", {"Y"}),
        ("size", {k for k in chosen if k.endswith(".size_nm")}),
        ("strain", {k for k in chosen if k.endswith(".strain")}),
        ("stephens", {k for k in chosen if _is_stephens(k)}),
        ("texture", {k for k in chosen if k.endswith(".march") or
                     (k.count(".") == 1 and ".H" in k)}),
        ("coordinates", {k for k in chosen if k.endswith((".x", ".y", ".z"))}),
        ("displacement_parameters", {k for k in chosen if k.endswith((".B", ".Uiso", ".U11",
                                                      ".U22", ".U33", ".U12", ".U13", ".U23"))}),
        ("occupancies", {k for k in chosen if k.endswith(".occ")}),
        ("structure", set(chosen)),
    )
    plan = [("linear", ())]
    active = ()
    for label, group in groups:
        additions = tuple(k for k in chosen if k in group and k not in active)
        if additions:
            active += additions
            plan.append((label, active))
    return plan


def automatic_refine(x, y, phases, lines, *, vary=(), initial=None, on_stage=None, **options):
    """Run a bounded sequence without consulting reference compositions.

    Every stage re-solves the linear problem. Stop at the first unreliable
    step and keep the last accepted fit. Bounds are reported, not removed.
    """
    plan = automatic_plan(phases, vary=vary, initial=initial, **{k: options[k] for k in
                          ("instrument", "mode", "links", "profile_mode") if k in options})
    history = []
    best = None
    count = 0
    for i, (stage, active) in enumerate(plan, 1):
        if options.get("cancel") and options["cancel"]():
            raise FitCancelled()
        if on_stage:
            on_stage(i, len(plan))
        trial = refine(x, y, phases, lines, vary=active, initial=initial, **options)
        count += trial.evaluations
        reason = None
        if not trial.converged:
            reason = "not_converged"
        elif "rank_deficient" in trial.warnings:
            reason = "rank_deficient"
        elif best is not None and trial.objective > best.objective*(1+1e-8) + 1e-12:
            reason = "objective_increased"
        history.append(dict(stage=stage, vary=list(active), values=trial.parameters,
                            rwp=float(trial.rwp), objective=trial.objective,
                            rank=trial.rank, columns=len(trial.names), evaluations=trial.evaluations,
                            converged=trial.converged, warnings=trial.warnings,
                            fractions=trial.fractions, at_bounds=trial.bound_names,
                            accepted=reason is None, reason=reason))
        if reason:
            if best is None:
                best = trial
                best.converged = False
            best.warnings += ("sequence_stopped",)
            break
        best = trial
        initial = best.parameters
    best.evaluations = count
    best.history = history
    return best


def stages(x, y, phases, lines, sequence, **options):
    """Refine in explicit stages, keeping previous values fixed unless selected again."""
    initial = options.pop("initial", None)
    history = []
    for vary in sequence:
        result = refine(x, y, phases, lines, initial=initial, vary=vary, **options)
        history.append(dict(vary=list(vary), rwp=float(result.rwp), values=result.parameters,
                            converged=result.converged, warnings=result.warnings))
        if not result.converged or "rank_deficient" in result.warnings:
            break
        initial = result.parameters
    if not history:
        raise ValueError("Empty sequence")
    result.history = history
    return result


def indexed_phase(candidate):
    """Use the same conventional basis and default setting as the indexing dialog."""
    from ..cell_phase import create_cell_phase_document
    from ..space_groups import default_indexed_setting
    cell = candidate.cell.as_tuple()
    setting = default_indexed_setting(candidate.crystal_system, cell, centring=candidate.centring)
    if setting is None:
        raise ValueError("Select a space-group setting in the cell editor")
    return Phase(create_cell_phase_document(f"#{candidate.rank}", setting, cell))


def attach_structure(indexed, document, relative=.025):
    """Transfer a cell to a compatible atomic model in the same basis.

    Match implied metric and centring, not just volume. A setting transformation
    requires an explicit user choice before calling this function.
    """
    from .cell_refinement import setting_for_operations
    cell = indexed.cell if indexed.cell is not None else indexed.document.diffraction.cell
    reference = document.diffraction.cell
    if not document.crystal.atoms or not np.allclose(cell, reference, rtol=relative, atol=1e-5):
        raise ValueError("Select a compatible CIF in the same setting")
    def centring(doc):
        setting = setting_for_operations(doc.crystal.symmetry)
        if setting is None:
            raise ValueError("Unrecognised setting")
        return setting.international_full[0]
    if centring(indexed.document) != centring(document):
        raise ValueError("Incompatible lattice centring")
    from dataclasses import replace
    phase = replace(indexed, document=document, cell=cell)
    PhaseModel(phase, 0, "rietveld")
    return phase
