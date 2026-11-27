"""Synthetic diffraction signals with known components for fit tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xrd_workbench.services.joint_fit import (
    ComponentSeed, LevelHint, seed_from_gesture, voigt, voigt_area, widths_for_fwhm,
)


@dataclass(frozen=True)
class TruePeak:
    center: float
    height: float
    fwhm: float

    @property
    def widths(self):
        return widths_for_fwhm(self.fwhm)

    def values(self, x):
        return voigt(x, self.height, self.center, *self.widths)

    @property
    def area(self):
        return voigt_area(self.height, *self.widths)


@dataclass(frozen=True)
class Scenario:
    name: str
    x: np.ndarray
    y: np.ndarray
    background: np.ndarray
    peaks: tuple[TruePeak, ...]
    seeds: tuple[ComponentSeed, ...]
    hints: tuple[LevelHint, ...]
    spacing: float = 0.25


def _search_seed(peak: TruePeak, key: int) -> ComponentSeed:
    """A rough seed as a peak search would give: shifted, too low, too wide."""
    sigma, gamma = widths_for_fwhm(peak.fwhm * 1.25)
    return ComponentSeed(peak.center + 0.15 * peak.fwhm, peak.height * 0.85,
                         sigma, gamma, key)


def _gesture(x, y, peak: TruePeak, background, key, *, existing=0.0):
    """A user's approximate drawing: off-centre, narrow, level slightly high."""
    center = peak.center + 0.08 * peak.fwhm
    index = int(np.argmin(np.abs(x - center)))
    window = slice(max(index - 10, 0), index + 11)
    top = float(np.mean(y[window]))
    level = float(np.interp(center, x, background)) * 1.05
    return seed_from_gesture(center, 0.4 * peak.fwhm, top, level,
                             existing=existing, key=key)


def _counts(rng, expected):
    return rng.poisson(np.maximum(expected, 0.0)).astype(float)


BACKGROUNDS = {
    # Gentle curvature, much broader than the halo: separable.
    "gentle": lambda x: 300 + 2.0 * (x - 10) + 80 * np.exp(-(x - 10) / 25),
    # Low-angle rise whose scale (8 deg) is comparable to the halo FWHM:
    # background and halo tails are not separable from the data alone.
    "steep": lambda x: 200 + 800 * np.exp(-(x - 10) / 8) + 2.0 * (x - 10),
}


def broad_under_narrow(seed: int = 0, scale: float = 1.0,
                       background_kind: str = "gentle") -> Scenario:
    rng = np.random.default_rng(seed)
    x = np.arange(10.0, 70.0, 0.02)
    background = BACKGROUNDS[background_kind](x)
    broad = TruePeak(25.0, 600.0, 6.0)
    narrow = (TruePeak(28.4, 3000.0, 0.12), TruePeak(33.0, 1500.0, 0.15),
              TruePeak(47.3, 2000.0, 0.18), TruePeak(56.1, 900.0, 0.20))
    expected = background + sum(p.values(x) for p in (broad, *narrow))
    y = _counts(rng, expected)
    seeds = [_search_seed(p, key) for key, p in enumerate(narrow, start=2)]
    existing = sum(voigt(np.array([broad.center]), s.height, s.center, s.sigma, s.gamma)[0]
                   for s in seeds)
    drawn, hint = _gesture(x, y, broad, background, 1, existing=existing)
    return Scenario(f"broad_under_narrow[{background_kind}]", x, y * scale, background * scale,
                    tuple(TruePeak(p.center, p.height * scale, p.fwhm) for p in (broad, *narrow)),
                    tuple(ComponentSeed(s.center, s.height * scale, s.sigma, s.gamma, s.key)
                          for s in (drawn, *seeds)),
                    (LevelHint(hint.center, hint.level * scale, hint.peak_height * scale),))


def narrow_on_slope(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    x = np.arange(20.0, 60.0, 0.01)
    background = 300 + 4.0 * (x - 20)
    peaks = (TruePeak(30.0, 5000.0, 0.10), TruePeak(30.12, 2500.0, 0.10),
             TruePeak(44.0, 800.0, 0.25))
    y = _counts(rng, background + sum(p.values(x) for p in peaks))
    seeds = tuple(_search_seed(p, key) for key, p in enumerate(peaks, start=1))
    return Scenario("narrow_on_slope", x, y, background, peaks, seeds, ())


def unseeded_neighbour(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    x = np.arange(30.0, 50.0, 0.01)
    background = 400 + 0 * x
    seeded = TruePeak(41.0, 2000.0, 0.15)
    hidden = TruePeak(39.6, 1500.0, 0.15)
    y = _counts(rng, background + seeded.values(x) + hidden.values(x))
    return Scenario("unseeded_neighbour", x, y, background, (seeded,),
                    (_search_seed(seeded, 1),), ())


def subtracted(seed: int = 0) -> Scenario:
    rng = np.random.default_rng(seed)
    x = np.arange(20.0, 50.0, 0.02)
    background = 15.0 * np.sin((x - 20) / 9.0)
    peaks = (TruePeak(28.0, 400.0, 0.2), TruePeak(36.5, 250.0, 0.3))
    y = background + sum(p.values(x) for p in peaks) + rng.normal(0, 12.0, x.size)
    seeds = tuple(_search_seed(p, key) for key, p in enumerate(peaks, start=1))
    return Scenario("subtracted", x, y, background, peaks, seeds, ())


def all_scenarios(seed: int = 0):
    return (broad_under_narrow(seed), broad_under_narrow(seed, scale=1 / 4000.0),
            narrow_on_slope(seed), unseeded_neighbour(seed), subtracted(seed))


def weak_low_counts(seed: int = 0) -> Scenario:
    """Modelled on a real thin-film scan: ~5 counts of background, a weak
    reflection about 8 counts high, strong unaccepted reflections elsewhere."""
    rng = np.random.default_rng(seed)
    x = np.arange(10.0, 50.0, 0.00955)
    background = 3.0 + 120.0 * np.exp(-(x - 10) / 4.5) + 4.0 * np.exp(-(x - 30) ** 2 / 60)
    weak = TruePeak(33.58, 8.0, 0.20)
    others = (TruePeak(23.57, 230.0, 0.12), TruePeak(44.42, 70.0, 0.15),
              TruePeak(47.74, 26.0, 0.18))
    y = _counts(rng, background + weak.values(x) + sum(p.values(x) for p in others))
    return Scenario("weak_low_counts", x, y, background, (weak,),
                    (_search_seed(weak, 5),), ())


def edge_step(seed: int = 0) -> Scenario:
    """A filter-edge step in the background next to a reflection, and a
    saturated substrate reflection that must be ignored."""
    rng = np.random.default_rng(seed)
    x = np.arange(10.0, 40.0, 0.005)
    background = 600 + 10 * (x - 10) + 500 * (x > 17.0) * np.exp(-(x - 17.0) / 6.0)
    peak = TruePeak(19.0, 1500.0, 0.35)
    substrate = TruePeak(32.8, 2.0e6, 0.03)
    y = _counts(rng, background + peak.values(x) + substrate.values(x))
    return Scenario("edge_step", x, y, background, (peak,), (_search_seed(peak, 1),), ())


def asymmetric_peak(seed: int = 0, ratio: float = 0.35) -> Scenario:
    """A low-angle peak whose high-angle side is wider (axial divergence)."""
    from xrd_workbench.services.joint_fit import shape
    rng = np.random.default_rng(seed)
    x = np.arange(10.0, 30.0, 0.01)
    background = 500 + 5.0 * (x - 10)
    sigma, gamma = widths_for_fwhm(0.6)
    y = _counts(rng, background + 1200 * shape(x, 15.0, sigma, gamma, ratio))
    seed_ = ComponentSeed(15.05, 1000.0, sigma * 1.2, gamma * 1.2, 1, 1.0)
    return Scenario("asymmetric_peak", x, y, background, (), (seed_,), ())


def flanks_without_steps(seed: int = 0) -> Scenario:
    """Peaks of many widths and heights on a curved background, no steps."""
    rng = np.random.default_rng(seed)
    x = np.arange(10.0, 80.0, 0.01)
    background = 300 + 900 * np.exp(-(x - 10) / 12) + 60 * np.sin(x / 7.0)
    peaks = tuple(TruePeak(c, h, f) for c, h, f in (
        (14.0, 8000, 0.03), (21.5, 400, 0.06), (28.0, 30000, 0.05), (33.0, 900, 0.12),
        (40.2, 2500, 0.25), (47.0, 150000, 0.02), (55.0, 600, 0.6), (63.3, 5000, 0.09),
        (71.0, 1200, 0.15), (76.4, 20000, 0.04)))
    y = _counts(rng, background + sum(p.values(x) for p in peaks))
    return Scenario("flanks_without_steps", x, y, background, peaks, (), ())
