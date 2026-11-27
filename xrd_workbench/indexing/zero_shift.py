"""A-priori estimate of the 2θ zero shift by the reflection-pair method.

Dong, Wu & Chen (1999), J. Appl. Cryst. 32, 850–853: two orders of the same
reflection have d = m d′ with integer m, so the zero shift added to the
observed angles is

    2θz = 2 arctan[(sin θ′ − m sin θ) / (m cos θ − cos θ′)].

Pairs are searched among all lines with an integer ratio of spacings and a
zero shift inside a window (0.20° in the paper). Lines below 10° 2θ are
excluded, where other errors are comparable with the zero shift. At least
three pairs are required.

Boultif & Louër (2004) group the pairs by the sign of the shift:
a wrongly paired couple of lines can give a shift of the opposite sign. A
category is accepted when it holds at least two pairs more than the other;
otherwise both corrections are tried. When the two category averages differ
by less than the line tolerance they describe the same (small) shift and
are merged into one; this last rule is ours and avoids searching twice for
an insignificant correction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ReflectionPair:
    low: int                 # index of the lower-angle line in the input order
    high: int
    low_two_theta: float
    high_two_theta: float
    order: int               # m = d(low) / d(high)
    zero_shift: float        # degrees, to be added to observed 2θ


@dataclass(frozen=True)
class ZeroShiftEstimate:
    pairs: tuple[ReflectionPair, ...]
    positive: tuple[ReflectionPair, ...]
    negative: tuple[ReflectionPair, ...]
    corrections: tuple[float, ...]   # hypotheses to search, empty if none
    decision: str                    # "one_category", "both_categories", "merged", "too_few_pairs"


def pair_shift(two_theta_low: float, two_theta_high: float, order: int) -> float:
    """Zero shift (degrees, added to observed 2θ) making d(low) = order · d(high)."""
    t, t2 = math.radians(two_theta_low / 2.0), math.radians(two_theta_high / 2.0)
    return math.degrees(2.0 * math.atan((math.sin(t2) - order * math.sin(t))
                                        / (order * math.cos(t) - math.cos(t2))))


def reflection_pairs(two_theta, *, window: float = 0.20, min_angle: float = 10.0,
                     max_order: int = 10) -> tuple[ReflectionPair, ...]:
    angles = np.asarray(two_theta, dtype=float)
    order = np.argsort(angles)
    pairs = []
    for a, i in enumerate(order):
        if angles[i] < min_angle:
            continue
        sin_low = math.sin(math.radians(angles[i] / 2.0))
        for j in order[a + 1:]:
            ratio = math.sin(math.radians(angles[j] / 2.0)) / sin_low
            m = int(round(ratio))
            if m < 2 or m > max_order:
                continue
            shift = pair_shift(angles[i], angles[j], m)
            if abs(shift) <= window:
                pairs.append(ReflectionPair(int(i), int(j), float(angles[i]), float(angles[j]), m, shift))
    return tuple(pairs)


def estimate_zero_shift(two_theta, *, window: float = 0.20, min_angle: float = 10.0,
                        min_pairs: int = 3, tolerance: float = 0.03) -> ZeroShiftEstimate:
    pairs = reflection_pairs(two_theta, window=window, min_angle=min_angle)
    positive = tuple(p for p in pairs if p.zero_shift >= 0)
    negative = tuple(p for p in pairs if p.zero_shift < 0)
    if len(pairs) < min_pairs:
        return ZeroShiftEstimate(pairs, positive, negative, (), "too_few_pairs")
    mean = lambda group: float(np.mean([p.zero_shift for p in group]))
    if abs(len(positive) - len(negative)) >= 2:
        chosen = positive if len(positive) > len(negative) else negative
        if len(chosen) < min_pairs:
            return ZeroShiftEstimate(pairs, positive, negative, (), "too_few_pairs")
        return ZeroShiftEstimate(pairs, positive, negative, (mean(chosen),), "one_category")
    groups = [g for g in (positive, negative) if g]
    if len(groups) == 2 and abs(mean(positive) - mean(negative)) < tolerance:
        return ZeroShiftEstimate(pairs, positive, negative, (mean(pairs),), "merged")
    return ZeroShiftEstimate(pairs, positive, negative, tuple(mean(g) for g in groups),
                             "both_categories")
