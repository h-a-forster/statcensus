"""Shared statistics: multiplicity corrections, binomial intervals, a paired sign-flip test
and a cluster bootstrap, with the NaN and n = 0 contracts written once (docs/STATS.md).

Standard library only, plus python-flint for the certified Clopper-Pearson bounds.

Contracts (every function):

- **NaN p-values** (``holm``, ``bh``): a NaN stays NaN in the output but stays in the
  family: ``m`` counts every hypothesis, and a NaN is ranked as if it were 1. A test that
  failed to run is still a hypothesis that was tested; dropping it would shrink ``m`` and be
  anti-conservative. A p-value outside [0, 1], or one that is not a real number (a string,
  a bool), raises ``ValueError``.
- **Empty input**: ``holm([])`` and ``bh([])`` return ``[]``.
- **n = 0 for a proportion** (``wilson``, ``clopper_pearson``): ``(0.0, 1.0)``, the whole
  parameter space. No data rules nothing out; this is also the Clopper-Pearson definition
  applied literally (``k = 0`` gives lower 0, ``k = n`` gives upper 1).
- **n = 0 for a test or an estimate** (``sign_flip_test``, ``cluster_bootstrap``): NaN.
- **NaN or infinite data** (``sign_flip_test``, ``cluster_bootstrap``): ``ValueError``.
  Missing data is the caller's decision, never silently dropped; an infinite difference
  would make every sign pattern tie or none.
- Bad arguments (``k > n``, non-integer counts, ``alpha`` outside (0, 1), fewer than one
  resample) raise ``ValueError``.
"""

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Callable, Hashable, Sequence
from fractions import Fraction

__all__ = ["holm", "bh", "wilson", "clopper_pearson", "sign_flip_test", "cluster_bootstrap"]

#: Exact enumeration of sign flips up to this many nonzero differences (2^n sums).
EXACT_SIGN_FLIP_MAX = 16


def _check_p(pvalues: Sequence[float]) -> list[float]:
    ps = []
    for p in pvalues:
        if isinstance(p, bool) or not isinstance(p, numbers.Real):
            raise ValueError(f"p-value is not a real number: {p!r}")
        ps.append(float(p))
    for p in ps:
        if not math.isnan(p) and not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value outside [0, 1]: {p!r}")
    return ps


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order (NaN contract above: NaN p-values
    count in ``m`` and rank last)."""
    ps = _check_p(pvalues)
    idx = sorted((i for i, p in enumerate(ps) if not math.isnan(p)), key=lambda i: ps[i])
    m = len(ps)
    out = [math.nan] * len(ps)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def bh(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values (q-values), in input order. NaN p-values
    count in ``m`` and rank last as if they were 1, so they cap nothing below 1."""
    ps = _check_p(pvalues)
    idx = sorted((i for i, p in enumerate(ps) if not math.isnan(p)), key=lambda i: ps[i])
    m = len(ps)
    out = [math.nan] * len(ps)
    running = 1.0
    for rank in range(len(idx) - 1, -1, -1):
        i = idx[rank]
        running = min(running, ps[i] * m / (rank + 1))
        out[i] = min(1.0, running)
    return out


def _check_kn(k: int, n: int, alpha: float) -> None:
    if isinstance(k, bool) or isinstance(n, bool) or int(k) != k or int(n) != n:
        raise ValueError(f"k and n must be integers, got {k!r}, {n!r}")
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def _z(alpha: float) -> float:
    """Upper alpha/2 normal quantile, from the certified enclosure (correctly rounded)."""
    from statcensus.enclose import continuous

    enc = continuous.quantile("norm", "isf", alpha / 2, {})
    return float((enc.lo + enc.hi) / 2)


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials at level ``1 - alpha``."""
    _check_kn(k, n, alpha)
    if n == 0:
        return 0.0, 1.0
    z = _z(alpha)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def _down(x: Fraction) -> float:
    f = float(x)
    return f if Fraction(f) <= x else math.nextafter(f, -math.inf)


def _up(x: Fraction) -> float:
    f = float(x)
    return f if Fraction(f) >= x else math.nextafter(f, math.inf)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval at level ``1 - alpha``, from a certified Arb
    enclosure of each bound (statcensus.enclose.continuous.clopper_pearson) rounded
    outward to doubles: the returned interval always contains the exact one, and each end
    is within one ulp of it."""
    _check_kn(k, n, alpha)
    if n == 0:
        return 0.0, 1.0
    from statcensus.enclose import continuous

    lo = continuous.clopper_pearson_sum(int(k), int(n), alpha, "lower")
    hi = continuous.clopper_pearson_sum(int(k), int(n), alpha, "upper")
    return _down(lo.lo), _up(hi.hi)


def _check_data(xs: Sequence[float], what: str) -> list[float]:
    out = [float(x) for x in xs]
    if any(math.isnan(x) for x in out):
        raise ValueError(f"NaN in {what}: drop or impute missing values first")
    if any(math.isinf(x) for x in out):
        raise ValueError(f"infinite value in {what}")
    return out


def _check_resamples(n: int) -> None:
    if isinstance(n, bool) or int(n) != n or n < 1:
        raise ValueError(f"n_resamples must be a positive integer, got {n!r}")


def sign_flip_test(
    differences: Sequence[float],
    alternative: str = "two-sided",
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Paired sign-flip (randomisation) test of a zero mean difference, statistic the sum.

    Exact over all 2^n sign patterns when at most ``EXACT_SIGN_FLIP_MAX`` differences are
    nonzero; otherwise Monte Carlo with ``n_resamples`` seeded draws and the
    ``(1 + hits) / (1 + n_resamples)`` p-value, which is valid (never anti-conservative).
    Zero differences carry no sign information and are dropped; all-zero data give 1.0.
    ``alternative``: ``two-sided``, ``greater`` (mean > 0) or ``less``."""
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    _check_resamples(n_resamples)
    d = _check_data(differences, "differences")
    if not d:
        return math.nan
    nz = [x for x in d if x != 0.0]
    if not nz:
        return 1.0
    obs = math.fsum(nz)
    # Sums that equal the observed one in exact arithmetic can differ by rounding.
    tol = 1e-12 * math.fsum(abs(x) for x in nz)

    def hit(t: float) -> bool:
        if alternative == "greater":
            return t >= obs - tol
        if alternative == "less":
            return t <= obs + tol
        return abs(t) >= abs(obs) - tol

    if len(nz) <= EXACT_SIGN_FLIP_MAX:
        sums = [0.0]
        for x in nz:
            sums = [s + x for s in sums] + [s - x for s in sums]
        return sum(map(hit, sums)) / len(sums)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_resamples):
        t = math.fsum(x if rng.random() < 0.5 else -x for x in nz)
        hits += hit(t)
    return (1 + hits) / (1 + n_resamples)


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def cluster_bootstrap(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    *,
    stat: Callable[[Sequence[float]], float] = _mean,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(estimate, lo, hi): ``stat`` over all values and a percentile interval from
    resampling whole clusters with replacement (seeded). Fewer than two clusters give
    ``(estimate, nan, nan)``: one cluster carries no between-cluster variability."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters differ in length")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    _check_resamples(n_resamples)
    xs = _check_data(values, "values")
    if not xs:
        return math.nan, math.nan, math.nan
    groups: dict[Hashable, list[float]] = {}
    for x, c in zip(xs, clusters, strict=True):
        groups.setdefault(c, []).append(x)
    est = stat(xs)
    if len(groups) < 2:
        return est, math.nan, math.nan
    keys = list(groups)
    rng = random.Random(seed)
    nk = len(keys)
    reps = []
    if stat is _mean:
        # The mean of a resample depends only on how many clusters of each (sum, size) type
        # it holds: (sum of their sums) / (sum of their sizes). Drawing nk clusters with
        # replacement gives multinomial type counts, sampled exactly as a chain of binomials;
        # the distribution is that of resampling the clusters, at a cost per resample that
        # grows with the number of types, not of clusters.
        types: dict[tuple[float, int], int] = {}
        for k in keys:
            t = (math.fsum(groups[k]), len(groups[k]))
            types[t] = types.get(t, 0) + 1
        kinds = sorted(types)
        for _ in range(n_resamples):
            left, rest, parts, size = nk, nk, [], 0
            for t in kinds:
                c = left if rest == types[t] else rng.binomialvariate(left, types[t] / rest)
                left -= c
                rest -= types[t]
                parts.append(c * t[0])
                size += c * t[1]
            reps.append(math.fsum(parts) / size)
    else:
        for _ in range(n_resamples):
            sample: list[float] = []
            for i in rng.choices(range(nk), k=nk):
                sample.extend(groups[keys[i]])
            reps.append(stat(sample))
    reps.sort()
    return est, _quantile(reps, alpha / 2), _quantile(reps, 1 - alpha / 2)


def _quantile(sorted_xs: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default, type 7)."""
    h = (len(sorted_xs) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (h - lo) * (sorted_xs[hi] - sorted_xs[lo])
