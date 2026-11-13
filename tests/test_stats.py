"""statcensus.stats against certified enclosures and statsmodels (audit section 5.3)."""

import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from statcensus import stats
from statcensus.enclose import cp_alpha
from statcensus.vectors import TABLE, read_vectors

ROOT = Path(__file__).resolve().parents[1]


def _pvalues(seed, m):
    rng = random.Random(seed)
    return [rng.choice((rng.random(), rng.random() ** 4, 1e-6 * rng.random())) for _ in range(m)]


@pytest.mark.parametrize("seed", range(6))
def test_holm_and_bh_match_statsmodels(seed):
    ps = _pvalues(seed, 1 + seed * 7)
    for ours, method in ((stats.holm, "holm"), (stats.bh, "fdr_bh")):
        ref = multipletests(ps, method=method)[1]
        assert np.allclose(ours(ps), ref, rtol=1e-14, atol=0)


def test_nan_stays_nan_and_stays_in_the_family():
    """A NaN p-value counts in m as if it were 1: the same adjusted values as with p = 1
    in its place (dropping it would shrink m and be anti-conservative)."""
    ps = [0.01, math.nan, 0.04, 0.03]
    for f in (stats.holm, stats.bh):
        out = f(ps)
        assert math.isnan(out[1])
        ref = f([0.01, 1.0, 0.04, 0.03])
        assert [out[i] for i in (0, 2, 3)] == [ref[i] for i in (0, 2, 3)]
    assert stats.holm(ps)[0] == 0.04  # m = 4, not 3
    assert stats.holm([]) == [] and stats.bh([]) == []
    assert all(math.isnan(x) for x in stats.holm([math.nan, math.nan]))
    for bad in ([1.5], ["0.5"], [True], [None]):
        for f in (stats.holm, stats.bh):
            with pytest.raises(ValueError):
                f(bad)
    assert stats.holm([np.float64(0.5), np.float32(0.25)]) == [0.5, 0.5]


def test_clopper_pearson_contains_certified_enclosures():
    """Every everyday cp row and a third of the grid's (n <= 1000): the returned end is
    outside or on the exact bound and within one ulp of it."""
    rows = [
        v
        for v in read_vectors(ROOT / "vectors" / TABLE / "everyday-binary64.csv")
        if v.function.startswith("cp.")
    ]
    rows += [
        v
        for v in read_vectors(ROOT / "vectors" / TABLE / "grid-binary64.csv")
        if v.function.startswith("cp.") and v.point.p["n"] <= 1000
    ][::3]
    assert len(rows) > 150
    for v in rows:
        p = v.point.p
        lo, hi = stats.clopper_pearson(p["k"], p["n"], cp_alpha(p))
        # Outward rounding: the end can never be inside the exact interval, so it is never
        # past the far side of the enclosure, and it is within one ulp of the near side.
        u = Fraction(math.ulp(lo if v.function == "cp.lower" else hi) or 2.0**-1074)
        if v.function == "cp.lower":
            assert Fraction(lo) <= v.hi_q and v.lo_q - Fraction(lo) <= u, v.id
        else:
            assert Fraction(hi) >= v.lo_q and Fraction(hi) - v.hi_q <= u, v.id


@pytest.mark.parametrize(
    "k,n", [(0, 1), (1, 1), (3, 10), (0, 100), (100, 100), (17, 250), (2, 10000)]
)
@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_clopper_pearson_and_wilson_match_statsmodels(k, n, alpha):
    ref = proportion_confint(k, n, alpha=alpha, method="beta")
    assert np.allclose(stats.clopper_pearson(k, n, alpha), ref, rtol=1e-10, atol=1e-300)
    ref = proportion_confint(k, n, alpha=alpha, method="wilson")
    assert np.allclose(stats.wilson(k, n, alpha), ref, rtol=1e-12, atol=1e-15)


def test_clopper_pearson_is_fast_for_large_n():
    """DESIGN 2.6 promises milliseconds; the old summation from the far end took 17-30 s at
    k = 50000, n = 100000 (it summed every term and recomputed C(n, k) exactly)."""
    import time

    t = time.perf_counter()
    lo, hi = stats.clopper_pearson(50000, 100000, 0.05)
    assert time.perf_counter() - t < 3.0
    ref = proportion_confint(50000, 100000, alpha=0.05, method="beta")
    assert np.allclose((lo, hi), ref, rtol=1e-12, atol=0)


def test_proportion_contracts():
    assert stats.wilson(0, 0) == (0.0, 1.0)
    assert stats.clopper_pearson(0, 0) == (0.0, 1.0)
    assert stats.clopper_pearson(0, 10)[0] == 0.0 and stats.clopper_pearson(10, 10)[1] == 1.0
    for bad in ((3, 2), (-1, 5), (1.5, 3)):
        with pytest.raises(ValueError):
            stats.wilson(*bad)
    with pytest.raises(ValueError):
        stats.clopper_pearson(1, 2, alpha=1.0)


def test_sign_flip_exact_small_case():
    # d = (1, 2, 3): sums over 8 sign patterns are +-6, +-4, +-2, +-0 (twice); observed 6.
    assert stats.sign_flip_test([1, 2, 3], "greater") == 1 / 8
    assert stats.sign_flip_test([1, 2, 3]) == 2 / 8
    assert stats.sign_flip_test([1, 0, 2, 0, 3], "less") == 1.0
    assert stats.sign_flip_test([0.0, 0.0]) == 1.0
    assert math.isnan(stats.sign_flip_test([]))
    for bad in ([1.0, math.nan], [1, 2, math.inf], [-math.inf, 1.0]):
        with pytest.raises(ValueError):
            stats.sign_flip_test(bad)
    with pytest.raises(ValueError):
        stats.sign_flip_test([0.1 * i for i in range(1, 30)], n_resamples=0)


def test_sign_flip_matches_scipy_permutation_test():
    from scipy.stats import permutation_test

    rng = np.random.default_rng(3)
    d = rng.normal(0.4, 1, 12)
    ref = permutation_test(
        (d,), np.sum, permutation_type="samples", alternative="two-sided", n_resamples=np.inf
    ).pvalue
    assert stats.sign_flip_test(d.tolist()) == pytest.approx(ref, rel=1e-12)


def test_sign_flip_monte_carlo_is_seeded_and_valid():
    d = [0.1 * i - 1 for i in range(40)]
    a = stats.sign_flip_test(d, n_resamples=2000, seed=5)
    assert a == stats.sign_flip_test(d, n_resamples=2000, seed=5)
    assert 1 / 2001 <= a <= 1.0


def test_cluster_bootstrap_contracts_and_coverage():
    assert all(math.isnan(x) for x in stats.cluster_bootstrap([], []))
    est, lo, hi = stats.cluster_bootstrap([1.0, 2.0, 3.0], ["a", "a", "a"])
    assert est == 2.0 and math.isnan(lo) and math.isnan(hi)
    for bad in ([1.0, math.nan], [1.0, math.inf]):
        with pytest.raises(ValueError):
            stats.cluster_bootstrap(bad, ["a", "b"])
    with pytest.raises(ValueError):
        stats.cluster_bootstrap([1.0, 2.0], ["a", "b"], n_resamples=0)
    rng = random.Random(0)
    vals, cl = [], []
    for c in range(30):
        shift = rng.gauss(0, 1)
        for _ in range(5):
            vals.append(shift + rng.gauss(0, 0.1))
            cl.append(c)
    est, lo, hi = stats.cluster_bootstrap(vals, cl, n_resamples=500, seed=1)
    assert lo < est < hi
    # Clusters are the unit: the interval is about sd(cluster means)/sqrt(30) wide, not the
    # naive one over 150 observations.
    assert hi - lo > 2 * 1.96 * 0.5 / math.sqrt(30)
    assert (est, lo, hi) == stats.cluster_bootstrap(vals, cl, n_resamples=500, seed=1)


def test_cluster_bootstrap_mean_shortcut_matches_resampling():
    """The mean's shortcut (multinomial counts of cluster types) has the distribution of
    resampling clusters: its interval agrees with the generic path's within Monte Carlo
    error, on indicators with clusters of unequal size."""
    rng = random.Random(4)
    vals, cl = [], []
    for c in range(400):
        p = 0.05 if c % 3 else 0.6
        for _ in range(1 + c % 3):
            vals.append(1.0 if rng.random() < p else 0.0)
            cl.append(c)
    fast = stats.cluster_bootstrap(vals, cl, n_resamples=4000, seed=2)
    slow = stats.cluster_bootstrap(vals, cl, stat=lambda xs: sum(xs) / len(xs),
                                   n_resamples=4000, seed=3)  # fmt: skip
    assert fast[0] == slow[0]
    assert abs(fast[1] - slow[1]) < 0.01 and abs(fast[2] - slow[2]) < 0.01
