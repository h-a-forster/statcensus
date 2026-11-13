from fractions import Fraction

import pytest
from flint import arb

from statcensus.enclose import continuous, enclose_point, exact
from statcensus.enclose.arbutil import arb_to_fraction, precision
from statcensus.points import parse_id


@pytest.mark.parametrize(
    "k,n,alpha",
    [
        (1, 1, 0.05),
        (3, 10, 0.05),
        (0, 50, 0.01),
        (50, 50, 0.1),
        (7, 1000, 0.05),
        (123, 400, 0.2),
        (999, 1000, 0.01),
        (2, 300, 1e-4),
    ],
)
def test_two_certified_clopper_pearson_routes_overlap(k, n, alpha):
    for side in ("lower", "upper"):
        a = continuous.clopper_pearson(k, n, alpha, side)
        b = continuous.clopper_pearson_sum(k, n, alpha, side)
        assert max(a.lo, b.lo) <= min(a.hi, b.hi), (k, n, side)
        assert b.hi - b.lo <= Fraction(1, 10**18) * max(b.hi, Fraction(1, 10**300))


@pytest.mark.parametrize("p", [0.3, 1e-4, 0.999])
def test_binomial_sum_ball_contains_exact_cdf(p):
    """Exact containment and a relative radius: an absolute slack would be vacuous where
    the CDF is about 1e-150 (n = 1000, k = 5)."""
    for n, k in [(10, 3), (100, 70), (1000, 5), (1000, 990), (1000, 300), (20, 0), (20, 19)]:
        exact_v = exact.binom_cdf(k, n, p)
        with precision(128):
            ball = continuous.binom_cdf_ball(k, n, arb(p))
        lo, hi = arb_to_fraction(ball)
        assert lo <= exact_v <= hi, (n, k, p)
        assert hi - lo <= Fraction(1, 10**25) * exact_v, (n, k, p)


def test_clopper_pearson_closed_form():
    # k = n: lower bound is (alpha/2)^(1/n)
    e = continuous.clopper_pearson_sum(5, 5, 0.05, "lower")
    assert abs(float(e.lo) - 0.025**0.2) < 1e-15


def test_normal_loc_scale_objects():
    e = enclose_point(parse_id("norm.logpdf(loc=3.0;scale=0.5;x=1.0)"))
    # -((1-3)/0.5)^2/2 - log(0.5) - log(2 pi)/2 = -8 + log 2 - 0.9189385332046727
    assert abs(float(e.lo) - (-8 + 0.6931471805599453 - 0.9189385332046727)) < 1e-14
    q = enclose_point(parse_id("norm.ppf(loc=3.0;scale=0.5;p=0.5)"))
    assert q.lo == q.hi == 3
