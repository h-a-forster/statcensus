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


def _ball_of(e):
    from statcensus.enclose.arbutil import ball

    return ball(e.lo, e.hi)


def _overlap(a, b) -> bool:
    return max(a.lo, b.lo) <= min(a.hi, b.hi)


@pytest.mark.parametrize(
    "fam,args",
    [("norm", "x=-40.0"), ("norm", "x=0.5"), ("norm", "x=38.0"),
     ("t", "df=3.0;x=-10000000000.0"), ("t", "df=1000000.0;x=5.0"),
     ("chi2", "df=10.0;x=10000.0"), ("chi2", "df=0.1;x=1e-10"),
     ("f", "dfn=1.0;dfd=1.0;x=100000000.0"), ("f", "dfn=3.0;dfd=7.5;x=0.8"),
     ("beta", "a=1000.0;b=1000.0;x=0.9"), ("beta", "a=2.0;b=5.0;x=1e-10"),
     ("gamma", "shape=2.5;scale=4.0;x=3.0")],
)  # fmt: skip
def test_log_tails_sum_to_one(fam, args):
    """exp(logcdf) + exp(logsf) - 1 contains 0, and each log row is tight (40 digits) or a
    value within 2^-1100 of 0, stored as that range."""
    lc = enclose_point(parse_id(f"{fam}.logcdf({args})"))
    ls = enclose_point(parse_id(f"{fam}.logsf({args})"))
    for e in (lc, ls):
        if e.method.endswith("within-2^-1100-of-0"):
            assert (e.lo, e.hi) == (-continuous.TINY, 0)
        else:
            assert e.hi - e.lo <= Fraction(1, 10**40) * abs(e.lo)
    with precision(4096):
        d = _ball_of(lc).exp() + _ball_of(ls).exp() - 1
        assert d.contains(0), (args, d)


def test_log_tail_is_relative_where_the_probability_underflows_or_is_near_one():
    lc = enclose_point(parse_id("norm.logcdf(x=-100000.0)"))  # P ~ 10^-2171970
    # Mills ratio: log P = -x^2/2 - log(-x) - log(2 pi)/2 - 1/x^2 + O(x^-4)
    with precision(256):
        x = arb(-100000)
        mills = -x * x / 2 - (-x).log() - (2 * arb.pi()).log() / 2 - 1 / (x * x)
        assert abs(_ball_of(lc) - mills) < arb(10) ** -19
    assert lc.hi - lc.lo <= Fraction(1, 10**40) * abs(lc.lo)
    near0 = enclose_point(parse_id("norm.logcdf(x=30.0)"))  # log(1 - Q), Q ~ 4.9e-198
    assert near0.hi < 0 and near0.hi - near0.lo <= Fraction(1, 10**40) * abs(near0.lo)
    with precision(256):
        q = continuous.norm_sf(arb(30))
        assert _ball_of(near0).overlaps(-q)
    # log(1 - Q) with Q ~ 3.6e-350: within 2^-1100 of 0, stored as [-2^-1100, 0]
    e = enclose_point(parse_id("norm.logcdf(x=40.0)"))
    assert (e.lo, e.hi) == (-continuous.TINY, 0) and e.method.endswith("within-2^-1100-of-0")


@pytest.mark.parametrize("k", [0.1, 1.0, 3.0, 50.0, 1e4])
def test_gamma_with_scale_two_is_chi_square(k):
    for x in (k * 0.001, k, k * 3):
        for fn in ("cdf", "sf", "logpdf"):
            g = enclose_point(parse_id(f"gamma.{fn}(shape={k / 2!r};scale=2.0;x={x!r})"))
            c = enclose_point(parse_id(f"chi2.{fn}(df={k!r};x={x!r})"))
            assert _overlap(g, c), (fn, k, x)
    for p in (1e-100, 0.05, 0.5):
        g = enclose_point(parse_id(f"gamma.isf(shape={k / 2!r};scale=2.0;p={p!r})"))
        c = enclose_point(parse_id(f"chi2.isf(df={k!r};p={p!r})"))
        assert _overlap(g, c), (k, p)


def test_exponential_cauchy_and_laplace_against_their_relatives():
    for sc in (0.125, 1.0, 1024.0):
        for z in (1e-12, 0.5, 30.0):
            for fn in ("cdf", "sf"):
                e = enclose_point(parse_id(f"expon.{fn}(scale={sc!r};x={z * sc!r})"))
                g = enclose_point(parse_id(f"gamma.{fn}(shape=1.0;scale={sc!r};x={z * sc!r})"))
                assert _overlap(e, g), (fn, sc, z)
        for p in (1e-300, 0.5, 0.999):
            e = enclose_point(parse_id(f"expon.ppf(scale={sc!r};p={p!r})"))
            g = enclose_point(parse_id(f"gamma.ppf(shape=1.0;scale={sc!r};p={p!r})"))
            assert _overlap(e, g), (sc, p)
    for x in (-100000000.0, -2.0, 0.0, 0.5, 30.0):
        for fn in ("cdf", "sf"):
            c = enclose_point(parse_id(f"cauchy.{fn}(loc=0.0;scale=1.0;x={x!r})"))
            t = enclose_point(parse_id(f"t.{fn}(df=1.0;x={x!r})"))
            assert _overlap(c, t), (fn, x)
    for p in (1e-300, 0.1, 0.5, 0.75, 0.999):  # cdf(ppf(p)) = p
        for fam in ("cauchy", "laplace"):
            q = enclose_point(parse_id(f"{fam}.ppf(loc=-3.5;scale=0.25;p={p!r})"))
            assert q.hi - q.lo <= Fraction(1, 10**40) * max(abs(q.lo), Fraction(1, 10**300))
            with precision(512):
                z = (_ball_of(q) + arb(3.5)) / arb(0.25)
                if fam == "cauchy":
                    v = arb(1) / 2 + z.atan() / arb.pi()
                else:
                    v = z.exp() / 2 if q.hi < -3.5 else 1 - (-z).exp() / 2
                assert v.overlaps(arb(p)), (fam, p, v)


def test_discrete_log_pmfs():
    for n, p, k in [(10, 0.5, 3), (1000, 0.01, 3), (1000, 0.99, 1000), (20, 0.001, 20)]:
        e = enclose_point(parse_id(f"binom.logpmf(n={n};p={p!r};k={k})"))
        pmf = exact.binom_cdf(k, n, p) - (exact.binom_cdf(k - 1, n, p) if k else 0)
        with precision(512):
            assert _ball_of(e).exp().overlaps(arb(pmf.numerator) / arb(pmf.denominator)), (n, p, k)
    e = enclose_point(parse_id("poisson.logpmf(mu=3.0;k=2)"))  # log(4.5 e^-3)
    with precision(256):
        assert _ball_of(e).overlaps(arb(4.5).log() - 3)


def test_log_densities_closed_forms():
    assert enclose_point(parse_id("beta.logpdf(a=1.0;b=1.0;x=0.3)")).lo == 0
    # t with df = 1 is Cauchy: -log(pi (1 + x^2))
    e = enclose_point(parse_id("t.logpdf(df=1.0;x=2.0)"))
    with precision(256):
        assert _ball_of(e).overlaps(-(arb.pi() * 5).log())
    # chi2(2) is the exponential with scale 2: -x/2 - log 2
    e = enclose_point(parse_id("chi2.logpdf(df=2.0;x=3.0)"))
    with precision(256):
        assert _ball_of(e).overlaps(-arb(3) / 2 - arb(2).log())
    # F(2, 2): density 1/(1+x)^2
    e = enclose_point(parse_id("f.logpdf(dfn=2.0;dfd=2.0;x=3.0)"))
    with precision(256):
        assert _ball_of(e).overlaps(-2 * arb(4).log())
    # t at df = 1e8 is close to the standard normal; the lgamma difference must not cancel
    e = enclose_point(parse_id("t.logpdf(df=100000000.0;x=0.0)"))
    assert e.hi - e.lo <= Fraction(1, 10**40) and abs(float(e.lo) + 0.9189385332046727) < 1e-8


@pytest.mark.parametrize("x", [100.0, 1000.0, 30000.0])
def test_asymptotic_normal_tail_overlaps_erfc(x, monkeypatch):
    """The asymptotic route (used from 1e6, where Arb's erfc has no finite ball) agrees with
    erfc where both work."""
    from statcensus.enclose import objects

    monkeypatch.setattr(objects, "NORM_ASYMPTOTIC_X", 50.0)
    with precision(256):
        a = objects.norm_upper_tail_asymptotic(arb(x))
        b = continuous.norm_sf(arb(x))
        assert a.overlaps(b) and a.rad() < abs(a.mid()) * arb(10) ** -15


def test_named_dists_stress_rows_enclose_tightly():
    """All named battery 4 stress rows enclose tightly (40 digits) and satisfy independent
    identities or asymptotic bounds."""
    # t.logpdf at large df approaches -log(2 pi)/2 - 1/(4 df) at x = 0
    for df in (1e6, 1e8, 1e10):
        e = enclose_point(parse_id(f"t.logpdf(df={df!r};x=0.0)"))
        assert e.hi - e.lo <= Fraction(1, 10**40) * abs(e.lo)
        with precision(256):
            approx = -(2 * arb.pi()).log() / 2 - arb(1) / (4 * arb(df))
            assert abs(_ball_of(e) - approx) < arb(1) / (arb(df) * arb(df))
    # norm.logcdf at x = -40 (deep tail where P ~ 10^-350 underflows binary64)
    nc = enclose_point(parse_id("norm.logcdf(x=-40.0)"))
    assert nc.hi - nc.lo <= Fraction(1, 10**40) * abs(nc.lo)
    assert -805.0 < float(nc.lo) < -804.0
    # poisson.logpmf at mu = k in {1e4, 1e8}: by Stirling, -log(2 pi k)/2 - 1/(12 k) + O(k^-3)
    for mu in (1e4, 1e8):
        k = int(mu)
        e = enclose_point(parse_id(f"poisson.logpmf(mu={mu!r};k={k})"))
        assert e.hi - e.lo <= Fraction(1, 10**40) * abs(e.lo)
        with precision(256):
            stirling = -(2 * arb.pi() * arb(k)).log() / 2 - arb(1) / (12 * arb(k))
            assert abs(_ball_of(e) - stirling) < arb(1) / (arb(k) ** 2)
    # expon.cdf at tiny x*rate in {1e-8, 1e-12} avoids 1 - exp(-z) cancellation
    for z in (1e-8, 1e-12):
        e = enclose_point(parse_id(f"expon.cdf(scale=1.0;x={z!r})"))
        g = enclose_point(parse_id(f"gamma.cdf(shape=1.0;scale=1.0;x={z!r})"))
        assert _overlap(e, g) and e.hi - e.lo <= Fraction(1, 10**40) * e.lo
    # cauchy.cdf at x = -1e8 avoids 1/2 + atan(x)/pi cancellation
    c = enclose_point(parse_id("cauchy.cdf(loc=0.0;scale=1.0;x=-100000000.0)"))
    t1 = enclose_point(parse_id("t.cdf(df=1.0;x=-100000000.0)"))
    assert _overlap(c, t1) and c.hi - c.lo <= Fraction(1, 10**40) * c.lo
