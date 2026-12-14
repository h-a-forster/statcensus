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


# ------------------------------------------------------------------ battery 5 (M3.2)


@pytest.mark.parametrize(
    "nc,x",
    [
        (0.0, 1.0),
        (0.5, 0.25),
        (2.0, 4.0),
        (10.0, 15.0),
        (37.62, 50.0),
        (100.0, 80.0),
        (1000.0, 1050.0),
    ],
)
def test_ncx2_df1_closed_form(nc, x):
    """For df = 1, X = Z^2 with Z ~ N(sqrt(nc), 1), so
    CDF(x; 1, nc) = Phi(sqrt(x) - sqrt(nc)) - Phi(-sqrt(x) - sqrt(nc))."""
    cdf = enclose_point(parse_id(f"ncx2.cdf(df=1.0;nc={nc!r};x={x!r})"))
    sf = enclose_point(parse_id(f"ncx2.sf(df=1.0;nc={nc!r};x={x!r})"))
    with precision(256):
        sx, sl = arb(x).sqrt(), arb(nc).sqrt()
        exact_cdf = continuous.norm_cdf(sx - sl) - continuous.norm_cdf(-sx - sl)
        exact_sf = continuous.norm_sf(sx - sl) + continuous.norm_cdf(-sx - sl)
        assert _ball_of(cdf).overlaps(exact_cdf), (nc, x)
        assert _ball_of(sf).overlaps(exact_sf), (nc, x)


def test_noncentral_zero_nc_overlaps_central():
    """At nc = 0, every noncentral distribution reduces exactly to its central counterpart."""
    for df, x in [(1.0, 0.5), (5.0, 5.0), (30.0, 60.0), (1000.0, 1050.0)]:
        for fn in ("cdf", "sf"):
            a = enclose_point(parse_id(f"ncx2.{fn}(df={df!r};nc=0.0;x={x!r})"))
            b = enclose_point(parse_id(f"chi2.{fn}(df={df!r};x={x!r})"))
            assert _overlap(a, b), ("ncx2", fn, df, x)
    for dfn, dfd, x in [(1.0, 7.0, 5.591447851220728), (5.0, 50.0, 2.0), (30.0, 300.0, 0.8)]:
        for fn in ("cdf", "sf"):
            a = enclose_point(parse_id(f"ncf.{fn}(dfn={dfn!r};dfd={dfd!r};nc=0.0;x={x!r})"))
            b = enclose_point(parse_id(f"f.{fn}(dfn={dfn!r};dfd={dfd!r};x={x!r})"))
            assert _overlap(a, b), ("ncf", fn, dfn, dfd, x)
    for df, x in [(1.0, -2.0), (5.0, 0.0), (30.0, 1.96), (1000.0, -3.0)]:
        for fn in ("cdf", "sf"):
            a = enclose_point(parse_id(f"nct.{fn}(df={df!r};nc=0.0;x={x!r})"))
            b = enclose_point(parse_id(f"t.{fn}(df={df!r};x={x!r})"))
            assert _overlap(a, b), ("nct", fn, df, x)
    for aa, bb, x in [(0.5, 0.5, 0.25), (2.0, 5.0, 0.4), (50.0, 50.0, 0.6)]:
        for fn in ("cdf", "sf"):
            a = enclose_point(parse_id(f"ncbeta.{fn}(a={aa!r};b={bb!r};nc=0.0;x={x!r})"))
            b = enclose_point(parse_id(f"beta.{fn}(a={aa!r};b={bb!r};x={x!r})"))
            assert _overlap(a, b), ("ncbeta", fn, aa, bb, x)
    # Quantiles at nc = 0 also overlap central quantiles
    assert _overlap(
        enclose_point(parse_id("ncx2.isf(df=10.0;nc=0.0;p=0.05)")),
        enclose_point(parse_id("chi2.isf(df=10.0;p=0.05)")),
    )
    assert _overlap(
        enclose_point(parse_id("ncf.isf(dfn=2.0;dfd=20.0;nc=0.0;p=0.05)")),
        enclose_point(parse_id("f.isf(dfn=2.0;dfd=20.0;p=0.05)")),
    )
    assert _overlap(
        enclose_point(parse_id("nct.ppf(df=10.0;nc=0.0;p=0.025)")),
        enclose_point(parse_id("t.ppf(df=10.0;p=0.025)")),
    )


@pytest.mark.parametrize(
    "fam,args",
    [
        ("ncx2", "df=3.0;nc=10.0;x=12.0"),
        ("ncx2", "df=100.0;nc=1000.0;x=1200.0"),
        ("ncf", "dfn=2.0;dfd=20.0;nc=10.0;x=5.0"),
        ("ncf", "dfn=10.0;dfd=100.0;nc=1000.0;x=110.0"),
        ("ncbeta", "a=2.0;b=5.0;nc=10.0;x=0.6"),
        ("ncbeta", "a=10.0;b=10.0;nc=500.0;x=0.95"),
        ("nct", "df=5.0;nc=3.0;x=2.0"),
        ("nct", "df=5.0;nc=-3.0;x=2.0"),
        ("nct", "df=10.0;nc=37.62;x=-1.5"),
        ("nct", "df=10.0;nc=-37.62;x=2.0"),
        ("nct", "df=10.0;nc=40.0;x=-2.0"),
        ("nct", "df=30.0;nc=100.0;x=105.0"),
        ("nct", "df=36927.726327192555;nc=22.657510627430774;x=-1.9600282275330887"),
    ],
)
def test_noncentral_cdf_plus_sf_contains_one(fam, args):
    """P + Q - 1 contains 0 across ncx2, ncf, ncbeta, and nct (positive and negative nc/x)."""
    c = enclose_point(parse_id(f"{fam}.cdf({args})"))
    s = enclose_point(parse_id(f"{fam}.sf({args})"))
    with precision(256):
        d = _ball_of(c) + _ball_of(s) - 1
        assert d.contains(0), (fam, args, d)


def _nct_cdf_mixture_integral(x: float, df: float, nc: float) -> tuple[Fraction, Fraction]:
    """Independent certified enclosure of nct CDF via acb.integral of the chi-mixture:
    CDF(x; nu, delta) = int_0^inf Phi(x*s/sqrt(nu) - delta) * f_{chi_nu}(s) ds,
    with rigorous lower/upper truncation tail bounds [0, P(chi2_nu <= a^2)] and
    [0, P(chi2_nu > b^2)]."""
    from flint import acb

    with precision(256):
        nu = arb(df)
        delta = arb(nc)
        xa = arb(x)
        # Pick [a, b] containing almost all mass of chi_nu (tails < 1e-25)
        a_q = continuous.quantile("chi2", "ppf", 1e-25, {"df": df}, 1e-6, 80)
        b_q = continuous.quantile("chi2", "isf", 1e-25, {"df": df}, 1e-6, 80)
        assert a_q.lo is not None and b_q.hi is not None
        a_val = arb(float(a_q.lo)).sqrt()
        b_val = arb(float(b_q.hi)).sqrt()
        tail_lo = continuous.chi2_cdf(a_val * a_val, nu)
        tail_hi = continuous.chi2_sf(b_val * b_val, nu)

        nu_c = acb(nu)
        delta_c = acb(delta)
        x_over_snu = acb(xa / nu.sqrt())
        log_norm = acb((1 - nu / 2) * arb(2).log() - (nu / 2).lgamma())
        inv_sqrt2 = acb(1 / arb(2).sqrt())

        def integrand(s: acb, analytic: bool) -> acb:
            ls = s.log(analytic=analytic)
            log_f = log_norm + (nu_c - 1) * ls - s * s / 2
            arg = -(x_over_snu * s - delta_c) * inv_sqrt2
            return (arg.erfc() / 2) * log_f.exp()

        mid_val = acb.integral(integrand, acb(a_val), acb(b_val), rel_tol=2**-80, abs_tol=2**-100)
        re = mid_val.real
        lo_m, hi_m = arb_to_fraction(re)
        _, hi_t = arb_to_fraction(tail_lo + tail_hi)
        return max(Fraction(0), lo_m), min(Fraction(1), hi_m + hi_t)


@pytest.mark.parametrize(
    "df,nc,x",
    [
        (2.0, 1.5, 2.0),
        (3.0, -2.0, 1.0),
        (5.0, 3.0, -1.0),
        (5.0, -3.0, -2.5),
        (10.0, 5.0, 6.0),
        (10.0, -4.0, 0.5),
        (20.0, 8.0, 7.5),
        (30.0, -6.0, -5.0),
        (2.5, 2.0, 3.0),
    ],
)
def test_nct_lenth_overlaps_mixture_integral(df, nc, x):
    """Independent cross-check: Lenth AS 243 enclosure overlaps acb.integral of the
    chi-mixture integral on 9 diverse points."""
    e = enclose_point(parse_id(f"nct.cdf(df={df!r};nc={nc!r};x={x!r})"))
    lo_i, hi_i = _nct_cdf_mixture_integral(x, df, nc)
    assert max(e.lo, lo_i) <= min(e.hi, hi_i), (df, nc, x, float(e.lo), float(lo_i), float(hi_i))
    assert hi_i - lo_i < Fraction(1, 10**18) * max(hi_i, Fraction(1, 10**30))


@pytest.mark.parametrize("alpha", [0.05, 0.01, 0.001, 5e-8])
def test_power_at_zero_effect_contains_alpha(alpha):
    """At es = 0, every test's two-sided / upper-tail power equals alpha identically."""
    a_q = Fraction(alpha)
    for pid in (
        f"ttest1.power(es=0.0;n=10;alpha={alpha!r};alternative=two-sided)",
        f"ttest1.power(es=0.0;n=100;alpha={alpha!r};alternative=larger)",
        f"ttest1.power(es=0.0;n=100;alpha={alpha!r};alternative=smaller)",
        f"ttest2.power(es=0.0;n=15;ratio=2.0;alpha={alpha!r};alternative=two-sided)",
        f"ztest1.power(es=0.0;n=50;alpha={alpha!r};alternative=two-sided)",
        f"ztest2.power(es=0.0;n=20;ratio=0.5;alpha={alpha!r};alternative=two-sided)",
        f"anova.power(es=0.0;n=50;k=5;alpha={alpha!r})",
        f"ftest.power(es=0.0;dfn=4.0;dfd=45.0;ncc=1;alpha={alpha!r})",
        f"gof.power(es=0.0;n=100;bins=5;ddof=1;alpha={alpha!r})",
    ):
        e = enclose_point(parse_id(pid))
        assert e.lo <= a_q <= e.hi, (pid, float(e.lo), float(e.hi))
        assert e.hi - e.lo <= Fraction(1, 10**38) * a_q, pid


def test_anova_and_ftest_power_identity():
    """One-way ANOVA with k groups and total n has dfn=k-1, dfd=n-k, dfn+dfd+1=n,
    so anova.power(es, n, k, alpha) == ftest.power(es, k-1, n-k, ncc=1, alpha)."""
    for es, n, k, alpha in [(0.25, 60, 4, 0.05), (0.5, 100, 3, 5e-8), (0.8, 200, 5, 0.01)]:
        a = enclose_point(parse_id(f"anova.power(es={es!r};n={n};k={k};alpha={alpha!r})"))
        dfn, dfd = float(k - 1), float(n - k)
        fid = f"ftest.power(es={es!r};dfn={dfn!r};dfd={dfd!r};ncc=1;alpha={alpha!r})"
        f = enclose_point(parse_id(fid))
        assert _overlap(a, f), (es, n, k, alpha)


# ------------------------------------------------------------------ battery 6 (M3.3)


def test_autodiff_z_jets_overlap_pdf_balls():
    """arb_series z-jets of P(s, z) and I_x(a, b) overlap the closed-form PDF derivative balls."""
    from flint import arb_series

    with precision(256):
        for df, x in [(0.5, 0.25), (2.0, 3.0), (10.0, 12.0), (50.0, 50.0), (1000.0, 950.0)]:
            e_cdf = enclose_point(parse_id(f"chi2.dcdf(df={df!r};x={x!r};wrt=x)"))
            e_sf = enclose_point(parse_id(f"chi2.dsf(df={df!r};x={x!r};wrt=x)"))
            z_jet = arb_series([arb(x) / 2, arb(1) / 2], 2)
            dp = arb_series.gamma_lower(arb(df) / 2, z_jet, 1)[1]
            assert _ball_of(e_cdf).overlaps(dp), (df, x)
            assert _ball_of(e_sf).overlaps(-dp), (df, x)
            assert (_ball_of(e_cdf) + _ball_of(e_sf)).contains(0)

        for sh, sc, x in [(0.5, 0.25, 0.2), (2.5, 4.0, 10.0), (50.0, 1.0, 50.0)]:
            e_g = enclose_point(parse_id(f"gamma.dcdf(shape={sh!r};scale={sc!r};x={x!r};wrt=x)"))
            z_jet = arb_series([arb(x) / arb(sc), arb(1) / arb(sc)], 2)
            dp = arb_series.gamma_lower(arb(sh), z_jet, 1)[1]
            assert _ball_of(e_g).overlaps(dp), (sh, sc, x)

        for a, b, x in [(0.5, 0.5, 0.2), (2.0, 5.0, 0.3), (10.0, 10.0, 0.5), (50.0, 200.0, 0.25)]:
            e_b = enclose_point(parse_id(f"beta.dcdf(a={a!r};b={b!r};x={x!r};wrt=x)"))
            x_jet = arb_series([arb(x), arb(1)], 2)
            di = arb_series.beta_lower(arb(a), arb(b), x_jet, 1)[1]
            assert _ball_of(e_b).overlaps(di), (a, b, x)


def _cauchy_deriv(fn, center: float, radius: float) -> arb:
    """Certified complex Cauchy-integral derivative:
    f'(c) = (1 / (2 pi r)) int_0^{2 pi} f(c + r e^{i theta}) e^{-i theta} d(theta)."""
    from flint import acb

    r = arb(radius)
    c = acb(center)
    rc = acb(r)
    i = acb(0, 1)

    def integrand(theta: acb, analytic: bool) -> acb:
        del analytic
        e = (i * theta).exp()
        return fn(c + rc * e) / e

    val = acb.integral(integrand, acb(0), acb(2 * arb.pi()), rel_tol=2**-100)
    return (val / (2 * arb.pi() * r)).real


@pytest.mark.parametrize(
    "pid,kind,args,radius",
    [
        ("chi2.dcdf(df=2.0;x=1.5;wrt=df)", "chi2_cdf", (2.0, 1.5), 0.25),
        ("chi2.dsf(df=10.0;x=12.0;wrt=df)", "chi2_sf", (10.0, 12.0), 0.5),
        ("gamma.dcdf(shape=2.5;scale=1.0;x=3.0;wrt=shape)", "gamma_cdf", (2.5, 3.0), 0.25),
        ("gamma.dcdf(shape=10.0;scale=4.0;x=20.0;wrt=shape)", "gamma_cdf", (10.0, 5.0), 0.5),
        ("beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=a)", "beta_a", (2.0, 5.0, 0.3), 0.25),
        ("beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=b)", "beta_b", (2.0, 5.0, 0.3), 0.25),
        ("beta.dcdf(a=2.0;b=5.0;x=0.8;wrt=a)", "beta_a", (2.0, 5.0, 0.8), 0.25),
        ("beta.dcdf(a=5.0;b=2.0;x=0.9;wrt=b)", "beta_b", (5.0, 2.0, 0.9), 0.25),
    ],
)
def test_autodiff_parameter_jets_overlap_cauchy_integral(pid, kind, args, radius):
    """Parameter jets overlap the independent Cauchy-integral acb.integral derivative."""
    from flint import acb

    e = enclose_point(parse_id(pid))
    assert e.hi - e.lo <= Fraction(1, 10**40) * max(abs(e.lo), abs(e.hi))
    with precision(256):
        if kind == "chi2_cdf":
            df, x = args
            c_val = _cauchy_deriv(
                lambda d: acb(x / 2).gamma_lower(d / 2, regularized=1), df, radius
            )
        elif kind == "chi2_sf":
            df, x = args
            c_val = _cauchy_deriv(
                lambda d: acb(x / 2).gamma_upper(d / 2, regularized=1), df, radius
            )
        elif kind == "gamma_cdf":
            sh, z = args
            c_val = _cauchy_deriv(lambda s: acb(z).gamma_lower(s, regularized=1), sh, radius)
        elif kind == "beta_a":
            a, b, x = args
            c_val = _cauchy_deriv(
                lambda aa: acb(x).beta_lower(aa, acb(b), regularized=1), a, radius
            )
        else:
            a, b, x = args
            c_val = _cauchy_deriv(
                lambda bb: acb(x).beta_lower(acb(a), bb, regularized=1), b, radius
            )
        assert _ball_of(e).overlaps(c_val), (pid, e, c_val)
        assert c_val.rad() < abs(c_val.mid()) * arb(10) ** -20


def test_autodiff_identities_and_stress_rows():
    """Exact zeros, scale/chain identities, Mills asymptotic overlap, and named stress rows."""
    from statcensus.enclose import autodiff

    # Exact 0 derivatives have [0, 0] enclosures
    z1 = enclose_point(parse_id("norm.dlogpdf(loc=0.0;scale=1.0;x=0.0;wrt=x)"))
    assert z1.lo == z1.hi == 0
    z2 = enclose_point(parse_id("norm.dlogpdf(loc=-3.5;scale=0.25;x=-3.25;wrt=scale)"))
    assert z2.lo == z2.hi == 0

    # Gamma(shape=df/2, scale=2) == Chi2(df) => d/d(shape) = 2 * d/d(df)
    for df, x in [(1.0, 0.5), (10.0, 12.0), (50.0, 50.0), (1e4, 1e4)]:
        c_df = enclose_point(parse_id(f"chi2.dcdf(df={df!r};x={x!r};wrt=df)"))
        s_df = enclose_point(parse_id(f"chi2.dsf(df={df!r};x={x!r};wrt=df)"))
        g_sh = enclose_point(parse_id(f"gamma.dcdf(shape={df / 2!r};scale=2.0;x={x!r};wrt=shape)"))
        with precision(256):
            assert (_ball_of(c_df) + _ball_of(s_df)).contains(0)
            assert _ball_of(g_sh).overlaps(2 * _ball_of(c_df))

    # norm.dlogcdf asymptotic Mills ratio overlaps direct erfc at x = -1000 and encloses -2^30
    with precision(256):
        u = arb(10000.0)
        m_asym = autodiff.norm_mills_inverse_asymptotic(u)
        direct = (-u * u / 2).exp() / (2 * arb.pi()).sqrt() / continuous.norm_cdf(-u)
        assert m_asym.overlaps(direct)
    m30 = enclose_point(parse_id("norm.dlogcdf(x=-1073741824.0;wrt=x)"))
    assert m30.hi - m30.lo <= Fraction(1, 10**40) * m30.lo
    with precision(256):
        u30 = arb(2**30)
        assert abs(_ball_of(m30) - (u30 + 1 / u30)) < arb(2) ** -80

    # t.dlogpdf at df = 1e8, x = 0 approaches 1 / (4 df^2) = 2.5e-17
    t8 = enclose_point(parse_id("t.dlogpdf(df=100000000.0;loc=0.0;scale=1.0;x=0.0;wrt=df)"))
    assert t8.hi - t8.lo <= Fraction(1, 10**40) * abs(t8.lo)
    assert abs(float(t8.lo) - 2.5e-17) < 1e-24

    # gamma.dsample identity: dx/ds * pdf(x; s) + dP(s, x)/ds == 0
    for sh, x in [(0.5, 0.25), (2.5, 2.5), (50.0, 60.0)]:
        ds = enclose_point(parse_id(f"gamma.dsample(shape={sh!r};x={x!r};wrt=shape)"))
        dp_s = enclose_point(parse_id(f"gamma.dcdf(shape={sh!r};scale=1.0;x={x!r};wrt=shape)"))
        dp_x = enclose_point(parse_id(f"gamma.dcdf(shape={sh!r};scale=1.0;x={x!r};wrt=x)"))
        with precision(256):
            assert (_ball_of(ds) * _ball_of(dp_x) + _ball_of(dp_s)).contains(0)
