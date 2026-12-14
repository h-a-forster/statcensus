"""An independent check of the oracle: a seeded sample of committed vector rows against
mpmath (different algorithms: hypergeometric series for the incomplete beta and gamma
functions, brute-force enumeration for the rank tests), plus the two identities docs/DESIGN.md
says are tested (2.2: P + Q - 1 contains 0; 2.5: the two Kolmogorov-Smirnov formulas give
the same rational where both apply).

The sample leaves out shapes above 1e4 (mpmath's series get slow there) and the KS rows
(checked by the identity test instead)."""

import csv
import itertools
import math
import random
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import pytest
from flint import arb

from statcensus.enclose import continuous, exact
from statcensus.enclose.arbutil import arb_to_fraction, precision
from statcensus.vectors import TABLES, decode_args

ROOT = Path(__file__).resolve().parents[1]
PER_FILE = 30
DPS = 60
SLACK = mp.mpf(10) ** -50  # relative: far below the 40-digit width of a v2 row


def _cdf_sf(fam: str, a: dict):
    """(cdf, sf) as functions of x at DPS digits, by mpmath's own algorithms."""
    if fam == "norm":
        loc, scale = mp.mpf(a.get("loc", 0.0)), mp.mpf(a.get("scale", 1.0))

        def cdf(x):
            return mp.erfc(-(x - loc) / scale / mp.sqrt(2)) / 2

        def sf(x):
            return mp.erfc((x - loc) / scale / mp.sqrt(2)) / 2

        return cdf, sf
    if fam == "t":
        df = mp.mpf(a["df"])

        def tail(x):  # P(T > x), x >= 0
            return mp.betainc(df / 2, mp.mpf(1) / 2, 0, df / (df + x * x), regularized=True) / 2

        return (lambda x: tail(-x) if x < 0 else 1 - tail(x)), (
            lambda x: 1 - tail(-x) if x < 0 else tail(x)
        )
    if fam == "chi2":
        k = mp.mpf(a["df"]) / 2
        return (
            lambda x: mp.gammainc(k, 0, x / 2, regularized=True) if x > 0 else mp.mpf(0),
            lambda x: mp.gammainc(k, x / 2, mp.inf, regularized=True) if x > 0 else mp.mpf(1),
        )
    if fam == "f":
        d1, d2 = mp.mpf(a["dfn"]), mp.mpf(a["dfd"])
        return (
            lambda x: mp.betainc(d1 / 2, d2 / 2, 0, d1 * x / (d1 * x + d2), regularized=True),
            lambda x: mp.betainc(d2 / 2, d1 / 2, 0, d2 / (d2 + d1 * x), regularized=True),
        )
    if fam == "gamma":
        s, sc = mp.mpf(a["shape"]), mp.mpf(a["scale"])
        return (
            lambda x: mp.gammainc(s, 0, x / sc, regularized=True),
            lambda x: mp.gammainc(s, x / sc, mp.inf, regularized=True),
        )
    if fam == "expon":
        sc = mp.mpf(a["scale"])
        return (lambda x: -mp.expm1(-x / sc)), (lambda x: mp.exp(-x / sc))
    if fam == "cauchy":
        loc, sc = mp.mpf(a["loc"]), mp.mpf(a["scale"])
        return (lambda x: mp.mpf(1) / 2 + mp.atan((x - loc) / sc) / mp.pi), (
            lambda x: mp.mpf(1) / 2 - mp.atan((x - loc) / sc) / mp.pi
        )
    if fam == "laplace":
        loc, sc = mp.mpf(a["loc"]), mp.mpf(a["scale"])

        def lcdf(x):
            z = (x - loc) / sc
            return mp.exp(z) / 2 if z <= 0 else 1 - mp.exp(-z) / 2

        return lcdf, lambda x: lcdf(2 * loc - x)
    if fam == "beta":
        aa, bb = mp.mpf(a["a"]), mp.mpf(a["b"])

        def cdf(x):
            return mp.betainc(aa, bb, 0, min(x, 1), regularized=True) if x > 0 else mp.mpf(0)

        def sf(x):
            return mp.betainc(bb, aa, 0, max(1 - x, 0), regularized=True) if x < 1 else mp.mpf(0)

        return cdf, sf
    raise KeyError(fam)


def _inside(v, lo: str, hi: str) -> bool:
    slack = SLACK * abs(v)
    return (lo == "-inf" or v >= mp.mpf(lo) - slack) and (hi == "inf" or v <= mp.mpf(hi) + slack)


def _brute_wilcoxon(n: int, w: int, alt: str) -> Fraction:
    sums = [sum(r for r, s in zip(range(1, n + 1), bits, strict=True) if s)
            for bits in itertools.product((0, 1), repeat=n)]  # fmt: skip
    le = Fraction(sum(s <= w for s in sums), len(sums))
    ge = Fraction(sum(s >= w for s in sums), len(sums))
    return {"less": le, "greater": ge, "two-sided": min(Fraction(1), 2 * min(le, ge))}[alt]


def _brute_mwu(m: int, n: int, u: int, alt: str) -> Fraction:
    us = []
    for xs in itertools.combinations(range(m + n), m):  # ranks of the first sample
        xs_set = set(xs)
        ys = [r for r in range(m + n) if r not in xs_set]
        us.append(sum(x > y for x in xs for y in ys))
    le = Fraction(sum(v <= u for v in us), len(us))
    ge = Fraction(sum(v >= u for v in us), len(us))
    return {"less": le, "greater": ge, "two-sided": min(Fraction(1), 2 * min(le, ge))}[alt]


def _logpdf(fam: str, a: dict):
    """mpmath log densities from its beta and gamma functions (density, then log)."""
    x = mp.mpf(a["x"])
    if fam == "t":
        n = mp.mpf(a["df"])
        return -(n + 1) / 2 * mp.log1p(x * x / n) - mp.log(mp.sqrt(n) * mp.beta(n / 2, 0.5))
    if fam == "chi2":
        k = mp.mpf(a["df"]) / 2
        return mp.log(x ** (k - 1) * mp.exp(-x / 2) / (2**k * mp.gamma(k)))
    if fam == "f":
        d1, d2 = mp.mpf(a["dfn"]), mp.mpf(a["dfd"])
        w = d1 * x / (d1 * x + d2)
        dens = w ** (d1 / 2) * (1 - w) ** (d2 / 2) / (x * mp.beta(d1 / 2, d2 / 2))
        return mp.log(dens)
    if fam == "beta":
        aa, bb = mp.mpf(a["a"]), mp.mpf(a["b"])
        return mp.log(x ** (aa - 1) * (1 - x) ** (bb - 1) / mp.beta(aa, bb))
    if fam == "gamma":
        s, sc = mp.mpf(a["shape"]), mp.mpf(a["scale"])
        return mp.log((x / sc) ** (s - 1) * mp.exp(-x / sc) / (mp.gamma(s) * sc))
    raise KeyError(fam)


def _log_probability(p_small, p_other):
    """log P from P, or log1p(-Q) when P is above 1/2 (mpmath keeps the exponent)."""
    return mp.log(p_small) if p_small <= 0.5 else mp.log1p(-p_other)


def _mp_ncx2(df, nc, x, sf: bool = False):
    if x <= 0:
        return mp.mpf(1 if sf else 0)
    if nc == 0:
        return (
            mp.gammainc(df / 2, x / 2, mp.inf, regularized=True)
            if sf
            else mp.gammainc(df / 2, 0, x / 2, regularized=True)
        )
    mu = nc / 2

    def term(j):
        w = mp.exp(j * mp.log(mu) - mu - mp.loggamma(j + 1))
        g = (
            mp.gammainc(df / 2 + j, x / 2, mp.inf, regularized=True)
            if sf
            else mp.gammainc(df / 2 + j, 0, x / 2, regularized=True)
        )
        return w * g

    return mp.nsum(term, [0, mp.inf], method="direct")


def _mp_ncbeta(a, b, nc, y, sf: bool = False):
    if y <= 0:
        return mp.mpf(1 if sf else 0)
    if y >= 1:
        return mp.mpf(0 if sf else 1)
    if nc == 0:
        return (
            mp.betainc(b, a, 0, 1 - y, regularized=True)
            if sf
            else mp.betainc(a, b, 0, y, regularized=True)
        )
    mu = nc / 2

    def term(j):
        w = mp.exp(j * mp.log(mu) - mu - mp.loggamma(j + 1))
        g = (
            mp.betainc(b, a + j, 0, 1 - y, regularized=True)
            if sf
            else mp.betainc(a + j, b, 0, y, regularized=True)
        )
        return w * g

    return mp.nsum(term, [0, mp.inf], method="direct")


def _mp_ncf(dfn, dfd, nc, x, sf: bool = False):
    if x <= 0:
        return mp.mpf(1 if sf else 0)
    y = dfn * x / (dfn * x + dfd)
    return _mp_ncbeta(dfn / 2, dfd / 2, nc, y, sf=sf)


def _mp_nct(df, nc, x, sf: bool = False):
    """Independent 60-digit mpmath evaluation of nct via mixture quadrature over chi_df."""
    if nc == 0:
        cdf, sf_fn = _cdf_sf("t", {"df": df})
        return sf_fn(x) if sf else cdf(x)
    if x == 0:
        return mp.erfc(-nc / mp.sqrt(2)) / 2 if sf else mp.erfc(nc / mp.sqrt(2)) / 2
    s_nu = mp.sqrt(df)
    log_norm = (1 - df / 2) * mp.log(2) - mp.loggamma(df / 2)
    inv_sqrt2 = 1 / mp.sqrt(2)

    def integrand(s):
        if s <= 0:
            return mp.mpf(0)
        z = x * s / s_nu - nc
        prob = mp.erfc(z * inv_sqrt2) / 2 if sf else mp.erfc(-z * inv_sqrt2) / 2
        return prob * mp.exp(log_norm + (df - 1) * mp.log(s) - s * s / 2)

    # Normalize so mp.quad's absolute tolerance yields 60-digit relative accuracy in deep tails.
    peak = integrand(s_nu)
    scale = 1 / peak if peak > 0 else mp.mpf(1)
    pts = [0]
    lo_b = max(mp.mpf(0), s_nu - 14)
    if lo_b > 0:
        pts.append(lo_b)
    pts += [s_nu, s_nu + 14, mp.inf]
    return mp.quad(lambda s: integrand(s) * scale, pts) / scale


def _mp_crit(fam: str, side: str, p, params: dict):
    """Central critical value in mpmath via monotone bisection (215 bits > 60 digits)."""
    cdf, sf = _cdf_sf(fam, params)
    F = cdf if side == "ppf" else sf
    sgn = 1 if side == "ppf" else -1
    if fam in ("norm", "t"):
        if side == "ppf" and p < 0.5:
            return -_mp_crit(fam, "isf", p, params)
        if side == "ppf" and p == 0.5:
            return mp.mpf(0)
        if side == "isf" and p > 0.5:
            return -_mp_crit(fam, "isf", 1 - p, params)
        lo, hi = mp.mpf(0), mp.mpf(1)
        while sgn * (F(hi) - p) < 0:
            lo, hi = hi, hi * 2
    else:
        lo, hi = mp.mpf(1), mp.mpf(1)
        while sgn * (F(lo) - p) > 0:
            hi, lo = lo, lo / 2
        while sgn * (F(hi) - p) < 0:
            lo, hi = hi, hi * 2
    for _ in range(215):
        mid = (lo + hi) / 2
        if sgn * (F(mid) - p) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _mp_power(fam: str, a: dict):
    es = mp.mpf(a["es"])
    alpha = mp.mpf(a["alpha"])
    if fam in ("ttest1", "ttest2"):
        n1 = mp.mpf(a["n"])
        if fam == "ttest1":
            df, n_eff = n1 - 1, n1
        else:
            n2 = n1 * mp.mpf(a["ratio"])
            df, n_eff = n1 + n2 - 2, n1 * n2 / (n1 + n2)
        nc = es * mp.sqrt(n_eff)
        alt = a["alternative"]
        if alt == "two-sided":
            c = _mp_crit("t", "isf", alpha / 2, {"df": df})
            return _mp_nct(df, nc, c, sf=True) + _mp_nct(df, nc, -c, sf=False)
        if alt == "larger":
            c = _mp_crit("t", "isf", alpha, {"df": df})
            return _mp_nct(df, nc, c, sf=True)
        c = _mp_crit("t", "ppf", alpha, {"df": df})
        return _mp_nct(df, nc, c, sf=False)
    if fam in ("ztest1", "ztest2"):
        n1 = mp.mpf(a["n"])
        if fam == "ztest1":
            n_eff = n1
        else:
            n2 = n1 * mp.mpf(a["ratio"])
            n_eff = n1 * n2 / (n1 + n2)
        nc = es * mp.sqrt(n_eff)
        alt = a["alternative"]
        cdf, sf = _cdf_sf("norm", {})
        if alt == "two-sided":
            c = _mp_crit("norm", "isf", alpha / 2, {})
            return sf(c - nc) + cdf(-c - nc)
        if alt == "larger":
            c = _mp_crit("norm", "isf", alpha, {})
            return sf(c - nc)
        c = _mp_crit("norm", "ppf", alpha, {})
        return cdf(c - nc)
    if fam == "anova":
        dfn, dfd = mp.mpf(a["k"] - 1), mp.mpf(a["n"] - a["k"])
        c = _mp_crit("f", "isf", alpha, {"dfn": dfn, "dfd": dfd})
        return _mp_ncf(dfn, dfd, es * es * a["n"], c, sf=True)
    if fam == "ftest":
        dfn, dfd = mp.mpf(a["dfn"]), mp.mpf(a["dfd"])
        c = _mp_crit("f", "isf", alpha, {"dfn": dfn, "dfd": dfd})
        return _mp_ncf(dfn, dfd, es * es * (dfn + dfd + a["ncc"]), c, sf=True)
    if fam == "gof":
        df = mp.mpf(a["bins"] - 1 - a["ddof"])
        c = _mp_crit("chi2", "isf", alpha, {"df": df})
        return _mp_ncx2(df, es * es * a["n"], c, sf=True)
    raise KeyError(fam)


def _mp_deriv(fam: str, fn: str, a: dict):
    """Independent 60-digit mpmath.diff oracle for Battery 6 derivative functions."""
    wrt = a["wrt"]
    if fam == "norm" and fn == "dlogpdf":
        loc, sc, x = mp.mpf(a["loc"]), mp.mpf(a["scale"]), mp.mpf(a["x"])

        def g_norm(lo_, sc_, x_):
            return -(((x_ - lo_) / sc_) ** 2) / 2 - mp.log(sc_) - mp.log(2 * mp.pi) / 2

        if wrt == "x":
            return mp.diff(lambda t: g_norm(loc, sc, t), x)
        if wrt == "loc":
            return mp.diff(lambda t: g_norm(t, sc, x), loc)
        return mp.diff(lambda t: g_norm(loc, t, x), sc)
    if fam == "norm" and fn in ("dcdf", "dsf"):
        x = mp.mpf(a["x"])
        f = (
            (lambda t: mp.erfc(-t / mp.sqrt(2)) / 2)
            if fn == "dcdf"
            else (lambda t: mp.erfc(t / mp.sqrt(2)) / 2)
        )
        return mp.diff(f, x)
    if fam == "norm" and fn == "dlogcdf":
        x = mp.mpf(a["x"])
        if x <= -1e4:
            # Asymptotic Mills ratio for huge |x| where mp.erfc(-x/sqrt(2)) is tiny
            return mp.diff(
                lambda t: (
                    -t * t / 2
                    - mp.log(-t)
                    - mp.log(2 * mp.pi) / 2
                    + mp.log(1 - 1 / (t * t) + 3 / (t**4) - 15 / (t**6) + 105 / (t**8))
                ),
                x,
            )
        return mp.diff(lambda t: mp.log(mp.erfc(-t / mp.sqrt(2)) / 2), x)
    if fam == "norm" and fn == "dppf":
        p = mp.mpf(a["p"])
        q = _mp_crit("norm", "ppf", p, {})
        # Inverse function theorem: d(Phi^-1)/dp = 1 / d(Phi)/dq
        return 1 / mp.diff(lambda t: mp.erfc(-t / mp.sqrt(2)) / 2, q)
    if fam == "t" and fn == "dlogpdf":
        df, loc, sc, x = mp.mpf(a["df"]), mp.mpf(a["loc"]), mp.mpf(a["scale"]), mp.mpf(a["x"])

        def g(nu_, lo_, sc_, x_):
            z = (x_ - lo_) / sc_
            return (
                mp.loggamma((nu_ + 1) / 2)
                - mp.loggamma(nu_ / 2)
                - mp.log(nu_ * mp.pi) / 2
                - mp.log(sc_)
                - (nu_ + 1) / 2 * mp.log1p(z * z / nu_)
            )

        if wrt == "df":
            return mp.diff(lambda t: g(t, loc, sc, x), df)
        if wrt == "x":
            return mp.diff(lambda t: g(df, loc, sc, t), x)
        return mp.diff(lambda t: g(df, loc, t, x), sc)
    if fam == "gamma" and fn == "dlogpdf":
        sh, sc, x = mp.mpf(a["shape"]), mp.mpf(a["scale"]), mp.mpf(a["x"])

        def g(s_, sc_, x_):
            return (s_ - 1) * mp.log(x_ / sc_) - x_ / sc_ - mp.loggamma(s_) - mp.log(sc_)

        if wrt == "shape":
            return mp.diff(lambda t: g(t, sc, x), sh)
        if wrt == "x":
            return mp.diff(lambda t: g(sh, sc, t), x)
        return mp.diff(lambda t: g(sh, t, x), sc)
    if fam == "chi2" and fn in ("dcdf", "dsf"):
        df, x = mp.mpf(a["df"]), mp.mpf(a["x"])

        def g_chi2(d_, x_):
            if fn == "dcdf":
                return mp.gammainc(d_ / 2, 0, x_ / 2, regularized=True)
            return mp.gammainc(d_ / 2, x_ / 2, mp.inf, regularized=True)

        if wrt == "x":
            return mp.diff(lambda t: g_chi2(df, t), x)
        return mp.diff(lambda t: g_chi2(t, x), df)
    if fam == "gamma" and fn == "dcdf":
        sh, sc, x = mp.mpf(a["shape"]), mp.mpf(a["scale"]), mp.mpf(a["x"])

        def g_gam(s_, x_):
            return mp.gammainc(s_, 0, x_ / sc, regularized=True)

        if wrt == "x":
            return mp.diff(lambda t: g_gam(sh, t), x)
        return mp.diff(lambda t: g_gam(t, x), sh)
    if fam == "beta" and fn == "dcdf":
        aa, bb, x = mp.mpf(a["a"]), mp.mpf(a["b"]), mp.mpf(a["x"])

        def g_beta(a_, b_, x_):
            return mp.betainc(a_, b_, 0, x_, regularized=True)

        if wrt == "x":
            return mp.diff(lambda t: g_beta(aa, bb, t), x)
        if wrt == "a":
            return mp.diff(lambda t: g_beta(t, bb, x), aa)
        return mp.diff(lambda t: g_beta(aa, t, x), bb)
    if fam == "gamma" and fn == "dsample":
        sh, x = mp.mpf(a["shape"]), mp.mpf(a["x"])
        dp_ds = mp.diff(lambda s_: mp.gammainc(s_, 0, x, regularized=True), sh)
        dp_dx = mp.diff(lambda t_: mp.gammainc(sh, 0, t_, regularized=True), x)
        return -dp_ds / dp_dx
    raise KeyError((fam, fn, wrt))


def check_row(row: dict) -> bool | None:
    """True when mpmath's value (or the sign test for a quantile) agrees with the row,
    False when it contradicts it, None when the row is outside this check's scope."""
    fam, fn = row["function"].split(".")
    a = decode_args(row["args"])
    lo, hi = row["lo"], row["hi"]
    big = any(isinstance(v, float) and abs(v) > 1e4 for k, v in a.items() if k not in "xp")
    if "wrt" in a:
        if fam in ("chi2", "gamma", "beta") and any(
            isinstance(v, float) and abs(v) > 500.0 for k, v in a.items() if k != "x"
        ):
            return None
        # For norm.dlogcdf at huge negative x, mp.diff at 60 dps uses the asymptotic expansion
        with mp.workdps(max(DPS, 80)):
            v = _mp_deriv(fam, fn, a)
        slack = max(SLACK * abs(v), mp.mpf(10) ** -55 if (lo == "0" and hi == "0") else mp.mpf(0))
        return (lo == "-inf" or v >= mp.mpf(lo) - slack) and (
            hi == "inf" or v <= mp.mpf(hi) + slack
        )
    if fn == "logpmf":
        k = a["k"]
        if fam == "binom":
            n, q = a["n"], mp.mpf(a["p"])
            v = mp.log(mp.binomial(n, k)) + k * mp.log(q) + (n - k) * mp.log1p(-q)
        else:
            mu = mp.mpf(a["mu"])
            v = mp.log(mp.exp(-mu) * mu**k / mp.factorial(k))
        return _inside(v, lo, hi)
    if fn in ("logcdf", "logsf") and not big:
        cdf, sf = _cdf_sf(fam, a)
        x = mp.mpf(a["x"])
        P, Q = (cdf(x), sf(x)) if fn == "logcdf" else (sf(x), cdf(x))
        return _inside(_log_probability(P, Q), lo, hi)
    if fn == "logpdf" and fam != "norm" and not big:
        return _inside(_logpdf(fam, a), lo, hi)
    if fam in ("gamma", "expon", "cauchy", "laplace") and not big:
        cdf, sf = _cdf_sf(fam, a)
        if fn in ("cdf", "sf"):
            return _inside((cdf if fn == "cdf" else sf)(mp.mpf(a["x"])), lo, hi)
        p = mp.mpf(a["p"])
        F = cdf if fn == "ppf" else sf
        sgn = 1 if fn == "ppf" else -1
        ok_lo = lo == "-inf" or sgn * (F(mp.mpf(lo)) - p) <= SLACK * p
        ok_hi = hi == "inf" or sgn * (F(mp.mpf(hi)) - p) >= -SLACK * p
        return ok_lo and ok_hi
    if fam in ("norm", "t", "chi2", "f", "beta"):
        if any(isinstance(v, float) and abs(v) > 1e4 for k, v in a.items() if k not in "xp"):
            return None
        if fam == "norm" and fn == "logpdf":
            loc, scale, x = (mp.mpf(a[k]) for k in ("loc", "scale", "x"))
            v = -(((x - loc) / scale) ** 2) / 2 - mp.log(scale) - mp.log(2 * mp.pi) / 2
            return _inside(v, lo, hi)
        cdf, sf = _cdf_sf(fam, a)
        if fn in ("cdf", "sf"):
            return _inside((cdf if fn == "cdf" else sf)(mp.mpf(a["x"])), lo, hi)
        # a quantile: the root lies in [lo, hi] iff the monotone function brackets p there
        p = mp.mpf(a["p"])
        F = cdf if fn == "ppf" else sf
        sgn = 1 if fn == "ppf" else -1
        ok_lo = lo == "-inf" or sgn * (F(mp.mpf(lo)) - p) <= SLACK * p
        ok_hi = hi == "inf" or sgn * (F(mp.mpf(hi)) - p) >= -SLACK * p
        return ok_lo and ok_hi
    if fam in ("ncx2", "ncf", "ncbeta", "nct"):
        nc_f = abs(float(a["nc"]))
        if (fam == "nct" and nc_f > 40.0) or (fam != "nct" and nc_f > 100.0) or big:
            return None
        if fam == "ncx2":
            df, nc = mp.mpf(a["df"]), mp.mpf(a["nc"])
            cdf = lambda x: _mp_ncx2(df, nc, x, sf=False)  # noqa: E731
            sf = lambda x: _mp_ncx2(df, nc, x, sf=True)  # noqa: E731
        elif fam == "ncf":
            dfn, dfd, nc = mp.mpf(a["dfn"]), mp.mpf(a["dfd"]), mp.mpf(a["nc"])
            cdf = lambda x: _mp_ncf(dfn, dfd, nc, x, sf=False)  # noqa: E731
            sf = lambda x: _mp_ncf(dfn, dfd, nc, x, sf=True)  # noqa: E731
        elif fam == "ncbeta":
            aa, bb, nc = mp.mpf(a["a"]), mp.mpf(a["b"]), mp.mpf(a["nc"])
            cdf = lambda x: _mp_ncbeta(aa, bb, nc, x, sf=False)  # noqa: E731
            sf = lambda x: _mp_ncbeta(aa, bb, nc, x, sf=True)  # noqa: E731
        else:
            df, nc = mp.mpf(a["df"]), mp.mpf(a["nc"])
            cdf = lambda x: _mp_nct(df, nc, x, sf=False)  # noqa: E731
            sf = lambda x: _mp_nct(df, nc, x, sf=True)  # noqa: E731
        if fn in ("cdf", "sf"):
            v = (cdf if fn == "cdf" else sf)(mp.mpf(a["x"]))
            return _inside(v, lo, hi)
        p = mp.mpf(a["p"])
        F = cdf if fn == "ppf" else sf
        sgn = 1 if fn == "ppf" else -1
        ok_lo = lo == "-inf" or sgn * (F(mp.mpf(lo)) - p) <= SLACK * p
        ok_hi = hi == "inf" or sgn * (F(mp.mpf(hi)) - p) >= -SLACK * p
        return ok_lo and ok_hi
    if fn == "power":
        es_f = abs(float(a["es"]))
        if fam in ("ttest1", "ttest2"):
            n_eff = (
                float(a["n"])
                if fam == "ttest1"
                else float(a["n"]) * float(a["ratio"]) / (1 + float(a["ratio"]))
            )
            if es_f * math.sqrt(n_eff) > 40.0 or a["n"] > 10000:
                return None
        elif fam in ("anova", "gof"):
            if es_f * es_f * float(a["n"]) > 100.0:
                return None
        elif (
            fam == "ftest"
            and es_f * es_f * (float(a["dfn"]) + float(a["dfd"]) + int(a["ncc"])) > 100.0
        ):
            return None
        return _inside(_mp_power(fam, a), lo, hi)
    if fam == "cp":
        n, k = a["n"], a["k"]
        half = (1 - mp.mpf(a["level"])) / 2 if "level" in a else mp.mpf(a["alpha"]) / 2
        if row["kind"] == "exact":
            return (fn == "lower" and k == 0 and lo == hi == "0") or (
                fn == "upper" and k == n and lo == hi == "1e0"
            )
        if fn == "lower":  # P(X >= k | p) = I_p(k, n-k+1), increasing in p
            G = lambda q: mp.betainc(k, n - k + 1, 0, q, regularized=True)  # noqa: E731
        else:  # P(X <= k | p) = I_{1-p}(n-k, k+1), decreasing in p
            G = lambda q: -mp.betainc(n - k, k + 1, 0, 1 - q, regularized=True)  # noqa: E731
            half = -half
        return G(mp.mpf(lo)) <= half + SLACK * abs(half) and G(mp.mpf(hi)) >= half - SLACK * abs(
            half
        )
    if fam == "binom":
        n, p, k = a["n"], mp.mpf(a["p"]), a["k"]
        if k >= n:
            return _inside(mp.mpf(fn == "cdf"), lo, hi)
        if fn == "cdf":  # P(X <= k) = I_{1-p}(n-k, k+1)
            return _inside(mp.betainc(n - k, k + 1, 0, 1 - p, regularized=True), lo, hi)
        return _inside(mp.betainc(k + 1, n - k, 0, p, regularized=True), lo, hi)  # P(X > k)
    if fam == "fisher":
        t = [int(v) for v in a["table"].split(",")]
        r1, c1, n = t[0] + t[1], t[0] + t[2], sum(t)
        xs = range(max(0, c1 - (n - r1)), min(r1, c1) + 1)
        w = {x: mp.binomial(r1, x) * mp.binomial(n - r1, c1 - x) for x in xs}
        obs = w[t[0]]
        alt = a["alternative"]
        sel = [x for x in xs if (x <= t[0] if alt == "less" else x >= t[0] if alt == "greater"
                                 else w[x] <= obs * (1 + mp.mpf(10) ** -40))]  # fmt: skip
        return _inside(mp.fsum(w[x] for x in sel) / mp.binomial(n, c1), lo, hi)
    if fam == "wilcoxon" and a["n"] <= 15:
        v = _brute_wilcoxon(a["n"], a["w"], a["alternative"])
        return _inside(mp.mpf(v.numerator) / v.denominator, lo, hi)
    if fam == "mannwhitney" and a["m"] + a["n"] <= 15:
        v = _brute_mwu(a["m"], a["n"], a["u"], a["alternative"])
        return _inside(mp.mpf(v.numerator) / v.denominator, lo, hi)
    return None


def _sample() -> list[tuple[str, dict]]:
    out = []
    for table in TABLES:
        for path in sorted((ROOT / "vectors" / table).glob("*.csv")):
            with open(path, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rng = random.Random(f"oracle:{table}/{path.name}")
            out += [(f"{table}/{path.name}", r) for r in rng.sample(rows, min(PER_FILE, len(rows)))]
    return out


def test_sampled_rows_contain_mpmath_values():
    checked = 0
    bad = []
    with mp.workdps(DPS):
        for name, row in _sample():
            ok = check_row(row)
            if ok is None:
                continue
            checked += 1
            if not ok:
                bad.append(f"{name}: {row['id']} [{row['lo']}, {row['hi']}]")
    assert not bad, "\n".join(bad)
    assert checked >= 200


def test_check_row_rejects_a_wrong_enclosure():
    """The check has teeth: a row nudged off the truth fails it."""
    # the truth is 0.52660153144365064...; PyTorch's CPU value 0.5266015310735 lies outside
    row = {"function": "chi2.cdf", "args": "df=0x1.9p+5;x=0x1.9p+5", "kind": "certified",
           "lo": "5.266015310735e-1", "hi": "5.266015310736e-1"}  # fmt: skip
    with mp.workdps(DPS):
        assert check_row(row) is False
        row["lo"], row["hi"] = "5.2660153144365e-1", "5.2660153144366e-1"
        assert check_row(row) is True
        quantile = {"function": "chi2.ppf", "args": "df=0x1.9p+5;p=0x1p-1", "kind": "certified",
                    "lo": "4.94e1", "hi": "4.95e1"}  # fmt: skip
        assert check_row(quantile) is False  # the median of chi2(50) is 49.33...
        quantile["lo"], quantile["hi"] = "4.93e1", "4.94e1"
        assert check_row(quantile) is True


@pytest.mark.parametrize(
    "s,z", [(0.05, 0.01), (0.5, 0.3), (3.0, 2.0), (25.0, 25.0), (5e5, 0.999 * 5e5), (1e3, 990.0)]
)
def test_gamma_series_and_gamma_upper_sum_to_one(s, z):
    """DESIGN 2.2: the chi-square lower-tail series P and Arb's gamma_upper Q satisfy
    P + Q - 1 = 0 (the ball contains 0) and the ball is tight."""
    with precision(256):
        P = continuous.gamma_p_series(arb(s), arb(z))
        Q = arb(z).gamma_upper(arb(s), regularized=1)
        d = P + Q - 1
        assert d.contains(0)
        lo, hi = arb_to_fraction(d)
        assert hi - lo < Fraction(1, 10**40)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 20, 30])
@pytest.mark.parametrize("d", [0.5, 0.55, 0.6, 0.75, 0.9, 0.99])
def test_ks_durbin_and_birnbaum_tingey_agree(n, d):
    """DESIGN 2.5: for d >= 1/2 both Durbin's matrix formula and the Birnbaum-Tingey sum
    apply; they give the same rational."""
    df = Fraction(d)
    if math.floor(n * df) * 2 + 1 > exact.DURBIN_MAX_DIM:
        pytest.skip("Durbin matrix too large")
    assert exact._durbin(n, df) == 1 - 2 * exact._smirnov_sf(n, df)


def test_named_dists_stress_rows_match_mpmath():
    """Every named battery 4 stress row is committed in dists-binary64.csv and contains
    mpmath's 60-digit evaluation."""
    path = ROOT / "vectors" / "statcensus-v2" / "dists-binary64.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    with mp.workdps(DPS):
        for df in (1e6, 1e8, 1e10):
            r = rows[f"t.logpdf(df={df!r};x=0.0)"]
            n = mp.mpf(df)
            v = mp.loggamma((n + 1) / 2) - mp.loggamma(n / 2) - mp.log(n * mp.pi) / 2
            assert _inside(v, r["lo"], r["hi"]), r["id"]
        for pid in (
            "norm.logcdf(x=-40.0)",
            "expon.cdf(scale=1.0;x=1e-08)",
            "expon.cdf(scale=1.0;x=1e-12)",
            "cauchy.cdf(loc=0.0;scale=1.0;x=-100000000.0)",
        ):
            assert check_row(rows[pid]) is True, pid
        for mu in (1e4, 1e8):
            k = int(mu)
            r = rows[f"poisson.logpmf(mu={mu!r};k={k})"]
            m = mp.mpf(mu)
            v = k * mp.log(m) - m - mp.loggamma(k + 1)
            assert _inside(v, r["lo"], r["hi"]), r["id"]


def test_battery5_all_functions_match_60_digit_mpmath():
    """60-digit mpmath oracle check across all 21 Battery 5 functions (14 noncentral +
    7 power calculators), including scipy#25470, scipy#26188, and small-power cancellation."""
    from statcensus.enclose import enclose_point
    from statcensus.points import parse_id
    from statcensus.vectors import make_vector

    pids = [
        "ncx2.cdf(df=5.0;nc=10.0;x=12.0)",
        "ncx2.sf(df=5.0;nc=10.0;x=25.0)",
        "ncx2.ppf(df=5.0;nc=10.0;p=0.95)",
        "ncx2.isf(df=5.0;nc=10.0;p=0.01)",
        "ncf.cdf(dfn=2.0;dfd=20.0;nc=10.0;x=5.0)",
        "ncf.sf(dfn=1.0;dfd=7.0;nc=0.0;x=5.591447851220728)",  # scipy#26188
        "ncf.ppf(dfn=2.0;dfd=20.0;nc=10.0;p=0.5)",
        "ncf.isf(dfn=2.0;dfd=20.0;nc=10.0;p=0.05)",
        "nct.cdf(df=5.0;nc=3.0;x=2.0)",
        "nct.sf(df=5.0;nc=-3.0;x=1.5)",
        "nct.cdf(df=36927.726327192555;nc=22.657510627430774;x=-1.9600282275330887)",  # scipy#25470
        "nct.ppf(df=5.0;nc=3.0;p=0.05)",
        "nct.isf(df=5.0;nc=-3.0;p=0.95)",
        "ncbeta.cdf(a=2.0;b=5.0;nc=10.0;x=0.6)",
        "ncbeta.sf(a=2.0;b=5.0;nc=10.0;x=0.6)",
        "ttest1.power(es=-0.5;n=100;alpha=5e-08;alternative=larger)",
        "ttest1.power(es=0.5;n=30;alpha=0.05;alternative=two-sided)",
        "ttest2.power(es=0.5;n=20;ratio=2.0;alpha=0.05;alternative=two-sided)",
        "ztest1.power(es=0.5;n=100;alpha=5e-08;alternative=larger)",
        "ztest2.power(es=0.5;n=50;ratio=0.5;alpha=0.05;alternative=two-sided)",
        "anova.power(es=0.4;n=50;k=5;alpha=0.01)",
        "ftest.power(es=0.4;dfn=4.0;dfd=45.0;ncc=1;alpha=0.01)",
        "gof.power(es=0.3;n=100;bins=5;ddof=1;alpha=0.05)",
    ]
    with mp.workdps(DPS):
        for pid in pids:
            pt = parse_id(pid)
            v = make_vector(pt, "binary64", enclose_point(pt))
            row = {"function": v.function, "args": v.args, "kind": v.kind, "lo": v.lo, "hi": v.hi}
            if pid.startswith("nct.cdf(df=36927"):
                # Directly check scipy#25470 via mpmath mixture quadrature (df > 1e4 bypasses big)
                a = decode_args(v.args)
                val = _mp_nct(mp.mpf(a["df"]), mp.mpf(a["nc"]), mp.mpf(a["x"]), sf=False)
                assert _inside(val, v.lo, v.hi), (pid, val, v.lo, v.hi)
            else:
                assert check_row(row) is True, (pid, v.lo, v.hi)


def test_battery6_all_functions_match_60_digit_mpmath():
    """60-digit mpmath.diff oracle across every Battery 6 derivative function and wrt argument,
    including named stress rows (norm.dlogcdf -2^30, t.dlogpdf df=1e8, chi2.dcdf df=1e4)."""
    from statcensus.enclose import enclose_point
    from statcensus.points import parse_id
    from statcensus.vectors import make_vector

    pids = [
        "norm.dlogpdf(loc=-3.5;scale=0.25;x=-2.75;wrt=x)",
        "norm.dlogpdf(loc=-3.5;scale=0.25;x=-2.75;wrt=loc)",
        "norm.dlogpdf(loc=-3.5;scale=0.25;x=-2.75;wrt=scale)",
        "norm.dlogpdf(loc=0.0;scale=1.0;x=0.0;wrt=x)",
        "norm.dcdf(x=-2.0;wrt=x)",
        "norm.dsf(x=2.0;wrt=x)",
        "norm.dlogcdf(x=-10.0;wrt=x)",
        "norm.dlogcdf(x=-1073741824.0;wrt=x)",  # -2^30 (pytorch#205654)
        "norm.dppf(p=0.05;wrt=p)",
        "norm.dppf(p=1e-20;wrt=p)",
        "t.dlogpdf(df=5.0;loc=-2.5;scale=0.5;x=-1.0;wrt=df)",
        "t.dlogpdf(df=5.0;loc=-2.5;scale=0.5;x=-1.0;wrt=x)",
        "t.dlogpdf(df=5.0;loc=-2.5;scale=0.5;x=-1.0;wrt=scale)",
        "t.dlogpdf(df=100000000.0;loc=0.0;scale=1.0;x=1.0;wrt=df)",
        "gamma.dlogpdf(shape=2.5;scale=4.0;x=6.0;wrt=shape)",
        "gamma.dlogpdf(shape=2.5;scale=4.0;x=6.0;wrt=x)",
        "gamma.dlogpdf(shape=2.5;scale=4.0;x=6.0;wrt=scale)",
        "chi2.dcdf(df=10.0;x=12.0;wrt=x)",
        "chi2.dcdf(df=10.0;x=12.0;wrt=df)",
        "chi2.dsf(df=10.0;x=12.0;wrt=x)",
        "chi2.dsf(df=10.0;x=12.0;wrt=df)",
        "gamma.dcdf(shape=2.5;scale=4.0;x=10.0;wrt=x)",
        "gamma.dcdf(shape=2.5;scale=4.0;x=10.0;wrt=shape)",
        "beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=x)",
        "beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=a)",
        "beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=b)",
        "beta.dcdf(a=5.0;b=2.0;x=0.9;wrt=a)",
        "beta.dcdf(a=5.0;b=2.0;x=0.9;wrt=b)",
        "gamma.dsample(shape=2.5;x=3.0;wrt=shape)",
    ]
    with mp.workdps(DPS):
        for pid in pids:
            pt = parse_id(pid)
            v = make_vector(pt, "binary64", enclose_point(pt))
            row = {"function": v.function, "args": v.args, "kind": v.kind, "lo": v.lo, "hi": v.hi}
            assert check_row(row) is True, (pid, v.lo, v.hi)
        # Also verify chi2.dcdf(df=1e4;x=1e4;wrt=df) directly via mpmath.diff
        pt = parse_id("chi2.dcdf(df=10000.0;x=10000.0;wrt=df)")
        v = make_vector(pt, "binary64", enclose_point(pt))
        with mp.workdps(80):
            val = _mp_deriv("chi2", "dcdf", decode_args(v.args))
        assert _inside(val, v.lo, v.hi), (pt.id, val, v.lo, v.hi)
