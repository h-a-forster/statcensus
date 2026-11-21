"""Battery 4: distribution objects (docs/DESIGN.md section 9).

Log tails, log densities and the families beyond battery 1 (gamma with a scale, exponential,
Cauchy, Laplace, binomial and Poisson log pmfs). Every value is an Arb ball at the exact
input; nothing here reads a target.

Log tails are the log of the existing CDF/SF ball, never the ``[0, 2^-1100]`` shortcut of
:func:`continuous.value`: Arb exponents are unbounded, so ``log P`` is a real number with
relative digits even where ``P`` underflows every format. When the probability is above
1/2 the log is ``log1p(-Q)`` of the complementary tail ``Q``, so it keeps relative digits
near 0 as well.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

from flint import arb

from statcensus.enclose import continuous as C
from statcensus.enclose.arbutil import (
    BASE_PREC,
    MAX_PREC,
    EnclosureError,
    arb_to_fraction,
    precision,
    rational_ball,
)
from statcensus.enclose.continuous import Enclosure


def _ball(f: Callable[[], arb], rel_width: float, what: str) -> tuple[arb, int]:
    """``f()`` at doubling precision until its relative radius is at most ``rel_width``;
    the last finite ball (a valid enclosure, however wide) when that is never reached."""
    prec, last = BASE_PREC, None
    while prec <= MAX_PREC:
        with precision(prec):
            v = f()
            if v.is_finite():
                last = (v, prec)
                if v.is_exact() or v.rad() <= abs(v.mid()) * arb(rel_width):
                    break
        prec *= 2
    if last is None:
        raise EnclosureError(f"{what}: no finite ball")
    return last


def _enclosure(f: Callable[[], arb], rel_width: float, method: str, what: str) -> Enclosure:
    """The ball as exact endpoints. A value certainly within 2^-1100 of 0 (``logcdf`` far
    in the upper tail is ``log1p(-Q)`` with ``Q`` as small as 10^-2000000) is stored as
    ``[-2^-1100, 0]``, ``[0, 2^-1100]`` or both: every format rounds it to 0 or a
    subnormal, and its exact endpoints would be megabit rationals."""
    v, prec = _ball(f, rel_width, what)
    tiny = arb(2) ** -1100
    if v > -tiny and v < tiny:
        lo = Fraction(0) if v >= 0 else -C.TINY
        hi = Fraction(0) if v <= 0 else C.TINY
        return Enclosure(lo, hi, f"{method};within-2^-1100-of-0", prec)
    lo, hi = arb_to_fraction(v)
    return Enclosure(lo, hi, method, prec)


def _pos(name: str, v: float) -> float:
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and positive, got {v!r}")
    return v


# ------------------------------------------------------------------------------ log tails

#: From here on the normal tails use the asymptotic series: Arb's erfc returns no finite
#: ball at x = 1e10 (python-flint 0.8.0).
NORM_ASYMPTOTIC_X = 1e6
NORM_ASYMPTOTIC_TERMS = 10


def norm_upper_tail_asymptotic(x: arb) -> arb:
    """Q(x) = P(Z > x) for x >= NORM_ASYMPTOTIC_X: ``erfc(x/sqrt 2)/2 = exp(-x^2/2) /
    (x sqrt(2 pi)) * sum_m (-1)^m (2m-1)!! / x^(2m)`` (DLMF 7.12.1). For real arguments the
    remainder after N terms has the sign of, and is at most, the first omitted term (DLMF
    7.12(ii)); its magnitude is added to the ball's radius."""
    if not x >= NORM_ASYMPTOTIC_X:
        raise ValueError("asymptotic normal tail used below its threshold")
    w = 1 / (x * x)
    total, term = arb(1), arb(1)
    for m in range(1, NORM_ASYMPTOTIC_TERMS):
        term = -term * (2 * m - 1) * w
        total += term
    nxt = abs(term * (2 * NORM_ASYMPTOTIC_TERMS - 1) * w)
    total += arb(0, nxt.upper())
    return (-x * x / 2).exp() / (x * (2 * arb.pi()).sqrt()) * total


def _norm_cdf_big(x: arb) -> arb:
    return norm_upper_tail_asymptotic(-x) if x < 0 else 1 - norm_upper_tail_asymptotic(x)


def _norm_sf_big(x: arb) -> arb:
    return _norm_cdf_big(-x)


def log_tail(family: str, function: str, x: float, params: dict[str, float], rel_width: float):
    """``logcdf`` or ``logsf`` of a battery 1 family (or ``gamma`` with unit scale)."""
    cdf, sf, _, label, _ = C.FAMILIES[family]
    vals = C._check_params(family, params)
    if function not in ("logcdf", "logsf"):
        raise ValueError(f"function must be logcdf or logsf, got {function!r}")
    if family == "norm" and abs(x) >= NORM_ASYMPTOTIC_X:
        cdf, sf, label = _norm_cdf_big, _norm_sf_big, "erfc-asymptotic"
    near, far = (cdf, sf) if function == "logcdf" else (sf, cdf)
    with precision(BASE_PREC):
        if near(arb(x), *[arb(v) for v in vals]).is_zero():  # x at or past the support's end
            return Enclosure(None, -C.X_MAX, f"arb:{label};log-of-0", 0)

    def f() -> arb:
        args = [arb(x), *[arb(v) for v in vals]]
        w = far(*args)
        if w.is_finite() and w < arb(1) / 2:
            return (-w).log1p()
        return near(*args).log()

    return _enclosure(f, rel_width, f"arb:{label};log", f"{family}.{function}")


# --------------------------------------------------------------------------- log densities


def _lbeta(a: arb, b: arb) -> arb:
    return a.lgamma() + b.lgamma() - (a + b).lgamma()


def logpdf(family: str, p: dict, rel_width: float) -> Enclosure:
    """Closed-form log densities (t, chi2, f, beta, gamma with a scale)."""
    x = float(p["x"])
    if not math.isfinite(x):
        raise ValueError(f"x must be finite, got {x!r}")
    if family == "t":
        nu = _pos("df", float(p["df"]))

        def f() -> arb:
            n, z = arb(nu), arb(x)
            c = ((n + 1) / 2).lgamma() - (n / 2).lgamma() - (n * arb.pi()).log() / 2
            return c - (n + 1) / 2 * (z * z / n).log1p()
    elif family == "chi2":
        k = _pos("df", float(p["df"]))
        _pos("x", x)

        def f() -> arb:
            s, z = arb(k) / 2, arb(x)
            return (s - 1) * z.log() - z / 2 - s * arb(2).log() - s.lgamma()
    elif family == "f":
        d1, d2 = _pos("dfn", float(p["dfn"])), _pos("dfd", float(p["dfd"]))
        _pos("x", x)

        def f() -> arb:
            a, b, z = arb(d1), arb(d2), arb(x)
            num = a * (a * z).log() + b * b.log() - (a + b) * (a * z + b).log()
            return num / 2 - z.log() - _lbeta(a / 2, b / 2)
    elif family == "beta":
        a0, b0 = _pos("a", float(p["a"])), _pos("b", float(p["b"]))
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"beta: x must be in [0, 1], got {x!r}")
        if x in (0.0, 1.0):  # an end of the support (a lower-format input rounded onto it)
            e = a0 if x == 0.0 else b0
            if e != 1.0:
                if e > 1.0:
                    return Enclosure(None, -C.X_MAX, "arb:closed-form;log-of-0", 0)
                return Enclosure(C.X_MAX, None, "arb:closed-form;log-of-inf", 0)

        def f() -> arb:  # a term with exponent 0 is dropped: it is 0, also at x = 0 or 1
            a, b, z = arb(a0), arb(b0), arb(x)
            v = -_lbeta(a, b)
            if a0 != 1.0:
                v += (a - 1) * z.log()
            if b0 != 1.0:
                v += (b - 1) * (-z).log1p()
            return v
    elif family == "gamma":
        s0, sc = _pos("shape", float(p["shape"])), _pos("scale", float(p["scale"]))
        zq = Fraction(_pos("x", x)) / Fraction(sc)

        def f() -> arb:
            s, z = arb(s0), rational_ball(zq)
            return (s - 1) * z.log() - z - s.lgamma() - arb(sc).log()
    else:
        raise ValueError(f"no logpdf for {family}")
    return _enclosure(f, rel_width, "arb:closed-form;log", f"{family}.logpdf")


# ------------------------------------------------------------------------- gamma(shape, scale)


def _gamma_z(p: dict) -> tuple[float, float]:
    """(shape, x / scale): the scale is a power of two in the sets (so that APIs taking the
    rate 1/scale receive the same number), which makes ``x / scale`` an exact double."""
    s, sc = _pos("shape", float(p["shape"])), _pos("scale", float(p["scale"]))
    z = float(p["x"]) / sc
    if Fraction(z) != Fraction(float(p["x"])) / Fraction(sc):
        raise ValueError("x / scale is not exact: the scale must be a power of two")
    return s, z


def gamma(fn: str, p: dict, value_rel: float) -> Enclosure:
    """cdf, sf, logcdf, logsf of Gamma(shape, scale) at ``x``: unit scale at ``x / scale``."""
    s, z = _gamma_z(p)
    if fn in ("cdf", "sf"):
        return C.value("gamma", fn, z, {"shape": s}, value_rel)
    if fn in ("logcdf", "logsf"):
        return log_tail("gamma", fn, z, {"shape": s}, value_rel)
    raise ValueError(f"no enclosure for gamma.{fn}")


# ----------------------------------------------------- exponential, Cauchy, Laplace


def _z(p: dict) -> Fraction:
    loc = Fraction(float(p.get("loc", 0.0)))
    scale = Fraction(_pos("scale", float(p["scale"])))
    return (Fraction(float(p["x"])) - loc) / scale


def expon(fn: str, p: dict, rel_width: float) -> Enclosure:
    """Exponential with ``scale`` (rate 1/scale): cdf ``-expm1(-z)``, sf ``exp(-z)``,
    logcdf ``log(-expm1(-z))``, ppf ``-scale log1p(-p)``."""
    sc = _pos("scale", float(p["scale"]))
    if fn == "ppf":
        q = float(p["p"])
        if not 0.0 < q < 1.0:
            raise ValueError(f"p must be in (0, 1), got {q!r}")
        return _enclosure(lambda: -arb(sc) * (-arb(q)).log1p(), rel_width, "arb:log1p", "expon")
    zq = _z(p)
    if zq <= 0:
        raise ValueError("x must be positive")

    def f() -> arb:
        z = rational_ball(zq)
        if fn == "cdf":
            return -(-z).expm1()
        if fn == "sf":
            return (-z).exp()
        if fn == "logcdf":
            return (-(-z).expm1()).log()
        raise ValueError(f"no enclosure for expon.{fn}")

    return _enclosure(f, rel_width, "arb:expm1", f"expon.{fn}")


def _cauchy_lower(z: arb) -> arb:
    """P(X <= z) for z < 0: atan(-1/z) / pi (no cancellation against 1/2)."""
    return (-1 / z).atan() / arb.pi()


def cauchy(fn: str, p: dict, rel_width: float) -> Enclosure:
    loc, sc = float(p["loc"]), _pos("scale", float(p["scale"]))
    if fn == "ppf":
        q = float(p["p"])
        if not 0.0 < q < 1.0:
            raise ValueError(f"p must be in (0, 1), got {q!r}")

        def g() -> arb:
            if q == 0.5:
                return arb(loc)
            if q < 0.5:  # loc - scale cot(pi p)
                return arb(loc) - arb(sc) / (arb.pi() * arb(q)).tan()
            return arb(loc) + arb(sc) / (arb.pi() * (1 - arb(q))).tan()

        return _enclosure(g, rel_width, "arb:tan", "cauchy.ppf")
    zq = _z(p)

    if fn not in ("cdf", "sf"):
        raise ValueError(f"no enclosure for cauchy.{fn}")
    s = zq if fn == "cdf" else -zq

    def f() -> arb:
        if s == 0:
            return arb(1) / 2
        z = rational_ball(s)
        return _cauchy_lower(z) if s < 0 else 1 - _cauchy_lower(-z)

    return _enclosure(f, rel_width, "arb:atan", f"cauchy.{fn}")


def laplace(fn: str, p: dict, rel_width: float) -> Enclosure:
    loc, sc = float(p["loc"]), _pos("scale", float(p["scale"]))
    if fn == "ppf":
        q = float(p["p"])
        if not 0.0 < q < 1.0:
            raise ValueError(f"p must be in (0, 1), got {q!r}")

        def g() -> arb:
            if q <= 0.5:
                return arb(loc) + arb(sc) * (2 * arb(q)).log()
            return arb(loc) - arb(sc) * (2 * (1 - arb(q))).log()

        return _enclosure(g, rel_width, "arb:log", "laplace.ppf")
    zq = _z(p)
    if fn not in ("cdf", "sf"):
        raise ValueError(f"no enclosure for laplace.{fn}")
    s = zq if fn == "cdf" else -zq

    def f() -> arb:
        z = rational_ball(s)
        return z.exp() / 2 if s <= 0 else 1 - (-z).exp() / 2

    return _enclosure(f, rel_width, "arb:exp", f"laplace.{fn}")


# ------------------------------------------------------------------------------ discrete


def logpmf(family: str, p: dict, rel_width: float) -> Enclosure:
    """``binom.logpmf`` (``log C(n, k) + k log p + (n - k) log1p(-p)`` at the exact double p)
    and ``poisson.logpmf`` (``k log mu - mu - lgamma(k + 1)``)."""
    k = int(p["k"])
    if family == "binom":
        n, q = int(p["n"]), float(p["p"])
        if not (0 <= k <= n and 0.0 < q < 1.0):
            raise ValueError("need 0 <= k <= n and 0 < p < 1")

        def f() -> arb:
            return arb.bin_uiui(n, k).log() + k * arb(q).log() + (n - k) * (-arb(q)).log1p()
    elif family == "poisson":
        mu = _pos("mu", float(p["mu"]))
        if k < 0:
            raise ValueError("k must be non-negative")

        def f() -> arb:
            return k * arb(mu).log() - arb(mu) - arb(k + 1).lgamma()
    else:
        raise ValueError(f"no logpmf for {family}")
    return _enclosure(f, rel_width, "arb:lgamma;log", f"{family}.logpmf")
