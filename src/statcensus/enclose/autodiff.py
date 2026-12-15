"""Battery 6: certified derivatives for autodiff (docs/DESIGN.md).

Every value is an exact rational or a certified Arb ball at the exact input; nothing here
imports a target library.

Closed forms cover ``norm.dlogpdf``, ``norm.dcdf``, ``norm.dsf``, ``norm.dlogcdf`` (using the
asymptotic Mills-ratio series ``u / S(u)`` for large negative ``x``, so ``exp(-x^2/2)`` cancels
identically and ``x = -2^30`` or ``-2^35`` encloses to 40+ digits), ``norm.dppf``,
``t.dlogpdf`` (via ``arb.digamma`` at escalating precision, avoiding large-``df`` cancellation),
``gamma.dlogpdf``, and ``x``-derivatives (PDFs) of ``chi2``, ``gamma`` and ``beta`` CDFs/SFs.

Parameter derivatives (``chi2.dcdf``/``chi2.dsf`` w.r.t. ``df``, ``gamma.dcdf`` w.r.t.
``shape``, ``beta.dcdf`` w.r.t. ``a`` and ``b``, and ``gamma.dsample`` implicit
reparameterisation w.r.t. ``shape``) use length-2 ``flint.arb_series`` jets over convergent
power series with explicit, mathematically rigorous tail bounds added to both jet coefficients.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

from flint import arb, arb_series, ctx

from statcensus.enclose import continuous as C
from statcensus.enclose.arbutil import (
    BASE_PREC,
    MAX_PREC,
    EnclosureError,
    arb_to_fraction,
    ball,
    precision,
    rational_ball,
)
from statcensus.enclose.continuous import Enclosure

#: Highest working precision for derivatives with cancellation (large df or upper gamma tail).
JET_MAX_PREC = 4096
#: Threshold for the asymptotic Mills-ratio series in ``norm.dlogcdf`` (exact alternating
#: remainder bound DLMF 7.12(ii): at u = 1e4 with 12 terms, |R_12| < 23!! * 1e-96 < 1e-84).
MILLS_ASYMPTOTIC_X = 1e4
MILLS_ASYMPTOTIC_TERMS = 12


def _pos(name: str, v: float) -> float:
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {v!r}")
    return v


def _finite(name: str, v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _exact(v: Fraction) -> Enclosure:
    return Enclosure(v, v, "exact:closed-form", 0, "exact")


def _ball(
    f: Callable[[], arb],
    rel_width: float,
    what: str,
    *,
    base_prec: int = BASE_PREC,
    max_prec: int = MAX_PREC,
) -> tuple[arb, int]:
    """Evaluate ``f()`` at doubling precision until relative radius <= ``rel_width`` (or
    certainly within ``2^-1100`` of 0)."""
    prec, last = base_prec, None
    tiny = arb(2) ** -1100
    while prec <= max_prec:
        with precision(prec):
            v = f()
            if v.is_finite():
                last = (v, prec)
                if v.is_exact() or v.rad() <= abs(v.mid()) * arb(rel_width):
                    break
                if v > -tiny and v < tiny:
                    break
        prec *= 2
    if last is None:
        raise EnclosureError(f"{what}: no finite ball")
    return last


def _enclosure(
    f: Callable[[], arb],
    rel_width: float,
    method: str,
    what: str,
    *,
    base_prec: int = BASE_PREC,
    max_prec: int = MAX_PREC,
) -> Enclosure:
    v, prec = _ball(f, rel_width, what, base_prec=base_prec, max_prec=max_prec)
    with precision(prec):
        tiny = arb(2) ** -1100
        if v > -tiny and v < tiny:
            lo = Fraction(0) if v >= 0 else -C.TINY
            hi = Fraction(0) if v <= 0 else C.TINY
            return Enclosure(lo, hi, f"{method};within-2^-1100-of-0", prec)
        lo, hi = arb_to_fraction(v)
    return Enclosure(lo, hi, method, prec)


# ------------------------------------------------------------------ normal closed forms


def norm_mills_inverse_asymptotic(u: arb) -> arb:
    """``phi(-u) / Phi(-u) = u / S(u)`` for ``u >= MILLS_ASYMPTOTIC_X``, where
    ``S(u) = sum_{m=0}^{M-1} (-1)^m (2m-1)!! / u^(2m) + R_M(u)`` and by DLMF 7.12(ii)
    ``|R_M(u)| <= (2M-1)!! / u^(2M)``. The ``exp(-u^2/2) / sqrt(2 pi)`` factor cancels
    identically, so arbitrary magnitudes (``u = 2^30``, ``2^35``) enclose without overflow."""
    if not u >= MILLS_ASYMPTOTIC_X:
        raise ValueError("asymptotic Mills ratio used below its threshold")
    w = 1 / (u * u)
    total, term = arb(1), arb(1)
    for m in range(1, MILLS_ASYMPTOTIC_TERMS):
        term = -term * (2 * m - 1) * w
        total += term
    nxt = abs(term * (2 * MILLS_ASYMPTOTIC_TERMS - 1) * w)
    total += arb(0, nxt.upper())
    return u / total


def norm_dlogpdf(p: dict, rel_width: float) -> Enclosure:
    """Exact rational derivatives of ``Normal(loc, scale).logpdf(x)`` w.r.t. x, loc, scale."""
    del rel_width
    loc = Fraction(_finite("loc", float(p["loc"])))
    scale = Fraction(_pos("scale", float(p["scale"])))
    x = Fraction(_finite("x", float(p["x"])))
    wrt = str(p["wrt"])
    z = (x - loc) / scale
    if wrt == "x":
        return _exact(-z / scale)
    if wrt == "loc":
        return _exact(z / scale)
    if wrt == "scale":
        return _exact((z * z - 1) / scale)
    raise ValueError(f"norm.dlogpdf: unsupported wrt={wrt!r}")


def norm_dcdf_or_sf(fn: str, p: dict, rel_width: float) -> Enclosure:
    """``d/dx Phi(x) = +phi(x)`` and ``d/dx (1 - Phi(x)) = -phi(x)``."""
    x = _finite("x", float(p["x"]))
    wrt = str(p["wrt"])
    if wrt != "x":
        raise ValueError(f"norm.{fn}: unsupported wrt={wrt!r}")
    sgn = 1 if fn == "dcdf" else -1
    if abs(x) >= 40.0:
        # exp(-40^2 / 2) / sqrt(2 pi) < exp(-800) / 2.5 < 2^-1155 < 2^-1100
        lo, hi = (Fraction(0), C.TINY) if sgn > 0 else (-C.TINY, Fraction(0))
        return Enclosure(lo, hi, "arb:closed-form;within-2^-1100-of-0", 0)

    def f() -> arb:
        xa = arb(x)
        return sgn * (-xa * xa / 2).exp() / (2 * arb.pi()).sqrt()

    return _enclosure(f, rel_width, "arb:closed-form", f"norm.{fn}")


def norm_dlogcdf(p: dict, rel_width: float) -> Enclosure:
    """``d/dx log Phi(x) = phi(x) / Phi(x)`` for all finite ``x`` (including ``x = -2^30``)."""
    x = _finite("x", float(p["x"]))
    wrt = str(p["wrt"])
    if wrt != "x":
        raise ValueError(f"norm.dlogcdf: unsupported wrt={wrt!r}")
    if x >= 40.0:
        # Phi(x) > 1/2 and phi(x) < 2^-1155 => 0 < phi(x) / Phi(x) < 2^-1154 < 2^-1100.
        return Enclosure(Fraction(0), C.TINY, "arb:closed-form;within-2^-1100-of-0", 0)
    if x <= -MILLS_ASYMPTOTIC_X:
        return _enclosure(
            lambda: norm_mills_inverse_asymptotic(-arb(x)),
            rel_width,
            "arb:mills-asymptotic",
            "norm.dlogcdf",
        )

    def f() -> arb:
        xa = arb(x)
        phi = (-xa * xa / 2).exp() / (2 * arb.pi()).sqrt()
        return phi / C.norm_cdf(xa)

    return _enclosure(f, rel_width, "arb:erfc;ratio", "norm.dlogcdf")


def norm_dppf(p: dict, rel_width: float, point_bits: int) -> Enclosure:
    """``d/dp Phi^{-1}(p) = 1 / phi(Phi^{-1}(p)) = sqrt(2 pi) exp(q^2 / 2)``."""
    prob = float(p["p"])
    wrt = str(p["wrt"])
    if wrt != "p":
        raise ValueError(f"norm.dppf: unsupported wrt={wrt!r}")
    if not (0.0 < prob < 1.0):
        raise ValueError(f"norm.dppf: p must be in (0, 1), got {prob!r}")
    # Tighten the quantile bracket so exp(q^2 / 2) keeps full relative accuracy even at p = 1e-300
    # where |q| ~ 37 and q * dq amplifies relative error by q^2 ~ 1400.
    q_rel = min(rel_width * 1e-5, 1e-48)
    q_bits = max(point_bits + 32, 192)
    q = C.quantile("norm", "ppf", prob, {}, rel_width=q_rel, point_bits=q_bits)
    if q.lo is None or q.hi is None:
        raise EnclosureError(f"norm.dppf({prob}): unbounded quantile bracket")

    def f() -> arb:
        qb = ball(q.lo, q.hi)
        return (2 * arb.pi()).sqrt() * (qb * qb / 2).exp()

    return _enclosure(f, rel_width, "arb:ppf-chain", "norm.dppf", base_prec=256)


# ------------------------------------------------------------ t and gamma logpdf derivatives


def t_dlogpdf(p: dict, rel_width: float) -> Enclosure:
    """Derivatives of ``StudentT(df, loc, scale).logpdf(x)`` w.r.t. ``df``, ``x``, ``scale``."""
    df_f = _pos("df", float(p["df"]))
    loc_f = _finite("loc", float(p["loc"]))
    sc_f = _pos("scale", float(p["scale"]))
    x_f = _finite("x", float(p["x"]))
    wrt = str(p["wrt"])
    nu_q = Fraction(df_f)
    sc_q = Fraction(sc_f)
    zq = (Fraction(x_f) - Fraction(loc_f)) / sc_q
    if wrt == "x":
        return _exact(-(nu_q + 1) * zq / ((nu_q + zq * zq) * sc_q))
    if wrt == "loc":
        return _exact((nu_q + 1) * zq / ((nu_q + zq * zq) * sc_q))
    if wrt == "scale":
        return _exact(nu_q * (zq * zq - 1) / (sc_q * (nu_q + zq * zq)))
    if wrt == "df":

        def f() -> arb:
            nu = arb(df_f)
            z = rational_ball(zq)
            z2 = z * z
            dg = (((nu + 1) / 2).digamma() - (nu / 2).digamma()) / 2 - 1 / (2 * nu)
            tail = -(z2 / nu).log1p() / 2 + (nu + 1) * z2 / (2 * nu * (nu + z2))
            return dg + tail

        return _enclosure(f, rel_width, "arb:digamma", "t.dlogpdf", max_prec=JET_MAX_PREC)
    raise ValueError(f"t.dlogpdf: unsupported wrt={wrt!r}")


def gamma_dlogpdf(p: dict, rel_width: float) -> Enclosure:
    """Derivatives of ``Gamma(shape, scale).logpdf(x)`` w.r.t. ``shape``, ``x``, ``scale``."""
    s_f = _pos("shape", float(p["shape"]))
    sc_f = _pos("scale", float(p["scale"]))
    x_f = _pos("x", float(p["x"]))
    wrt = str(p["wrt"])
    s_q, sc_q, x_q = Fraction(s_f), Fraction(sc_f), Fraction(x_f)
    zq = x_q / sc_q
    if wrt == "x":
        return _exact((s_q - 1) / x_q - 1 / sc_q)
    if wrt == "scale":
        return _exact((zq - s_q) / sc_q)
    if wrt == "shape":
        return _enclosure(
            lambda: rational_ball(zq).log() - arb(s_f).digamma(),
            rel_width,
            "arb:digamma",
            "gamma.dlogpdf",
            max_prec=JET_MAX_PREC,
        )
    raise ValueError(f"gamma.dlogpdf: unsupported wrt={wrt!r}")


# --------------------------------------------------------------- parameter jets (arb_series)


def gamma_p_series_jet(s: arb, z: arb) -> tuple[arb_series, arb_series]:
    """Return ``(pref_jet, sum_jet)`` as length-2 ``arb_series`` in ``s = s0 + eps`` such that
    ``P(s + eps, z) = (pref_jet * sum_jet)`` with rigorous tail bounds on both coefficients.

    For ``sum_jet = sum_{k>=0} t_k(s)`` with ``t_k(s) = z^k / ((s+1)...(s+k))``:
    after term ``N`` where ``r = z / (s + N + 1) < 1``, every subsequent term satisfies
    ``0 < t_{N+m} <= t_N r^m`` and ``H_{N+m} = sum_{j=1}^{N+m} 1/(s+j) <= H_N + m/(s+N+1)``.
    Hence:
      * ``0 < R_0 <= t_N r / (1 - r)``
      * ``0 < -R_1 <= |t_N'| r / (1 - r) + t_N r / ((1 - r)^2 (s + N + 1))``
    since ``|t_N'| = t_N H_N``. Both bounds are added as symmetric ball radii to ``sum_jet``.
    """
    if not (s > 0 and z > 0):
        raise ValueError("gamma_p_series_jet requires s > 0 and z > 0")
    s_jet = arb_series([s, arb(1)], 2)
    term = arb_series([arb(1), arb(0)], 2)
    total = arb_series([arb(1), arb(0)], 2)
    eps = arb(2) ** (-ctx.prec - 16)
    k = 0
    while True:
        k += 1
        term = term * z / (s_jet + k)
        total = total + term
        r = z / (s + k + 1)
        if r < 1:
            t0 = term[0]
            t1 = abs(term[1])
            omr = 1 - r
            b0 = t0 * r / omr
            b1 = t1 * r / omr + t0 * r / (omr * omr * (s + k + 1))
            if b0 < total[0] * eps and b1 < abs(total[1]) * eps:
                break
        if k > 10_000_000:  # pragma: no cover - guard against non-terminating loop
            raise EnclosureError("gamma_p_series_jet did not converge")
    total = total + arb_series([arb(0, b0.upper()), arb(0, b1.upper())], 2)
    pref = (s_jet * z.log() - z - (s_jet + 1).lgamma()).exp()
    return pref, total


def gamma_p_dshape_ball(s: arb, z: arb) -> arb:
    """Certified Arb ball for ``d/ds P(s, z)`` via length-2 ``arb_series`` parameter jet."""
    pref, total = gamma_p_series_jet(s, z)
    return (pref * total)[1]


def _gamma_p_dshape_upper_tiny(s_val: Fraction, z_val: Fraction) -> bool:
    """Fast certified check for deep upper tails (``z >= s``): for all ``t >= z >= s``,
    ``0 < log(t) - psi(s) = log(z) - psi(s) + log(t/z) <= log(z) - psi(s) + t/z``, so
    ``0 < -dP/ds = dQ/ds <= (log(z) - psi(s)) Q(s, z) + (s / z) Q(s + 1, z)``.
    Returns True iff this rigorous upper bound is certified strictly below ``2^-1100``."""
    if z_val < s_val:
        return False
    with precision(BASE_PREC):
        s = rational_ball(s_val)
        z = rational_ball(z_val)
        q_s = z.gamma_upper(s, regularized=1)
        q_s1 = z.gamma_upper(s + 1, regularized=1)
        ub = (z.log() - s.digamma()) * q_s + (s / z) * q_s1
        return bool(ub.is_finite() and ub.upper() < arb(2) ** -1100)


def chi2_dcdf_or_sf(fn: str, p: dict, rel_width: float) -> Enclosure:
    """``chi2.dcdf`` and ``chi2.dsf`` w.r.t. ``x`` (PDF) or ``df`` (parameter jet)."""
    df_f = _pos("df", float(p["df"]))
    x_f = _pos("x", float(p["x"]))
    wrt = str(p["wrt"])
    sgn = 1 if fn == "dcdf" else -1
    if wrt == "x":

        def f_x() -> arb:
            s, xa = arb(df_f) / 2, arb(x_f)
            return sgn * ((s - 1) * xa.log() - xa / 2 - s * arb(2).log() - s.lgamma()).exp()

        return _enclosure(f_x, rel_width, "arb:closed-form", f"chi2.{fn}")
    if wrt == "df":
        s_q, z_q = Fraction(df_f) / 2, Fraction(x_f) / 2
        if _gamma_p_dshape_upper_tiny(s_q, z_q):
            # dP/ds in (-2^-1100, 0), so (1/2) dP/ds in (-2^-1100, 0)
            lo, hi = (-C.TINY, Fraction(0)) if sgn > 0 else (Fraction(0), C.TINY)
            return Enclosure(lo, hi, "arb:gamma-jet;within-2^-1100-of-0", BASE_PREC)

        def f_df() -> arb:
            return sgn * gamma_p_dshape_ball(arb(df_f) / 2, arb(x_f) / 2) / 2

        return _enclosure(f_df, rel_width, "arb:gamma-jet", f"chi2.{fn}", max_prec=JET_MAX_PREC)
    raise ValueError(f"chi2.{fn}: unsupported wrt={wrt!r}")


def gamma_dcdf(p: dict, rel_width: float) -> Enclosure:
    """``gamma.dcdf(shape, scale, x)`` w.r.t. ``x`` (PDF) or ``shape`` (parameter jet)."""
    s_f = _pos("shape", float(p["shape"]))
    sc_f = _pos("scale", float(p["scale"]))
    x_f = _pos("x", float(p["x"]))
    wrt = str(p["wrt"])
    zq = Fraction(x_f) / Fraction(sc_f)
    if wrt == "x":

        def f_x() -> arb:
            s, z = arb(s_f), rational_ball(zq)
            return ((s - 1) * z.log() - z - s.lgamma() - arb(sc_f).log()).exp()

        return _enclosure(f_x, rel_width, "arb:closed-form", "gamma.dcdf")
    if wrt == "shape":
        if _gamma_p_dshape_upper_tiny(Fraction(s_f), zq):
            return Enclosure(-C.TINY, Fraction(0), "arb:gamma-jet;within-2^-1100-of-0", BASE_PREC)

        def f_s() -> arb:
            return gamma_p_dshape_ball(arb(s_f), rational_ball(zq))

        return _enclosure(f_s, rel_width, "arb:gamma-jet", "gamma.dcdf", max_prec=JET_MAX_PREC)
    raise ValueError(f"gamma.dcdf: unsupported wrt={wrt!r}")


def gamma_dsample(p: dict, rel_width: float) -> Enclosure:
    """Implicit reparameterisation derivative ``dx / d(shape) = -dP(shape, x)/d(shape) /
    p(x; shape)`` for unit-scale ``Gamma(shape, 1)``. Cancels the ``x^(s-1) e^-x / Gamma(s)``
    prefactor algebraically via ``P(s, x) = (x / s) p(x; s) S(s)``."""
    s_f = _pos("shape", float(p["shape"]))
    x_f = _pos("x", float(p["x"]))
    wrt = str(p["wrt"])
    if wrt != "shape":
        raise ValueError(f"gamma.dsample: unsupported wrt={wrt!r}")

    def f() -> arb:
        s, z = arb(s_f), arb(x_f)
        _, total = gamma_p_series_jet(s, z)
        return -(z / s) * ((z.log() - (s + 1).digamma()) * total[0] + total[1])

    return _enclosure(
        f, rel_width, "arb:gamma-jet;implicit", "gamma.dsample", max_prec=JET_MAX_PREC
    )


def beta_i_series_jet(a: arb, b: arb, x: arb, wrt: str) -> arb_series:
    """Length-2 ``arb_series`` for ``I_x(a, b)`` w.r.t. ``a`` or ``b`` on the convergent side
    ``0 < x < 1`` (callers pass the fast side ``x <= (a + 1) / (a + b + 2)`` via symmetry):
    ``I_x(a, b) = Gamma(a+b)/(Gamma(a+1) Gamma(b)) x^a (1-x)^b sum_{k>=0} u_k``,
    ``u_k = ((a+b)_k / (a+1)_k) x^k``.

    For ``k >= N``, the ratio satisfies ``u_{k+1}/u_k <= r = max(x, (a+b+N)/(a+1+N) * x)``.
    Once ``r < 1``:
      * ``0 < R_0 <= u_N r / (1 - r)``
      * For ``wrt == 'b'``: ``u_k' = u_k G_k`` with ``G_{N+m} <= G_N + m/(a+b+N)``, so
        ``0 < R_1 <= |u_N'| r/(1-r) + u_N r / ((1-r)^2 (a+b+N))``.
      * For ``wrt == 'a'``: ``u_k' = u_k D_k`` where every increment
        ``(1 - b) / ((a+b+j)(a+1+j))`` has constant sign and magnitude bounded by
        ``|1 - b| / ((a+b+N)(a+1+N))`` for ``j >= N``, so
        ``|R_1| <= |u_N'| r/(1-r) + u_N |1-b| r / ((1-r)^2 (a+b+N)(a+1+N))``.
    """
    if wrt == "a":
        a_jet = arb_series([a, arb(1)], 2)
        b_jet = arb_series([b, arb(0)], 2)
    elif wrt == "b":
        a_jet = arb_series([a, arb(0)], 2)
        b_jet = arb_series([b, arb(1)], 2)
    else:
        raise ValueError(f"beta_i_series_jet: invalid wrt={wrt!r}")
    term = arb_series([arb(1), arb(0)], 2)
    total = arb_series([arb(1), arb(0)], 2)
    eps = arb(2) ** (-ctx.prec - 16)
    k = 0
    while True:
        term = term * (a_jet + b_jet + k) / (a_jet + 1 + k) * x
        total = total + term
        k += 1
        r_k = (a + b + k) / (a + 1 + k) * x
        r = x if x >= r_k else r_k
        if r < 1:
            u0 = term[0]
            u1 = abs(term[1])
            omr = 1 - r
            b0 = u0 * r / omr
            inc = 1 / (a + b + k) if wrt == "b" else abs(1 - b) / ((a + b + k) * (a + 1 + k))
            b1 = u1 * r / omr + u0 * inc * r / (omr * omr)
            t1_scale = abs(total[1]) if abs(total[1]) > total[0] else total[0]
            if b0 < total[0] * eps and b1 < t1_scale * eps:
                break
        if k > 10_000_000:  # pragma: no cover
            raise EnclosureError("beta_i_series_jet did not converge")
    total = total + arb_series([arb(0, b0.upper()), arb(0, b1.upper())], 2)
    log_pref = (
        (a_jet + b_jet).lgamma()
        - (a_jet + 1).lgamma()
        - b_jet.lgamma()
        + a_jet * x.log()
        + b_jet * (-x).log1p()
    )
    return log_pref.exp() * total


def beta_dcdf(p: dict, rel_width: float) -> Enclosure:
    """``beta.dcdf(a, b, x)`` w.r.t. ``x`` (PDF), ``a``, or ``b`` (parameter jet)."""
    a_f = _pos("a", float(p["a"]))
    b_f = _pos("b", float(p["b"]))
    x_f = float(p["x"])
    if not (math.isfinite(x_f) and 0.0 < x_f < 1.0):
        raise ValueError(f"beta.dcdf: x must be in (0, 1), got {x_f!r}")
    wrt = str(p["wrt"])
    if wrt == "x":

        def f_x() -> arb:
            a, b, x = arb(a_f), arb(b_f), arb(x_f)
            lbeta = a.lgamma() + b.lgamma() - (a + b).lgamma()
            return ((a - 1) * x.log() + (b - 1) * (-x).log1p() - lbeta).exp()

        return _enclosure(f_x, rel_width, "arb:closed-form", "beta.dcdf")
    if wrt in ("a", "b"):
        a_q, b_q, x_q = Fraction(a_f), Fraction(b_f), Fraction(x_f)
        # Closed forms when a = 1 or b = 1: I_x(a, 1) = x^a and I_x(1, b) = 1 - (1 - x)^b
        # (avoids exact-zero cancellation in u_k'(a) when b = 1).
        if b_f == 1.0 and wrt == "a":
            return _enclosure(
                lambda: arb(x_f) ** arb(a_f) * arb(x_f).log(),
                rel_width,
                "arb:closed-form",
                "beta.dcdf",
            )
        if a_f == 1.0 and wrt == "b":
            omx_q = 1 - x_q
            return _enclosure(
                lambda: -(rational_ball(omx_q) ** arb(b_f)) * rational_ball(omx_q).log(),
                rel_width,
                "arb:closed-form",
                "beta.dcdf",
            )
        # Use I_x(a, b) = 1 - I_{1-x}(b, a) so the series always runs on the fast side
        # where the initial ratio (a+b)/(a+1) * x <= (a+b)/(a+b+2) < 1.
        flip = x_q > (a_q + 1) / (a_q + b_q + 2)
        if flip:
            aa, bb, xx_q = b_f, a_f, 1 - x_q
            w_eff, sgn = ("b" if wrt == "a" else "a"), -1
        else:
            aa, bb, xx_q = a_f, b_f, x_q
            w_eff, sgn = wrt, 1

        def f_ab() -> arb:
            return sgn * beta_i_series_jet(arb(aa), arb(bb), rational_ball(xx_q), w_eff)[1]

        return _enclosure(f_ab, rel_width, "arb:beta-jet", "beta.dcdf", max_prec=JET_MAX_PREC)
    raise ValueError(f"beta.dcdf: unsupported wrt={wrt!r}")


# ---------------------------------------------------------------------------- dispatch


def derivative(family: str, fn: str, p: dict, rel_width: float, point_bits: int) -> Enclosure:
    """Dispatch any Battery 6 derivative point to its certified Arb enclosure."""
    if family == "norm":
        if fn == "dlogpdf":
            return norm_dlogpdf(p, rel_width)
        if fn in ("dcdf", "dsf"):
            return norm_dcdf_or_sf(fn, p, rel_width)
        if fn == "dlogcdf":
            return norm_dlogcdf(p, rel_width)
        if fn == "dppf":
            return norm_dppf(p, rel_width, point_bits)
    elif family == "t" and fn == "dlogpdf":
        return t_dlogpdf(p, rel_width)
    elif family == "gamma":
        if fn == "dlogpdf":
            return gamma_dlogpdf(p, rel_width)
        if fn == "dcdf":
            return gamma_dcdf(p, rel_width)
        if fn == "dsample":
            return gamma_dsample(p, rel_width)
    elif family == "chi2" and fn in ("dcdf", "dsf"):
        return chi2_dcdf_or_sf(fn, p, rel_width)
    elif family == "beta" and fn == "dcdf":
        return beta_dcdf(p, rel_width)
    raise ValueError(f"no autodiff enclosure for {family}.{fn}")
