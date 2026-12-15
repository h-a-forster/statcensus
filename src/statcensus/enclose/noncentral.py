"""Battery 5: certified enclosures for noncentral distributions and statistical power
calculators (docs/DESIGN.md, M3.2).

Zero target library imports: every reference is computed in Arb ball arithmetic
(``python-flint``) with rigorous remainder bounds, or by monotone composition over
certified critical-value brackets.

Families:
- ``ncx2`` (noncentral chi-square): Poisson mixture over central chi-square CDF/SF using
  cancellation-free positive recurrences (downward for P, upward for Q) and geometric tail
  bounds.
- ``ncbeta`` / ``ncf`` (noncentral beta / F): Poisson mixture over regularised incomplete
  beta ``I_y(a + j, b)`` (downward for CDF) and ``I_{1-y}(b, a + j)`` (upward for SF).
- ``nct`` (noncentral t): Lenth's AS 243 decomposition for ``x > 0`` (and symmetry
  ``F(x; nu, delta) = SF(-x; nu, -delta)`` for ``x < 0``), with positive sums for
  ``delta >= 0``, rigorous normal upper-tail cutoff ``SF(x; nu, delta) < Phi(delta)`` for
  large negative ``delta``, and precision escalation up to 4096 bits for alternating sums.
- Quantiles (``ppf``, ``isf``): ``arbutil.certified_root`` on the monotone CDF/SF.
- Power calculators (``ttest1``, ``ttest2``, ``ztest1``, ``ztest2``, ``anova``, ``ftest``,
  ``gof``): monotone composition of certified noncentral/normal tails over certified
  critical-value brackets.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache

from flint import arb, ctx

from statcensus.enclose import continuous as C
from statcensus.enclose.arbutil import (
    BASE_PREC,
    MAX_PREC,
    POINT_BITS,
    EnclosureError,
    arb_to_fraction,
    certified_root,
    fraction_to_arb,
    precision,
    rational_ball,
)
from statcensus.enclose.continuous import TINY, X_MAX, Enclosure

#: Precision ceiling for alternating nct sums with negative noncentrality (|delta| < 39).
NCT_MAX_PREC = 4096
#: Maximum series steps before aborting (protects against runaway loops).
MAX_TERMS = 2_000_000


def _pos(name: str, v: float) -> float:
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be finite and positive, got {v!r}")
    return v


def _nonneg(name: str, v: float) -> float:
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name} must be finite and non-negative, got {v!r}")
    return v


def _finite(name: str, v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _poisson_weight(j: int, mu: arb) -> arb:
    """e^(-mu) * mu^j / j! as an Arb ball, for j >= 0 and mu > 0."""
    if j == 0:
        return (-mu).exp()
    return (j * mu.log() - mu - arb(j + 1).lgamma()).exp()


def _gamma_step(s: arb, z: arb) -> arb:
    """z^s * e^(-z) / Gamma(s + 1): satisfies P(s - 1, z) = P(s, z) + step(s - 1, z)
    and Q(s + 1, z) = Q(s, z) + step(s, z)."""
    return (s * z.log() - z - (s + 1).lgamma()).exp()


def _beta_reg(y: arb, om_y: arb, a: arb, b: arb) -> arb:
    """I_y(a, b) evaluated on the fast side of the median (avoiding slow/NaN beta_lower
    near 1 while never cancelling because I_y(a, b) is O(1) when y > (a + 1)/(a + b + 2))."""
    if y > (a + 1) / (a + b + 2):
        v = 1 - om_y.beta_lower(b, a, regularized=1)
        if v.is_finite():
            return v
        return y.beta_lower(a, b, regularized=1)
    v = y.beta_lower(a, b, regularized=1)
    if v.is_finite():
        return v
    return 1 - om_y.beta_lower(b, a, regularized=1)


def _beta_step(a: arb, b: arb, y: arb, om_y: arb) -> arb:
    """Gamma(a + b) / (Gamma(a + 1) Gamma(b)) * y^a * (1 - y)^b: satisfies
    I_y(a - 1, b) = I_y(a, b) + step(a - 1, b) and
    I_{1-y}(b, a + 1) = I_{1-y}(b, a) + step(a, b)."""
    return ((a + b).lgamma() - (a + 1).lgamma() - b.lgamma() + a * y.log() + b * om_y.log()).exp()


def _max_mid(vals: list[arb]) -> arb:
    best = arb(0)
    for v in vals:
        if v.is_finite() and abs(v.mid()) > abs(best.mid()):
            best = v
    return best


def _floor_mid(x: arb) -> int:
    m = float(x.mid())
    if not math.isfinite(m) or m <= 0.0:
        return 0
    return int(math.floor(m))


# ------------------------------------------------------------------ noncentral chi-square


def ncx2_cdf_ball(x: arb, df: arb, nc: arb) -> arb:
    """Ball for P(X <= x), X ~ ncx2(df, nc), x >= 0, df > 0, nc >= 0."""
    if not x > 0:
        return arb(0)
    if nc.is_zero():
        return C.chi2_cdf(x, df)
    mu = nc / 2
    z = x / 2
    a0 = df / 2
    eps = arb(2) ** (-ctx.prec - 10)
    j0 = _floor_mid(mu)
    j_star = _floor_mid((mu * z).sqrt()) if (mu * z) > 0 else 0

    refs = []
    for jc in {0, j_star, j0}:
        refs.append(_poisson_weight(jc, mu) * C.chi2_cdf(x, 2 * (a0 + jc)))
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    # Find j_hi >= j0 where upper tail bound is below target.
    j_hi = j0
    step = 1
    while True:
        r_hi = mu / (j_hi + 2)
        if r_hi < 1:
            w_next = _poisson_weight(j_hi + 1, mu)
            w_tail = w_next / (1 - r_hi)
            if w_tail.is_finite() and w_tail < target:
                tail_hi = w_tail
                break
            p_next = C.chi2_cdf(x, 2 * (a0 + j_hi + 1))
            tail_hi = w_tail * p_next
            if tail_hi.is_finite() and tail_hi < target:
                break
        j_hi += step
        step = min(step * 2, max(256, j0 + 1))
        if j_hi - j0 > MAX_TERMS:
            raise EnclosureError("ncx2_cdf: upper tail did not converge")

    # Recurrence downward from j_hi: P_{j-1} = P_j + d_{j-1} (pure positive addition).
    P = C.chi2_cdf(x, 2 * (a0 + j_hi))
    d = _gamma_step(a0 + j_hi, z)
    w = _poisson_weight(j_hi, mu)
    total = w * P
    tail_lo = arb(0)
    for j in range(j_hi, 0, -1):
        if j <= j0:
            w_prev = w * j / mu
            if j == 1:
                tl = w_prev
                ok = True
            else:
                r_lo = arb(j - 1) / mu
                ok = bool(r_lo < 1)
                tl = w_prev / (1 - r_lo) if ok else arb(0)
            if ok and tl.is_finite() and total > 0 and tl < total * eps:
                tail_lo = tl
                break
        d = d * (a0 + j) / z
        P = P + d
        w = w * j / mu
        total += w * P
    return total + arb(0, (tail_lo + tail_hi).upper())


def ncx2_sf_ball(x: arb, df: arb, nc: arb) -> arb:
    """Ball for P(X > x), X ~ ncx2(df, nc), x >= 0, df > 0, nc >= 0."""
    if not x > 0:
        return arb(1)
    if nc.is_zero():
        return C.chi2_sf(x, df)
    mu = nc / 2
    z = x / 2
    a0 = df / 2
    eps = arb(2) ** (-ctx.prec - 10)
    j0 = _floor_mid(mu)
    j_peak = max(j0, _floor_mid((mu * z).sqrt()) if (mu * z) > 0 else j0)

    refs = []
    for jc in {j0, j_peak}:
        refs.append(_poisson_weight(jc, mu) * C.chi2_sf(x, 2 * (a0 + jc)))
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    # Find j_lo in [0, j0] where lower tail bound is below target.
    j_lo = j0
    tail_lo = arb(0)
    step = 1
    while j_lo > 0:
        w_prev = _poisson_weight(j_lo - 1, mu)
        if j_lo == 1:
            tl = w_prev * C.chi2_sf(x, 2 * a0)
            if tl.is_finite() and tl < target:
                tail_lo = tl
                break
        else:
            r_lo = arb(j_lo - 1) / mu
            if r_lo < 1:
                w_tail = w_prev / (1 - r_lo)
                if w_tail.is_finite() and w_tail < target:
                    tail_lo = w_tail
                    break
                tl = w_tail * C.chi2_sf(x, 2 * (a0 + j_lo - 1))
                if tl.is_finite() and tl < target:
                    tail_lo = tl
                    break
        j_lo = max(0, j_lo - step)
        step = min(step * 2, max(256, j0 + 1))

    # Recurrence upward from j_lo: Q_{j+1} = Q_j + d_j (pure positive addition).
    Q = C.chi2_sf(x, 2 * (a0 + j_lo))
    d = _gamma_step(a0 + j_lo, z)
    w = _poisson_weight(j_lo, mu)
    total = w * Q
    j = j_lo
    while True:
        w_next = w * mu / (j + 1)
        if j >= j0:
            r_hi = mu / (j + 2)
            if r_hi < 1:
                tail_hi = w_next / (1 - r_hi)
                if tail_hi.is_finite() and total > 0 and tail_hi < total * eps:
                    return total + arb(0, (tail_lo + tail_hi).upper())
                if tail_hi.is_finite() and (total + tail_hi).upper() < arb(2) ** -1100:
                    return total + arb(0, (tail_lo + tail_hi).upper())
        Q = Q + d
        d = d * z / (a0 + j + 1)
        w = w_next
        j += 1
        total += w * Q
        if j - j_lo > MAX_TERMS:
            raise EnclosureError("ncx2_sf: upper tail did not converge")


# ------------------------------------------------------------------ noncentral beta and F


def _ncbeta_cdf_core(y: arb, om_y: arb, a0: arb, b: arb, nc: arb) -> arb:
    """Ball for sum_{j>=0} w_j I_y(a0 + j, b), 0 < y < 1, om_y = 1 - y, nc >= 0."""
    if not y > 0:
        return arb(0)
    if not om_y > 0:
        return arb(1)
    if nc.is_zero():
        return _beta_reg(y, om_y, a0, b)
    mu = nc / 2
    eps = arb(2) ** (-ctx.prec - 10)
    j0 = _floor_mid(mu)
    my = float((mu * y).mid())
    j_star = max(0, min(j0, int(math.floor(my)))) if math.isfinite(my) else 0

    refs = []
    for jc in {0, j_star, j0}:
        refs.append(_poisson_weight(jc, mu) * _beta_reg(y, om_y, a0 + jc, b))
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    j_hi = j0
    step = 1
    while True:
        r_hi = mu / (j_hi + 2)
        if r_hi < 1:
            w_next = _poisson_weight(j_hi + 1, mu)
            w_tail = w_next / (1 - r_hi)
            if w_tail.is_finite() and w_tail < target:
                tail_hi = w_tail
                break
            tail_hi = w_tail * _beta_reg(y, om_y, a0 + j_hi + 1, b)
            if tail_hi.is_finite() and tail_hi < target:
                break
        j_hi += step
        step = min(step * 2, max(256, j0 + 1))
        if j_hi - j0 > MAX_TERMS:
            raise EnclosureError("ncbeta_cdf: upper tail did not converge")

    P = _beta_reg(y, om_y, a0 + j_hi, b)
    d = _beta_step(a0 + j_hi, b, y, om_y)
    w = _poisson_weight(j_hi, mu)
    total = w * P
    tail_lo = arb(0)
    for j in range(j_hi, 0, -1):
        if j <= j0:
            w_prev = w * j / mu
            if j == 1:
                tl = w_prev
                ok = True
            else:
                r_lo = arb(j - 1) / mu
                ok = bool(r_lo < 1)
                tl = w_prev / (1 - r_lo) if ok else arb(0)
            if ok and tl.is_finite() and total > 0 and tl < total * eps:
                tail_lo = tl
                break
        d = d * (a0 + j) / ((a0 + j - 1 + b) * y)
        P = P + d
        w = w * j / mu
        total += w * P
    return total + arb(0, (tail_lo + tail_hi).upper())


def _ncbeta_sf_core(y: arb, om_y: arb, a0: arb, b: arb, nc: arb) -> arb:
    """Ball for sum_{j>=0} w_j I_{1-y}(b, a0 + j), 0 < y < 1, om_y = 1 - y, nc >= 0."""
    if not y > 0:
        return arb(1)
    if not om_y > 0:
        return arb(0)
    if nc.is_zero():
        return _beta_reg(om_y, y, b, a0)
    mu = nc / 2
    eps = arb(2) ** (-ctx.prec - 10)
    j0 = _floor_mid(mu)
    # Approximate peak of w_j * d_j for SF when y is near 1 and b is large.
    my = float((mu * y).mid())
    af, bf = float(a0.mid()), float(b.mid())
    B = my - af - 2.0
    disc = max(0.0, B * B + 4.0 * my * (af + bf))
    j_peak = max(j0, int(math.floor(max(0.0, (B + math.sqrt(disc)) / 2.0))))

    refs = []
    for jc in {j0, j_peak}:
        refs.append(_poisson_weight(jc, mu) * _beta_reg(om_y, y, b, a0 + jc))
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    j_lo = j0
    tail_lo = arb(0)
    step = 1
    while j_lo > 0:
        w_prev = _poisson_weight(j_lo - 1, mu)
        if j_lo == 1:
            tl = w_prev * _beta_reg(om_y, y, b, a0)
            if tl.is_finite() and tl < target:
                tail_lo = tl
                break
        else:
            r_lo = arb(j_lo - 1) / mu
            if r_lo < 1:
                w_tail = w_prev / (1 - r_lo)
                if w_tail.is_finite() and w_tail < target:
                    tail_lo = w_tail
                    break
                tl = w_tail * _beta_reg(om_y, y, b, a0 + j_lo - 1)
                if tl.is_finite() and tl < target:
                    tail_lo = tl
                    break
        j_lo = max(0, j_lo - step)
        step = min(step * 2, max(256, j0 + 1))

    Q = _beta_reg(om_y, y, b, a0 + j_lo)
    d = _beta_step(a0 + j_lo, b, y, om_y)
    w = _poisson_weight(j_lo, mu)
    total = w * Q
    j = j_lo
    while True:
        w_next = w * mu / (j + 1)
        if j >= j0:
            r_hi = mu / (j + 2)
            if r_hi < 1:
                tail_hi = w_next / (1 - r_hi)
                if tail_hi.is_finite() and total > 0 and tail_hi < total * eps:
                    return total + arb(0, (tail_lo + tail_hi).upper())
                if tail_hi.is_finite() and (total + tail_hi).upper() < arb(2) ** -1100:
                    return total + arb(0, (tail_lo + tail_hi).upper())
        Q = Q + d
        d = d * (a0 + j + b) * y / (a0 + j + 1)
        w = w_next
        j += 1
        total += w * Q
        if j - j_lo > MAX_TERMS:
            raise EnclosureError("ncbeta_sf: upper tail did not converge")


def ncbeta_cdf_ball(x: arb, a: arb, b: arb, nc: arb) -> arb:
    if not x > 0:
        return arb(0)
    if not x < 1:
        return arb(1)
    return _ncbeta_cdf_core(x, 1 - x, a, b, nc)


def ncbeta_sf_ball(x: arb, a: arb, b: arb, nc: arb) -> arb:
    if not x > 0:
        return arb(1)
    if not x < 1:
        return arb(0)
    return _ncbeta_sf_core(x, 1 - x, a, b, nc)


def ncf_cdf_ball(x: arb, dfn: arb, dfd: arb, nc: arb) -> arb:
    if not x > 0:
        return arb(0)
    if nc.is_zero():
        return C.f_cdf(x, dfn, dfd)
    denom = dfn * x + dfd
    return _ncbeta_cdf_core(dfn * x / denom, dfd / denom, dfn / 2, dfd / 2, nc)


def ncf_sf_ball(x: arb, dfn: arb, dfd: arb, nc: arb) -> arb:
    if not x > 0:
        return arb(1)
    if nc.is_zero():
        return C.f_sf(x, dfn, dfd)
    denom = dfn * x + dfd
    return _ncbeta_sf_core(dfn * x / denom, dfd / denom, dfn / 2, dfd / 2, nc)


# ------------------------------------------------------------------ noncentral t (AS 243)


def _nct_q(j: int, nc: arb, mu: arb) -> arb:
    """q_j = nc * exp(-mu) * mu^j / (sqrt(2) * Gamma(j + 3/2))."""
    half3 = arb(j) + arb(3) / 2
    if j == 0:
        return nc * (-mu - half3.lgamma()).exp() / arb(2).sqrt()
    return nc * (j * mu.log() - mu - half3.lgamma()).exp() / arb(2).sqrt()


def _nct_pos_x_neg_nc(x: arb, df: arb, nc: arb, want_sf: bool) -> arb:
    """Lenth AS 243 for x > 0 and nc < 0.

    Since T = (Z + nc) / sqrt(V/df) > x > 0 implies Z > -nc, we have the exact upper bound
    SF(x; df, nc) < Phi(nc) = norm_sf(-nc). When Phi(nc) < 2^-1100 (|nc| >= 39), SF is
    rigorously certified in [0, 2^-1100] and CDF in [1 - 2^-1100, 1] without summing.
    Otherwise |nc| < 39 (mu < 761), so we sum the upper-tail series from j = 0 upward;
    precision escalation resolves cancellation between p_j and q_j.
    """
    sf_bound = C.norm_sf(-nc)
    if sf_bound.is_finite() and sf_bound.upper() < arb(2) ** -1100:
        b = arb(0, sf_bound.upper())
        return b if want_sf else 1 - b

    mu = nc * nc / 2
    if want_sf and ctx.prec < int(float(mu.mid()) / math.log(2)) + 64:
        # Terms have size O(1) while SF < Phi(nc) ~ exp(-mu); skip guaranteed-underprecise passes.
        return arb("nan")

    denom = x * x + df
    y = x * x / denom
    om_y = df / denom
    b = df / 2
    j0 = _floor_mid(mu)
    eps = arb(2) ** (-ctx.prec - 10)
    abs_stop = arb(2) ** (-ctx.prec - 10)
    half = arb(1) / 2

    p = (-mu).exp()
    q = _nct_q(0, nc, mu)
    Qe = _beta_reg(om_y, y, b, half)
    Qo = om_y**b  # I_{1-y}(b, 1) = (1 - y)^b exactly
    de = _beta_step(half, b, y, om_y)
    do = _beta_step(arb(1), b, y, om_y)

    total = p * Qe + q * Qo
    j = 0
    while True:
        p_next = p * mu / (j + 1)
        q_next = q * mu / (j + arb(3) / 2)
        if j >= j0:
            rp = mu / (j + 2)
            rq = mu / (j + arb(5) / 2)
            if rp < 1 and rq < 1:
                tail = (p_next / (1 - rp) + abs(q_next) / (1 - rq)) / 2
                if tail.is_finite():
                    sf_est = total / 2
                    if not want_sf and tail < eps:
                        sf = sf_est + arb(0, tail.upper())
                        return 1 - sf
                    if want_sf:
                        if sf_est > 0 and tail < sf_est * eps:
                            return sf_est + arb(0, tail.upper())
                        if sf_est.is_finite() and (sf_est + tail).upper() < arb(2) ** -1100:
                            return sf_est + arb(0, tail.upper())
                        if not sf_est > 0 and tail < abs_stop:
                            # Precision was insufficient for cancellation; return wide ball so
                            # caller doubles precision.
                            return sf_est + arb(0, tail.upper())
        Qe = Qe + de
        de = de * (j + half + b) * y / (j + arb(3) / 2)
        Qo = Qo + do
        do = do * (j + 1 + b) * y / (j + 2)
        p = p_next
        q = q_next
        j += 1
        total += p * Qe + q * Qo
        if j > MAX_TERMS:
            raise EnclosureError("nct(nc<0): upper tail did not converge")


def _nct_pos_x_pos_nc_cdf(x: arb, df: arb, nc: arb) -> arb:
    """Lenth AS 243 CDF for x > 0 and nc > 0 (all terms strictly positive)."""
    denom = x * x + df
    y = x * x / denom
    om_y = df / denom
    b = df / 2
    mu = nc * nc / 2
    j0 = _floor_mid(mu)
    eps = arb(2) ** (-ctx.prec - 10)
    half = arb(1) / 2

    base = C.norm_cdf(-nc)
    my = float((mu * y).mid())
    j_star = max(0, min(j0, int(math.floor(my)))) if math.isfinite(my) else 0
    refs = [base]
    for jc in {0, j_star, j0}:
        pj = _poisson_weight(jc, mu)
        qj = _nct_q(jc, nc, mu)
        refs.append(
            (pj * _beta_reg(y, om_y, jc + half, b) + qj * _beta_reg(y, om_y, arb(jc + 1), b)) / 2
        )
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    j_hi = j0
    step = 1
    while True:
        rp = mu / (j_hi + 2)
        rq = mu / (j_hi + arb(5) / 2)
        if rp < 1 and rq < 1:
            p_next = _poisson_weight(j_hi + 1, mu)
            q_next = _nct_q(j_hi + 1, nc, mu)
            w_tail = (p_next / (1 - rp) + q_next / (1 - rq)) / 2
            if w_tail.is_finite() and w_tail < target:
                tail_hi = w_tail
                break
            pe_next = _beta_reg(y, om_y, j_hi + arb(3) / 2, b)
            po_next = _beta_reg(y, om_y, arb(j_hi + 2), b)
            tail_hi = (p_next * pe_next / (1 - rp) + q_next * po_next / (1 - rq)) / 2
            if tail_hi.is_finite() and tail_hi < target:
                break
        j_hi += step
        step = min(step * 2, max(256, j0 + 1))
        if j_hi - j0 > MAX_TERMS:
            raise EnclosureError("nct_cdf: upper tail did not converge")

    Pe = _beta_reg(y, om_y, j_hi + half, b)
    Po = _beta_reg(y, om_y, arb(j_hi + 1), b)
    de = _beta_step(j_hi + half, b, y, om_y)
    do = _beta_step(arb(j_hi + 1), b, y, om_y)
    p = _poisson_weight(j_hi, mu)
    q = _nct_q(j_hi, nc, mu)
    total = p * Pe + q * Po
    tail_lo = arb(0)
    for j in range(j_hi, 0, -1):
        if j <= j0:
            p_prev = p * j / mu
            q_prev = q * (j + half) / mu
            if j == 1:
                tl = (p_prev + q_prev) / 2
                ok = True
            else:
                rp_lo = arb(j - 1) / mu
                rq_lo = (j - half) / mu
                ok = bool(rp_lo < 1 and rq_lo < 1)
                tl = (p_prev / (1 - rp_lo) + q_prev / (1 - rq_lo)) / 2 if ok else arb(0)
            if ok and tl.is_finite() and (base + total / 2) > 0 and tl < (base + total / 2) * eps:
                tail_lo = tl
                break
        de = de * (j + half) / ((j - half + b) * y)
        Pe = Pe + de
        do = do * (j + 1) / ((j + b) * y)
        Po = Po + do
        p = p * j / mu
        q = q * (j + half) / mu
        total += p * Pe + q * Po
    return base + total / 2 + arb(0, (tail_lo + tail_hi).upper())


def _nct_pos_x_pos_nc_sf(x: arb, df: arb, nc: arb) -> arb:
    """Lenth AS 243 SF for x > 0 and nc > 0 (all terms strictly positive)."""
    denom = x * x + df
    y = x * x / denom
    om_y = df / denom
    b = df / 2
    mu = nc * nc / 2
    j0 = _floor_mid(mu)
    eps = arb(2) ** (-ctx.prec - 10)
    half = arb(1) / 2

    my = float((mu * y).mid())
    bf = float(b.mid())
    B = my - 2.5
    disc = max(0.0, B * B + 4.0 * my * (1.0 + bf))
    j_peak = max(j0, int(math.floor(max(0.0, (B + math.sqrt(disc)) / 2.0))))
    refs = []
    for jc in {j0, j_peak}:
        pj = _poisson_weight(jc, mu)
        qj = _nct_q(jc, nc, mu)
        refs.append(
            (pj * _beta_reg(om_y, y, b, jc + half) + qj * _beta_reg(om_y, y, b, arb(jc + 1))) / 2
        )
    ref = _max_mid(refs)
    target = abs(ref.mid()) * eps if ref.is_finite() and ref > 0 else arb(2) ** (-ctx.prec - 1110)

    j_lo = j0
    tail_lo = arb(0)
    step = 1
    while j_lo > 0:
        p_prev = _poisson_weight(j_lo - 1, mu)
        q_prev = _nct_q(j_lo - 1, nc, mu)
        if j_lo == 1:
            qe = _beta_reg(om_y, y, b, half)
            qo = om_y**b
            tl = (p_prev * qe + q_prev * qo) / 2
            if tl.is_finite() and tl < target:
                tail_lo = tl
                break
        else:
            rp_lo = arb(j_lo - 1) / mu
            rq_lo = (j_lo - half) / mu
            if rp_lo < 1 and rq_lo < 1:
                w_tail = (p_prev / (1 - rp_lo) + q_prev / (1 - rq_lo)) / 2
                if w_tail.is_finite() and w_tail < target:
                    tail_lo = w_tail
                    break
                qe = _beta_reg(om_y, y, b, j_lo - half)
                qo = _beta_reg(om_y, y, b, arb(j_lo))
                tl = (p_prev * qe / (1 - rp_lo) + q_prev * qo / (1 - rq_lo)) / 2
                if tl.is_finite() and tl < target:
                    tail_lo = tl
                    break
        j_lo = max(0, j_lo - step)
        step = min(step * 2, max(256, j0 + 1))

    Qe = _beta_reg(om_y, y, b, j_lo + half)
    Qo = _beta_reg(om_y, y, b, arb(j_lo + 1))
    de = _beta_step(j_lo + half, b, y, om_y)
    do = _beta_step(arb(j_lo + 1), b, y, om_y)
    p = _poisson_weight(j_lo, mu)
    q = _nct_q(j_lo, nc, mu)
    total = p * Qe + q * Qo
    j = j_lo
    while True:
        p_next = p * mu / (j + 1)
        q_next = q * mu / (j + arb(3) / 2)
        if j >= j0:
            rp = mu / (j + 2)
            rq = mu / (j + arb(5) / 2)
            if rp < 1 and rq < 1:
                tail_hi = (p_next / (1 - rp) + q_next / (1 - rq)) / 2
                sf_cur = total / 2
                if tail_hi.is_finite() and sf_cur > 0 and tail_hi < sf_cur * eps:
                    return sf_cur + arb(0, (tail_lo + tail_hi).upper())
                if tail_hi.is_finite() and (sf_cur + tail_hi).upper() < arb(2) ** -1100:
                    return sf_cur + arb(0, (tail_lo + tail_hi).upper())
        Qe = Qe + de
        de = de * (j + half + b) * y / (j + arb(3) / 2)
        Qo = Qo + do
        do = do * (j + 1 + b) * y / (j + 2)
        p = p_next
        q = q_next
        j += 1
        total += p * Qe + q * Qo
        if j - j_lo > MAX_TERMS:
            raise EnclosureError("nct_sf: upper tail did not converge")


def nct_cdf_ball(x: arb, df: arb, nc: arb) -> arb:
    """Ball for P(T <= x), T ~ nct(df, nc), df > 0, real x and nc."""
    if nc.is_zero():
        return C.t_cdf(x, df)
    if x.is_zero():
        return C.norm_cdf(-nc)
    if x < 0:
        return nct_sf_ball(-x, df, -nc)
    if nc < 0:
        return _nct_pos_x_neg_nc(x, df, nc, want_sf=False)
    return _nct_pos_x_pos_nc_cdf(x, df, nc)


def nct_sf_ball(x: arb, df: arb, nc: arb) -> arb:
    """Ball for P(T > x), T ~ nct(df, nc), df > 0, real x and nc."""
    if nc.is_zero():
        return C.t_sf(x, df)
    if x.is_zero():
        return C.norm_cdf(nc)
    if x < 0:
        return nct_cdf_ball(-x, df, -nc)
    if nc < 0:
        return _nct_pos_x_neg_nc(x, df, nc, want_sf=True)
    return _nct_pos_x_pos_nc_sf(x, df, nc)


# ------------------------------------------------------------------ value & quantile API


def _start_prec(rel_width: float) -> int:
    """Skip 128-bit evaluation when the target relative width requires more than ~35 digits."""
    return 256 if rel_width < 1e-30 else BASE_PREC


def _prob_enclosure(
    eval_fn: Callable[[], arb],
    rel_width: float,
    method: str,
    what: str,
    *,
    max_prec: int = MAX_PREC,
) -> Enclosure:
    prec = _start_prec(rel_width)
    last = None
    while prec <= max_prec:
        with precision(prec):
            v = eval_fn()
            if v.is_finite():
                if v.upper() < arb(2) ** -1100:
                    return Enclosure(Fraction(0), TINY, f"{method};below-2^-1100", prec)
                last = (v, prec)
                if v.is_exact() or (v > 0 and v.rad() <= abs(v.mid()) * arb(rel_width)):
                    break
        prec *= 2
    if last is None:
        raise EnclosureError(f"{what}: no finite ball")
    v, prec = last
    with precision(prec):
        if v.upper() < arb(2) ** -1100:
            return Enclosure(Fraction(0), TINY, f"{method};below-2^-1100", prec)
        lo, hi = arb_to_fraction(v)
    return Enclosure(max(lo, Fraction(0)), min(hi, Fraction(1)), method, prec)


def value(
    family: str,
    function: str,
    p: dict,
    rel_width: float = C.VALUE_REL_WIDTH,
) -> Enclosure:
    """Certified enclosure of cdf or sf for ncx2, ncf, nct, or ncbeta."""
    if function not in ("cdf", "sf"):
        raise ValueError(f"function must be cdf or sf, got {function!r}")
    x = _finite("x", float(p["x"]))
    if family == "ncx2":
        df = _pos("df", float(p["df"]))
        nc = _nonneg("nc", float(p["nc"]))
        fn = ncx2_cdf_ball if function == "cdf" else ncx2_sf_ball
        return _prob_enclosure(
            lambda: fn(arb(x), arb(df), arb(nc)), rel_width, "arb:poisson-gamma", f"ncx2.{function}"
        )
    if family == "ncf":
        dfn = _pos("dfn", float(p["dfn"]))
        dfd = _pos("dfd", float(p["dfd"]))
        nc = _nonneg("nc", float(p["nc"]))
        fn = ncf_cdf_ball if function == "cdf" else ncf_sf_ball
        return _prob_enclosure(
            lambda: fn(arb(x), arb(dfn), arb(dfd), arb(nc)),
            rel_width,
            "arb:poisson-beta",
            f"ncf.{function}",
        )
    if family == "ncbeta":
        a = _pos("a", float(p["a"]))
        b = _pos("b", float(p["b"]))
        nc = _nonneg("nc", float(p["nc"]))
        fn = ncbeta_cdf_ball if function == "cdf" else ncbeta_sf_ball
        return _prob_enclosure(
            lambda: fn(arb(x), arb(a), arb(b), arb(nc)),
            rel_width,
            "arb:poisson-beta",
            f"ncbeta.{function}",
        )
    if family == "nct":
        df = _pos("df", float(p["df"]))
        nc = _finite("nc", float(p["nc"]))
        fn = nct_cdf_ball if function == "cdf" else nct_sf_ball
        return _prob_enclosure(
            lambda: fn(arb(x), arb(df), arb(nc)),
            rel_width,
            "arb:lenth-as243",
            f"nct.{function}",
            max_prec=NCT_MAX_PREC,
        )
    raise ValueError(f"unknown noncentral family {family!r}")


def quantile(
    family: str,
    function: str,
    p: dict,
    rel_width: float = C.ROOT_REL_WIDTH,
    point_bits: int = POINT_BITS,
) -> Enclosure:
    """Certified enclosure of ppf or isf for ncx2, ncf, or nct via monotone root finding."""
    if function not in ("ppf", "isf"):
        raise ValueError(f"function must be ppf or isf, got {function!r}")
    prob = float(p["p"])
    if not (0.0 < prob < 1.0):
        raise ValueError(f"p must be in (0, 1), got {prob!r}")

    if family == "ncx2":
        df = _pos("df", float(p["df"]))
        nc = _nonneg("nc", float(p["nc"]))
        fn = ncx2_cdf_ball if function == "ppf" else ncx2_sf_ball
        G = lambda x: fn(x, arb(df), arb(nc)) - arb(prob)  # noqa: E731
        guess = max(1.0, df + nc)
        lower: Fraction | None = Fraction(0)
        label = "poisson-gamma"
        max_prec = MAX_PREC
    elif family == "ncf":
        dfn = _pos("dfn", float(p["dfn"]))
        dfd = _pos("dfd", float(p["dfd"]))
        nc = _nonneg("nc", float(p["nc"]))
        fn = ncf_cdf_ball if function == "ppf" else ncf_sf_ball
        G = lambda x: fn(x, arb(dfn), arb(dfd), arb(nc)) - arb(prob)  # noqa: E731
        guess = dfd * (dfn + nc) / (dfn * (dfd - 2.0)) if dfd > 2.0 else max(1.0, (dfn + nc) / dfn)
        lower = Fraction(0)
        label = "poisson-beta"
        max_prec = MAX_PREC
    elif family == "nct":
        df = _pos("df", float(p["df"]))
        nc = _finite("nc", float(p["nc"]))
        fn = nct_cdf_ball if function == "ppf" else nct_sf_ball
        G = lambda x: fn(x, arb(df), arb(nc)) - arb(prob)  # noqa: E731
        guess = nc
        lower = None
        label = "lenth-as243"
        max_prec = NCT_MAX_PREC
    else:
        raise ValueError(f"no quantile for noncentral family {family!r}")

    step = max(abs(Fraction(guess)), Fraction(1)) * Fraction(1, 2**10)
    br = certified_root(
        G,
        guess,
        increasing=function == "ppf",
        rel_width=rel_width,
        lower=lower,
        max_prec=max_prec,
        x_max=X_MAX,
        x_min=TINY if lower is not None else None,
        point_bits=point_bits,
        step=step,
    )
    return Enclosure(br.lo, br.hi, f"arb-root:{label}", br.prec)


# ------------------------------------------------------------------ power calculators


def _check_alpha(alpha: float) -> float:
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return alpha


@lru_cache(maxsize=4096)
def _t_crit(prob: float, side: str, df_q: Fraction, rel_width: float, point_bits: int) -> Enclosure:
    """Certified critical value bracket of central t(df_q)."""
    # Tighten critical bracket by 1e-6 extra so monotone composition keeps full target digits.
    c_rel = rel_width * 1e-6
    c_bits = max(point_bits, 200)
    df_f = float(df_q)
    if Fraction(df_f) == df_q:
        return C.quantile("t", side, prob, {"df": df_f}, c_rel, c_bits)
    fn = C.t_cdf if side == "ppf" else C.t_sf
    br = certified_root(
        lambda x: fn(x, rational_ball(df_q)) - arb(prob),
        1.0,
        increasing=side == "ppf",
        rel_width=c_rel,
        x_max=X_MAX,
        point_bits=c_bits,
    )
    return Enclosure(br.lo, br.hi, "arb-root:beta_lower", br.prec)


@lru_cache(maxsize=1024)
def _norm_crit(prob: float, side: str, rel_width: float, point_bits: int) -> Enclosure:
    return C.quantile("norm", side, prob, {}, rel_width * 1e-6, max(point_bits, 200))


@lru_cache(maxsize=4096)
def _f_crit(prob: float, dfn: float, dfd: float, rel_width: float, point_bits: int) -> Enclosure:
    return C.quantile(
        "f", "isf", prob, {"dfn": dfn, "dfd": dfd}, rel_width * 1e-6, max(point_bits, 200)
    )


@lru_cache(maxsize=1024)
def _chi2_crit(prob: float, df: float, rel_width: float, point_bits: int) -> Enclosure:
    return C.quantile("chi2", "isf", prob, {"df": df}, rel_width * 1e-6, max(point_bits, 200))


def _monotone_power_enclosure(
    eval_lo: Callable[[], arb],
    eval_hi: Callable[[], arb],
    rel_width: float,
    method: str,
    what: str,
    *,
    max_prec: int = MAX_PREC,
) -> Enclosure:
    """Evaluate certified lower and upper monotone endpoints ``[eval_lo(), eval_hi()]``."""
    prec = _start_prec(rel_width)
    last = None
    while prec <= max_prec:
        with precision(prec):
            v_lo = eval_lo()
            v_hi = eval_hi()
            if v_lo.is_finite() and v_hi.is_finite():
                if v_hi.upper() < arb(2) ** -1100:
                    return Enclosure(Fraction(0), TINY, f"{method};below-2^-1100", prec)
                lo_q, _ = arb_to_fraction(v_lo)
                _, hi_q = arb_to_fraction(v_hi)
                lo_q = max(lo_q, Fraction(0))
                hi_q = min(hi_q, Fraction(1))
                last = (lo_q, hi_q, prec)
                if hi_q - lo_q <= Fraction(rel_width) * max(hi_q, Fraction(1, 2**1100)):
                    break
        prec *= 2
    if last is None:
        raise EnclosureError(f"{what}: no finite ball")
    lo_q, hi_q, prec = last
    if hi_q < TINY:
        return Enclosure(Fraction(0), TINY, f"{method};below-2^-1100", prec)
    return Enclosure(lo_q, hi_q, method, prec)


def _t_power(
    es: float,
    df_q: Fraction,
    n_eff: Fraction,
    alpha: float,
    alt: str,
    rel_width: float,
    point_bits: int,
    what: str,
) -> Enclosure:
    if alt not in ("two-sided", "larger", "smaller"):
        raise ValueError(f"unsupported alternative {alt!r}")
    if not df_q > 0 or not n_eff > 0:
        raise ValueError(f"need positive df and n_eff, got df={df_q}, n_eff={n_eff}")
    alpha_ = alpha / 2.0 if alt == "two-sided" else alpha
    if alt == "two-sided" and Fraction(alpha_) != Fraction(alpha) / 2:
        raise ValueError(f"alpha / 2 is not exact for alpha={alpha!r}")

    es_q = Fraction(es)
    if alt == "two-sided":
        # c = t.isf(alpha/2, df) > 0; both SF(c) and CDF(-c) are decreasing in c.
        c = _t_crit(alpha_, "isf", df_q, rel_width, point_bits)
        assert c.lo is not None and c.hi is not None

        def eval_at(cx: Fraction) -> arb:
            df_a = rational_ball(df_q)
            delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
            ca = fraction_to_arb(cx)
            return nct_sf_ball(ca, df_a, delta) + nct_cdf_ball(-ca, df_a, delta)

        return _monotone_power_enclosure(
            lambda: eval_at(c.hi),
            lambda: eval_at(c.lo),
            rel_width,
            "arb:monotone-nct",
            what,
            max_prec=NCT_MAX_PREC,
        )
    if alt == "larger":
        c = _t_crit(alpha_, "isf", df_q, rel_width, point_bits)
        assert c.lo is not None and c.hi is not None

        def eval_at(cx: Fraction) -> arb:
            df_a = rational_ball(df_q)
            delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
            return nct_sf_ball(fraction_to_arb(cx), df_a, delta)

        return _monotone_power_enclosure(
            lambda: eval_at(c.hi),
            lambda: eval_at(c.lo),
            rel_width,
            "arb:monotone-nct",
            what,
            max_prec=NCT_MAX_PREC,
        )
    # alt == "smaller": c = t.ppf(alpha, df), CDF(c) is increasing in c.
    c = _t_crit(alpha_, "ppf", df_q, rel_width, point_bits)
    assert c.lo is not None and c.hi is not None

    def eval_at(cx: Fraction) -> arb:
        df_a = rational_ball(df_q)
        delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
        return nct_cdf_ball(fraction_to_arb(cx), df_a, delta)

    return _monotone_power_enclosure(
        lambda: eval_at(c.lo),
        lambda: eval_at(c.hi),
        rel_width,
        "arb:monotone-nct",
        what,
        max_prec=NCT_MAX_PREC,
    )


def _z_power(
    es: float,
    n_eff: Fraction,
    alpha: float,
    alt: str,
    rel_width: float,
    point_bits: int,
    what: str,
) -> Enclosure:
    if alt not in ("two-sided", "larger", "smaller"):
        raise ValueError(f"unsupported alternative {alt!r}")
    if not n_eff > 0:
        raise ValueError(f"need positive n_eff, got {n_eff}")
    alpha_ = alpha / 2.0 if alt == "two-sided" else alpha
    if alt == "two-sided" and Fraction(alpha_) != Fraction(alpha) / 2:
        raise ValueError(f"alpha / 2 is not exact for alpha={alpha!r}")

    es_q = Fraction(es)
    if alt == "two-sided":
        c = _norm_crit(alpha_, "isf", rel_width, point_bits)
        assert c.lo is not None and c.hi is not None

        def eval_at(cx: Fraction) -> arb:
            delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
            ca = fraction_to_arb(cx)
            return C.norm_sf(ca - delta) + C.norm_cdf(-ca - delta)

        return _monotone_power_enclosure(
            lambda: eval_at(c.hi), lambda: eval_at(c.lo), rel_width, "arb:monotone-norm", what
        )
    if alt == "larger":
        c = _norm_crit(alpha_, "isf", rel_width, point_bits)
        assert c.lo is not None and c.hi is not None

        def eval_at(cx: Fraction) -> arb:
            delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
            return C.norm_sf(fraction_to_arb(cx) - delta)

        return _monotone_power_enclosure(
            lambda: eval_at(c.hi), lambda: eval_at(c.lo), rel_width, "arb:monotone-norm", what
        )
    c = _norm_crit(alpha_, "ppf", rel_width, point_bits)
    assert c.lo is not None and c.hi is not None

    def eval_at(cx: Fraction) -> arb:
        delta = rational_ball(es_q) * rational_ball(n_eff).sqrt()
        return C.norm_cdf(fraction_to_arb(cx) - delta)

    return _monotone_power_enclosure(
        lambda: eval_at(c.lo), lambda: eval_at(c.hi), rel_width, "arb:monotone-norm", what
    )


def power(
    family: str,
    p: dict,
    rel_width: float = C.VALUE_REL_WIDTH,
    point_bits: int = POINT_BITS,
) -> Enclosure:
    """Certified power enclosure by monotone composition over certified critical values."""
    es = _finite("es", float(p["es"]))
    alpha = _check_alpha(float(p["alpha"]))

    if family == "ttest1":
        n = int(p["n"])
        if n < 2:
            raise ValueError(f"ttest1.power: n must be >= 2, got {n}")
        return _t_power(
            es,
            Fraction(n - 1),
            Fraction(n),
            alpha,
            str(p["alternative"]),
            rel_width,
            point_bits,
            "ttest1.power",
        )
    if family == "ttest2":
        n = int(p["n"])
        ratio = _pos("ratio", float(p["ratio"]))
        n1 = Fraction(n)
        n2 = n1 * Fraction(ratio)
        df_q = n1 + n2 - 2
        n_eff = n1 * n2 / (n1 + n2)
        return _t_power(
            es, df_q, n_eff, alpha, str(p["alternative"]), rel_width, point_bits, "ttest2.power"
        )
    if family == "ztest1":
        n = int(p["n"])
        if n < 1:
            raise ValueError(f"ztest1.power: n must be >= 1, got {n}")
        return _z_power(
            es, Fraction(n), alpha, str(p["alternative"]), rel_width, point_bits, "ztest1.power"
        )
    if family == "ztest2":
        n = int(p["n"])
        ratio = _pos("ratio", float(p["ratio"]))
        n1 = Fraction(n)
        n2 = n1 * Fraction(ratio)
        n_eff = n1 * n2 / (n1 + n2)
        return _z_power(
            es, n_eff, alpha, str(p["alternative"]), rel_width, point_bits, "ztest2.power"
        )
    if family == "anova":
        n = int(p["n"])
        k = int(p["k"])
        if not (k >= 2 and n > k):
            raise ValueError(f"anova.power: need k >= 2 and n > k, got n={n}, k={k}")
        dfn, dfd = float(k - 1), float(n - k)
        nc_q = Fraction(es) ** 2 * n
        c = _f_crit(alpha, dfn, dfd, rel_width, point_bits)
        assert c.lo is not None and c.hi is not None
        return _monotone_power_enclosure(
            lambda: ncf_sf_ball(fraction_to_arb(c.hi), arb(dfn), arb(dfd), rational_ball(nc_q)),
            lambda: ncf_sf_ball(fraction_to_arb(c.lo), arb(dfn), arb(dfd), rational_ball(nc_q)),
            rel_width,
            "arb:monotone-ncf",
            "anova.power",
        )
    if family == "ftest":
        dfn = _pos("dfn", float(p["dfn"]))
        dfd = _pos("dfd", float(p["dfd"]))
        ncc = int(p["ncc"])
        nc_q = Fraction(es) ** 2 * (Fraction(dfn) + Fraction(dfd) + ncc)
        if nc_q < 0:
            raise ValueError(f"ftest.power: noncentrality must be non-negative, got {nc_q}")
        c = _f_crit(alpha, dfn, dfd, rel_width, point_bits)
        assert c.lo is not None and c.hi is not None
        return _monotone_power_enclosure(
            lambda: ncf_sf_ball(fraction_to_arb(c.hi), arb(dfn), arb(dfd), rational_ball(nc_q)),
            lambda: ncf_sf_ball(fraction_to_arb(c.lo), arb(dfn), arb(dfd), rational_ball(nc_q)),
            rel_width,
            "arb:monotone-ncf",
            "ftest.power",
        )
    if family == "gof":
        n = int(p["n"])
        bins = int(p["bins"])
        ddof = int(p["ddof"])
        df = bins - 1 - ddof
        if not (n >= 1 and df >= 1):
            raise ValueError(f"gof.power: need n >= 1 and bins - 1 - ddof >= 1, got {p}")
        nc_q = Fraction(es) ** 2 * n
        c = _chi2_crit(alpha, float(df), rel_width, point_bits)
        assert c.lo is not None and c.hi is not None
        return _monotone_power_enclosure(
            lambda: ncx2_sf_ball(fraction_to_arb(c.hi), arb(df), rational_ball(nc_q)),
            lambda: ncx2_sf_ball(fraction_to_arb(c.lo), arb(df), rational_ball(nc_q)),
            rel_width,
            "arb:monotone-ncx2",
            "gof.power",
        )
    raise ValueError(f"unknown power family {family!r}")
