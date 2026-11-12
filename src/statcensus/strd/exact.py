# Ported from strdcheck (MIT), src/strdcheck/exact.py at commit
# 9d065b48b206c6d6d4f32fd386b07ed9594f6e15 (v0.1.0, https://github.com/h-a-forster/strdcheck).
"""Exact references and representation ceilings (``docs/DESIGN.md`` sections 4.6, 4.7, 5.3).

Univariate, ANOVA and linear statistics are computed in exact rational arithmetic
(:class:`fractions.Fraction`) from one of three versions of the data:

- ``"dec"``: the decimal strings as printed by NIST (must reproduce the certified values),
- ``"f64"``: each value rounded to float64 (``Fraction(float(s))`` is exact),
- ``"f32"``: each value rounded to float64 and then to float32 (the path engines take).

Square roots are taken in :mod:`decimal` at 60 significant digits; all results are returned
as :class:`decimal.Decimal`. The *representation ceiling* of a quantity for a dtype is the
LRE of the exact statistic of the rounded data against the certified value: no engine
working on that dtype can be expected to beat it, so engine results are judged on their
*deficit* below the ceiling.

Nonlinear references use mpmath (imported lazily): Gauss-Newton refinement from the
certified parameters at 40 digits, on the decimal or float64-rounded data.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Literal

from statcensus.lre import clip_lre
from statcensus.strd.parse import Certified, Dataset

Kind = Literal["dec", "f64", "f32"]
KINDS: tuple[Kind, ...] = ("dec", "f64", "f32")
PREC = 60


# --- conversions ---------------------------------------------------------------------------


def to_fractions(strings: Sequence[str], kind: Kind = "dec") -> list[Fraction]:
    """Exact rationals of decimal strings as given, or after rounding to float64/float32."""
    if kind == "dec":
        return [Fraction(s) for s in strings]
    if kind == "f64":
        return [Fraction(float(s)) for s in strings]
    if kind == "f32":
        return [Fraction(struct.unpack("<f", struct.pack("<f", float(s)))[0]) for s in strings]
    raise ValueError(f"unknown kind {kind!r}")


def to_decimal(q: Fraction | int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        q = Fraction(q)
        return Decimal(q.numerator) / Decimal(q.denominator)


def sqrt_fraction(q: Fraction) -> Decimal:
    """Square root of a non-negative rational to ``PREC`` significant digits."""
    if q < 0:
        raise ValueError("negative argument")
    with localcontext() as ctx:
        ctx.prec = PREC + 5
        r = (Decimal(q.numerator) / Decimal(q.denominator)).sqrt()
        ctx.prec = PREC
        return +r


def certified_decimal(c: Certified) -> Decimal:
    return Decimal(c.text)


def lre_decimal(value: Decimal, certified: Certified) -> tuple[float, float]:
    """``(raw, reported)`` LRE of a high-precision value, computed in decimal arithmetic."""
    c = certified_decimal(certified)
    with localcontext() as ctx:
        ctx.prec = PREC
        err = abs(value - c)
        if err == 0:
            raw = math.inf
        elif c == 0:
            raw = -float(err.log10())
        else:
            raw = -float((err / abs(c)).log10())
    return raw, clip_lre(raw, certified.cap)


# --- univariate (DESIGN 4.2) ------------------------------------------------------------------


def univariate(values: Sequence[Fraction]) -> dict[str, Decimal]:
    """Exact mean, sample SD (n - 1) and lag-1 autocorrelation r(1)."""
    n = len(values)
    if n < 2:
        raise ValueError("need at least two values")
    mean = sum(values, Fraction(0)) / n
    d = [v - mean for v in values]
    ss = sum((x * x for x in d), Fraction(0))
    out = {"mean": to_decimal(mean), "sd": sqrt_fraction(ss / (n - 1))}
    if ss != 0:
        num = sum((d[i] * d[i - 1] for i in range(1, n)), Fraction(0))
        out["r1"] = to_decimal(num / ss)
    return out


# --- one-way ANOVA (DESIGN 4.3) ---------------------------------------------------------------


def anova(groups: Sequence[str], values: Sequence[Fraction]) -> dict[str, Decimal]:
    """Exact one-way ANOVA quantities; groups are labels, in any order."""
    by: dict[str, list[Fraction]] = {}
    for g, v in zip(groups, values, strict=True):
        by.setdefault(g, []).append(v)
    k = len(by)
    n_tot = len(values)
    grand = sum(values, Fraction(0)) / n_tot
    ss_b = Fraction(0)
    ss_w = Fraction(0)
    for vals in by.values():
        m = sum(vals, Fraction(0)) / len(vals)
        ss_b += len(vals) * (m - grand) ** 2
        ss_w += sum(((v - m) ** 2 for v in vals), Fraction(0))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (n_tot - k)
    out = {
        "ss_between": to_decimal(ss_b),
        "ms_between": to_decimal(ms_b),
        "ss_within": to_decimal(ss_w),
        "ms_within": to_decimal(ms_w),
        "resid_sd": sqrt_fraction(ms_w),
    }
    if ss_b + ss_w != 0:  # all values equal (possible after float32 rounding)
        out["r2"] = to_decimal(ss_b / (ss_b + ss_w))
    if ms_w != 0:
        out["f"] = to_decimal(ms_b / ms_w)
    return out


# --- linear least squares (DESIGN 4.4) ----------------------------------------------------------


def _invert(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan inverse of a non-singular rational matrix."""
    p = len(a)
    m = [row[:] + [Fraction(int(i == j)) for j in range(p)] for i, row in enumerate(a)]
    for col in range(p):
        piv = next((r for r in range(col, p) if m[r][col] != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular matrix")
        m[col], m[piv] = m[piv], m[col]
        inv = 1 / m[col][col]
        m[col] = [v * inv for v in m[col]]
        for r in range(p):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [vr - f * vc for vr, vc in zip(m[r], m[col], strict=True)]
    return [row[p:] for row in m]


def design_columns(ds: Dataset, kind: Kind = "dec") -> list[list[Fraction]]:
    """Exact columns of X for a linear dataset (powers taken exactly of the rounded x)."""
    spec = ds.linear_spec()
    n = ds.n
    cols: list[list[Fraction]] = []
    if spec.intercept:
        cols.append([Fraction(1)] * n)
    if spec.degree is not None:
        x = to_fractions(ds.raw["x"], kind)
        for j in range(1, spec.degree + 1):
            cols.append([v**j for v in x])
    else:
        for c in spec.predictors:
            cols.append(to_fractions(ds.raw[c], kind))
    return cols


def linear(
    cols: Sequence[Sequence[Fraction]],
    y: Sequence[Fraction],
    names: Sequence[str],
    *,
    intercept: bool,
) -> dict[str, Decimal]:
    """Exact OLS coefficients, SEs, residual SD and R² (uncentred without intercept)."""
    p = len(cols)
    n = len(y)
    a = [
        [
            sum((ci * cj for ci, cj in zip(cols[i], cols[j], strict=True)), Fraction(0))
            for j in range(p)
        ]
        for i in range(p)
    ]
    rhs = [sum((ci * yi for ci, yi in zip(cols[i], y, strict=True)), Fraction(0)) for i in range(p)]
    inv = _invert(a)
    b = [sum((inv[i][j] * rhs[j] for j in range(p)), Fraction(0)) for i in range(p)]
    rss = Fraction(0)
    for r in range(n):
        fit = sum((b[j] * cols[j][r] for j in range(p)), Fraction(0))
        rss += (y[r] - fit) ** 2
    s2 = rss / (n - p)
    if intercept:
        ybar = sum(y, Fraction(0)) / n
        tss = sum(((v - ybar) ** 2 for v in y), Fraction(0))
    else:
        tss = sum((v * v for v in y), Fraction(0))
    out: dict[str, Decimal] = {}
    for j, name in enumerate(names):
        out[name] = to_decimal(b[j])
        out[f"se_{name}"] = sqrt_fraction(s2 * inv[j][j])
    out["resid_sd"] = sqrt_fraction(s2)
    out["r2"] = to_decimal(1 - rss / tss)
    return out


# --- dataset-level references and ceilings ---------------------------------------------------


def reference(ds: Dataset, kind: Kind = "dec") -> dict[str, Decimal]:
    """Exact statistics of ``ds`` (univariate, ANOVA, linear) for one data version."""
    if ds.suite == "univariate":
        return univariate(to_fractions(ds.raw["y"], kind))
    if ds.suite == "anova":
        g, v = ds.columns
        return anova(ds.raw[g], to_fractions(ds.raw[v], kind))
    if ds.suite == "linear":
        spec = ds.linear_spec()
        return linear(
            design_columns(ds, kind),
            to_fractions(ds.raw["y"], kind),
            spec.param_names(),
            intercept=spec.intercept,
        )
    raise ValueError(f"no exact rational reference for suite {ds.suite!r}; see nonlinear_refine")


@dataclass(frozen=True, slots=True)
class Ceiling:
    """Representation ceiling of one certified quantity."""

    name: str
    dec: float  # LRE of the exact statistic of the decimal data (V1; should be >= cap - 1)
    f64: float  # ceiling for float64 engines (reported LRE scale)
    f32: float  # ceiling for float32 engines


def ceilings(ds: Dataset) -> dict[str, Ceiling]:
    """Ceilings for every finite certified quantity of a univariate/ANOVA/linear dataset."""
    refs = {k: reference(ds, k) for k in KINDS}
    out: dict[str, Ceiling] = {}
    for name, cert in ds.certified.items():
        if not math.isfinite(cert.value):
            continue
        vals = []
        for k in KINDS:
            v = refs[k].get(name)
            vals.append(math.nan if v is None else lre_decimal(v, cert)[1])
        out[name] = Ceiling(name, *vals)
    return out


# --- tiled data (DESIGN 4.7) --------------------------------------------------------------------
