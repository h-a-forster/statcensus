"""Enclosures: certified (Arb balls) and exact (rationals). Nothing here may import a target
library: the vectors must not depend on an implementation under test (docs/DESIGN.md 2)."""

from __future__ import annotations

from fractions import Fraction

from flint import arb

from statcensus.enclose import autodiff, continuous, exact, noncentral, objects
from statcensus.enclose.arbutil import (
    EnclosureError,
    RootOutOfRange,
    arb_to_fraction,
    precision,
)
from statcensus.enclose.continuous import TINY, X_MAX, Enclosure
from statcensus.points import Point
from statcensus.vectors import TABLE, TABLES, TableSpec

__all__ = ["Enclosure", "enclose_point"]


def _exact(value: Fraction, method: str) -> Enclosure:
    return Enclosure(value, value, f"exact:{method}", 0, "exact")


def _norm_loc_scale(fn: str, p: dict, spec: TableSpec) -> Enclosure:
    """Normal(loc, scale) logpdf, cdf and ppf at exact doubles (battery 4)."""
    loc, scale = Fraction(float(p["loc"])), Fraction(float(p["scale"]))
    if not scale > 0:
        raise ValueError("scale must be positive")
    if fn == "ppf":
        z = continuous.quantile(
            "norm", "ppf", float(p["p"]), {}, spec.root_rel_width, spec.point_bits
        )
        return Enclosure(loc + scale * z.lo, loc + scale * z.hi, z.method, z.prec)
    # (x - loc) / scale is an exact rational; the ball for it comes from exact Arb points.
    from statcensus.enclose.arbutil import rational_ball

    zq = (Fraction(float(p["x"])) - loc) / scale
    prec = 128
    while prec <= 1024:
        with precision(prec):
            z = rational_ball(zq)
            if fn == "cdf":
                v = continuous.norm_cdf(z)
            elif fn == "logpdf":
                v = -(z * z) / 2 - arb(scale.numerator).log() + arb(scale.denominator).log()
                v -= (2 * arb.pi()).log() / 2
            else:
                raise ValueError(f"no enclosure for norm.{fn} with loc and scale")
            if v.is_finite() and v.rad() <= abs(v.mid()) * arb(spec.value_rel_width):
                lo, hi = arb_to_fraction(v)
                if fn == "cdf":
                    lo, hi = max(lo, Fraction(0)), min(hi, Fraction(1))
                return Enclosure(lo, hi, f"arb:{'erfc' if fn == 'cdf' else 'log'}", prec)
        prec *= 2
    raise EnclosureError(f"norm.{fn}: no tight ball")


def cp_alpha(p: dict) -> float:
    """``alpha`` of a Clopper-Pearson point: given (table v1) or ``1 - level`` (v2), which is
    exact for a level in [1/2, 1) (Sterbenz) and checked here."""
    if "alpha" in p:
        return float(p["alpha"])
    level = float(p["level"])
    alpha = 1.0 - level
    if Fraction(alpha) != 1 - Fraction(level):
        raise ValueError(f"1 - level is not exact for level={level!r}")
    return alpha


def _quantile(fam: str, fn: str, prob: float, params: dict, spec: TableSpec) -> Enclosure:
    """A quantile; on table v2 a quantile proved beyond the search range gets an enclosure
    too: ``[0, 2^-1100]`` below it, ``[2^1100, inf]`` (``hi`` None) or ``[-inf, -2^1100]``
    beyond it (docs/VECTORS.md section 1)."""
    try:
        return continuous.quantile(fam, fn, prob, params, spec.root_rel_width, spec.point_bits)
    except RootOutOfRange as exc:
        if not spec.out_of_range_rows:
            raise
        label = continuous.FAMILIES[fam][3]
        lower = continuous.FAMILIES[fam][4]
        if exc.side == "below" and lower == 0.0:
            return Enclosure(Fraction(0), TINY, f"arb-root:{label};below-2^-1100", 0)
        if exc.side == "beyond" and exc.limit is not None:
            if exc.limit > 0:
                return Enclosure(X_MAX, None, f"arb-root:{label};beyond-2^1100", 0)
            return Enclosure(None, -X_MAX, f"arb-root:{label};beyond-2^1100", 0)
        raise


def _nc_quantile(fam: str, fn: str, p: dict, spec: TableSpec) -> Enclosure:
    """A noncentral quantile with the same out-of-range row convention as :func:`_quantile`."""
    try:
        return noncentral.quantile(fam, fn, p, spec.root_rel_width, spec.point_bits)
    except RootOutOfRange as exc:
        if not spec.out_of_range_rows:
            raise
        labels = {"ncx2": "poisson-gamma", "ncf": "poisson-beta", "nct": "lenth-as243"}
        label = labels[fam]
        if exc.side == "below" and fam in ("ncx2", "ncf"):
            return Enclosure(Fraction(0), TINY, f"arb-root:{label};below-2^-1100", 0)
        if exc.side == "beyond" and exc.limit is not None:
            if exc.limit > 0:
                return Enclosure(X_MAX, None, f"arb-root:{label};beyond-2^1100", 0)
            return Enclosure(None, -X_MAX, f"arb-root:{label};beyond-2^1100", 0)
        raise


def enclose_point(pt: Point, table: str = TABLE) -> Enclosure:
    """Enclosure for one point of any vector set, to the precision of ``table``."""
    spec = TABLES[table]
    p = pt.p
    fam, fn = pt.family, pt.function
    if "wrt" in p:
        return autodiff.derivative(fam, fn, p, spec.value_rel_width, spec.point_bits)
    if fam == "norm" and "scale" in p:
        return _norm_loc_scale(fn, p, spec)
    if fam == "gamma" and fn == "logpdf":
        return objects.logpdf(fam, p, spec.value_rel_width)
    if fam == "gamma" and fn in ("ppf", "isf"):
        # the unit-scale quantile times the scale (exact rationals; range rows included)
        sc = Fraction(float(p["scale"]))
        if not sc > 0:
            raise ValueError("scale must be positive")
        q = _quantile("gamma", fn, float(p["p"]), {"shape": float(p["shape"])}, spec)
        lo = None if q.lo is None else q.lo * sc
        return Enclosure(lo, None if q.hi is None else q.hi * sc, q.method, q.prec, q.kind)
    if fam == "gamma":
        return objects.gamma(fn, p, spec.value_rel_width)
    if fn in ("logcdf", "logsf") and fam in continuous.FAMILIES:
        params = {k: float(v) for k, v in p.items() if k != "x"}
        return objects.log_tail(fam, fn, float(p["x"]), params, spec.value_rel_width)
    if fn == "logpdf":
        return objects.logpdf(fam, p, spec.value_rel_width)
    if fn == "logpmf":
        return objects.logpmf(fam, p, spec.value_rel_width)
    if fam in ("expon", "cauchy", "laplace"):
        return getattr(objects, fam)(fn, p, spec.value_rel_width)
    if fam in ("ncx2", "ncf", "nct", "ncbeta"):
        if fn in ("cdf", "sf"):
            return noncentral.value(fam, fn, p, spec.value_rel_width)
        return _nc_quantile(fam, fn, p, spec)
    if fn == "power":
        return noncentral.power(fam, p, spec.value_rel_width, spec.point_bits)
    if fam in continuous.FAMILIES:
        params = {k: float(v) for k, v in p.items() if k not in ("x", "p")}
        if fn in ("cdf", "sf"):
            return continuous.value(fam, fn, float(p["x"]), params, spec.value_rel_width)
        return _quantile(fam, fn, float(p["p"]), params, spec)
    if fam == "cp":
        route = continuous.clopper_pearson if spec.cp_route == "beta" else None
        route = route or continuous.clopper_pearson_sum
        return route(
            int(p["k"]), int(p["n"]), cp_alpha(p), fn, spec.root_rel_width, spec.point_bits
        )
    if fam == "binom":
        f = exact.binom_cdf if fn == "cdf" else exact.binom_sf
        return _exact(f(int(p["k"]), int(p["n"]), float(p["p"])), "binomial-sum")
    if fam == "fisher":
        a, b, c, d = (int(v) for v in str(p["table"]).split(","))
        return _exact(exact.fisher_pvalue(a, b, c, d, str(p["alternative"])), "hypergeometric")
    if fam == "wilcoxon":
        return _exact(
            exact.wilcoxon_pvalue(int(p["n"]), int(p["w"]), str(p["alternative"])),
            "subset-sum-counts",
        )
    if fam == "mannwhitney":
        v = exact.mannwhitney_pvalue(int(p["m"]), int(p["n"]), int(p["u"]), str(p["alternative"]))
        return _exact(v, "gaussian-binomial")
    if fam == "ks":
        f = exact.ks_cdf if fn == "cdf" else exact.ks_sf
        method = "durbin-matrix" if float(p["d"]) < 0.5 else "birnbaum-tingey"
        return _exact(f(int(p["n"]), float(p["d"])), method)
    raise ValueError(f"no enclosure for {pt.id}")
