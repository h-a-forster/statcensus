"""Enclosures: certified (Arb balls) and exact (rationals). Nothing here may import a target
library: the vectors must not depend on an implementation under test (docs/DESIGN.md 2)."""

from __future__ import annotations

from fractions import Fraction

from flint import arb

from statcensus.enclose import continuous, exact
from statcensus.enclose.arbutil import EnclosureError, arb_to_fraction, precision
from statcensus.enclose.continuous import Enclosure
from statcensus.points import Point

__all__ = ["Enclosure", "enclose_point"]


def _exact(value: Fraction, method: str) -> Enclosure:
    return Enclosure(value, value, f"exact:{method}", 0, "exact")


def _norm_loc_scale(fn: str, p: dict) -> Enclosure:
    """Normal(loc, scale) logpdf, cdf and ppf at exact doubles (battery 4)."""
    loc, scale = Fraction(float(p["loc"])), Fraction(float(p["scale"]))
    if not scale > 0:
        raise ValueError("scale must be positive")
    if fn == "ppf":
        z = continuous.quantile("norm", "ppf", float(p["p"]), {})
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
            if v.is_finite() and v.rad() <= abs(v.mid()) * arb(continuous.VALUE_REL_WIDTH):
                lo, hi = arb_to_fraction(v)
                if fn == "cdf":
                    lo, hi = max(lo, Fraction(0)), min(hi, Fraction(1))
                return Enclosure(lo, hi, f"arb:{'erfc' if fn == 'cdf' else 'log'}", prec)
        prec *= 2
    raise EnclosureError(f"norm.{fn}: no tight ball")


def enclose_point(pt: Point) -> Enclosure:
    """Enclosure for one point of any vector set."""
    p = pt.p
    fam, fn = pt.family, pt.function
    if fam == "norm" and "scale" in p:
        return _norm_loc_scale(fn, p)
    if fam in continuous.FAMILIES:
        params = {k: float(v) for k, v in p.items() if k not in ("x", "p")}
        if fn in ("cdf", "sf"):
            return continuous.value(fam, fn, float(p["x"]), params)
        return continuous.quantile(fam, fn, float(p["p"]), params)
    if fam == "cp":
        return continuous.clopper_pearson(int(p["k"]), int(p["n"]), float(p["alpha"]), fn)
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
