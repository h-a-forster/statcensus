"""Scoring a results file against the vectors: LRE bounds, verdicts, ulps (docs/DESIGN.md 4).

``lre_bounds`` and ``verdict`` are ported from certtables (MIT), src/certtables/study.py at
commit 134b0c9f19a88721a47376903ce5abee91fadba0; ``miss_ulps`` from the 2026-11-09
four-library study's score.py. Tolerances per format:

- binary64: relative 1e-12, absolute floor DBL_MIN (certtables v1 rule);
- binary32: the same number of ulps, relative 1e-12 * 2^29 = 5.4e-4, floor FLT_MIN;
- binary16 and bfloat16: relative 2^(4-p) (8 to 16 ulps): the same-ulps rule would allow
  errors above 100% with 11 or 8 bits.

The absolute floor (the format's smallest normal number) applies to probabilities and to any
reference that lies entirely below the normal range. A second, tight tier uses relative
2^(2-p) (2 to 4 ulps) in every format. A reference beyond the format's range (|c| >= 2^emax,
including the ``inf`` rows of table v2) is matched only by an infinity of the right sign.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from statcensus.lre import EXACT_CAP, clip_lre
from statcensus.vectors import FORMATS, Vector

TOL = {
    "binary64": (1e-12, 2.0**-1022),
    "binary32": (1e-12 * 2**29, 2.0**-126),
    "binary16": (2.0**-7, 2.0**-14),
    "bfloat16": (2.0**-4, 2.0**-126),
}
#: The tight tier: relative 2^(2-p), 2 to 4 ulps of the reference.
TIGHT = {f: 2.0 ** (2 - FORMATS[f][0]) for f in TOL}
DTYPE = {
    "binary64": "float64",
    "binary32": "float32",
    "binary16": "float16",
    "bfloat16": "bfloat16",
}


def _log10(x: Fraction) -> float:
    """log10 of a positive rational without float underflow."""
    return math.log10(x.numerator) - math.log10(x.denominator)


def lre_bounds(v: float, lo: Fraction, hi: Fraction, cap: int = EXACT_CAP) -> tuple[float, float]:
    """(LRE_lo, LRE_hi) of ``v`` against every value in ``[lo, hi]``: relative error when the
    enclosure excludes 0 (quasi-convex in c, so the extremes are at the endpoints), absolute
    error when it contains 0."""
    if lo > hi:
        raise ValueError("lo > hi")
    if not math.isfinite(v):
        return math.nan, math.nan
    vq = Fraction(v)
    inside = lo <= vq <= hi
    if lo <= 0 <= hi:
        worst = max(abs(vq - lo), abs(vq - hi))
        best = Fraction(0) if inside else min(abs(vq - lo), abs(vq - hi))
    else:
        rel = [abs(vq - c) / abs(c) for c in (lo, hi)]
        worst = max(rel)
        best = Fraction(0) if inside else min(rel)

    def raw(err: Fraction) -> float:
        return math.inf if err == 0 else -_log10(err)

    return clip_lre(raw(worst), cap), clip_lre(raw(best), cap)


def verdict(v: float, lo: Fraction, hi: Fraction, rel: float, abs_: float) -> str:
    """``correct`` / ``wrong`` / ``undecided``. Sufficient conditions, so both labels are
    proofs: correct when the farthest endpoint is within the smallest tolerance over the
    enclosure, wrong when the distance exceeds the largest tolerance over it."""
    if not math.isfinite(v):
        return "wrong"
    vq, r, a = Fraction(v), _frac(rel), _frac(abs_)
    min_abs = Fraction(0) if lo <= 0 <= hi else min(abs(lo), abs(hi))
    max_abs = max(abs(lo), abs(hi))
    far = max(abs(vq - lo), abs(vq - hi))
    dist = Fraction(0) if lo <= vq <= hi else min(abs(vq - lo), abs(vq - hi))
    if far <= max(r * min_abs, a):
        return "correct"
    if dist > max(r * max_abs, a):
        return "wrong"
    return "undecided"


@lru_cache(maxsize=64)
def _frac(x: float) -> Fraction:
    return Fraction(x)


def ulp(c: Fraction, fmt: str) -> Fraction:
    prec, emin, _ = FORMATS[fmt]
    c = abs(c)
    if c == 0:
        return Fraction(2) ** (emin - prec + 1)
    e = c.numerator.bit_length() - c.denominator.bit_length()
    if Fraction(2) ** e > c:
        e -= 1
    elif Fraction(2) ** (e + 1) <= c:
        e += 1
    return Fraction(2) ** (max(e, emin) - prec + 1)


def miss_ulps(v: float, lo: Fraction, hi: Fraction, fmt: str) -> float:
    """Distance from ``v`` to the enclosure in ulps of the nearer end, in ``fmt``."""
    if not math.isfinite(v):
        return math.inf
    q = Fraction(v)
    if lo <= q <= hi:
        return 0.0
    near, end = (lo - q, lo) if q < lo else (q - hi, hi)
    try:
        return float(near / ulp(end, fmt))
    except OverflowError:
        return math.inf


def overflow_side(vec: Vector) -> int:
    """+1 (-1) when the reference lies entirely at or above 2^emax (at or below -2^emax) of
    the row's format, so the correctly rounded answer is +inf (-inf); 0 otherwise."""
    if vec.overflow:
        return vec.overflow
    big = Fraction(2) ** FORMATS[vec.format][2]
    if vec.lo_q >= big:
        return 1
    if vec.hi_q <= -big:
        return -1
    return 0


def out_of_range(vec: Vector) -> bool:
    """A reference that straddles the overflow threshold of its format: between the largest
    finite number and 2^emax the rounded answer is either; not scored."""
    if vec.overflow:
        return False
    prec, _, emax = FORMATS[vec.format]
    top = (2 - Fraction(2) ** (1 - prec)) * Fraction(2) ** (emax - 1)
    lo, hi = abs(vec.lo_q), abs(vec.hi_q)
    mx, mn = max(lo, hi), min(lo, hi)
    if vec.lo_q < 0 < vec.hi_q:
        mn = Fraction(0)
    return mx >= top and mn < Fraction(2) ** emax


def parse_value(s: str) -> float:
    if s in ("inf", "-inf", "nan"):
        return float(s)
    return float.fromhex(s)


@dataclass(frozen=True)
class Scored:
    id: str
    api: str
    function: str
    value: str
    status: str  # correct | wrong | undecided | error | out-of-range | dtype | no-ref
    lre_lo: float
    lre_hi: float
    ulps: float
    tiny: bool  # reference below the format's normal range (scored by verdict only)
    note: str = ""
    tight: str = ""  # verdict at the tight tier (relative 2^(2-p)); "" when not scored
    warned: bool = False  # the target emitted a warning with this result


def score_row(rec: dict, vec: Vector | None, fmt: str) -> Scored:
    """Verdicts, LRE bounds and ulps of one results row against its vector row."""
    s = _score_row(rec, vec, fmt)
    return replace(s, warned=True) if rec.get("warnings") else s


def _score_row(rec: dict, vec: Vector | None, fmt: str) -> Scored:
    api, pid = rec["api"], rec["id"]
    nan = math.nan
    if vec is None:
        return Scored(pid, api, "", rec.get("value", ""), "no-ref", nan, nan, nan, False)
    if "error" in rec:
        return Scored(pid, api, vec.function, "", "error", nan, nan, nan, False, rec["error"])
    if out_of_range(vec):
        return Scored(pid, api, vec.function, rec["value"], "out-of-range", nan, nan, nan, False)
    if rec.get("dtype") != DTYPE[fmt]:
        return Scored(
            pid,
            api,
            vec.function,
            rec["value"],
            "dtype",
            nan,
            nan,
            nan,
            False,
            f"returned {rec.get('dtype')}",
        )
    status, lo_l, hi_l, ulps, tiny, tight = _value_verdicts(vec, fmt, rec["value"])
    return Scored(
        pid, api, vec.function, rec["value"], status, lo_l, hi_l, ulps, tiny, "", tight
    )  # fmt: skip


#: (row sha, format, value) -> verdicts. Releases, devices and aliased APIs often return
#: the same value at a point; the exact rational work is done once per distinct value.
_VERDICTS: dict[tuple[str, str, str], tuple] = {}


def _value_verdicts(vec: Vector, fmt: str, value: str) -> tuple:
    key = (vec.sha, fmt, value)
    hit = _VERDICTS.get(key)
    if hit is not None:
        return hit
    v = parse_value(value)
    rel, floor = TOL[fmt]
    side = overflow_side(vec)
    if side:
        ok = math.isinf(v) and (v > 0) == (side > 0)
        vd = "correct" if ok else "wrong"
        lre = float(EXACT_CAP) if ok else (math.nan if math.isnan(v) else 0.0)
        out = (vd, lre, lre, 0.0 if ok else math.inf, False, vd)
    else:
        lo, hi = vec.lo_q, vec.hi_q
        tiny = max(abs(lo), abs(hi)) < Fraction(floor)
        abs_ = floor if vec.is_probability or tiny else 0.0
        vd = verdict(v, lo, hi, rel, abs_)
        tight = verdict(v, lo, hi, TIGHT[fmt], abs_)
        if lo == 0 < hi and vd == "wrong":
            # A quantile below 2^-1100 (table v2) is positive, so a wrong value (at least
            # DBL_MIN away) has no correct relative digit; its absolute error would read as 15.
            lo_l = hi_l = 0.0
        else:
            lo_l, hi_l = lre_bounds(v, lo, hi)
        out = (vd, lo_l, hi_l, miss_ulps(v, lo, hi, fmt), tiny, tight)
    _VERDICTS[key] = out
    return out


def read_results(path: Path) -> tuple[dict, list[dict], bool]:
    """(meta, rows, complete) of a results file (.jsonl or .jsonl.gz)."""
    opener = gzip.open if path.suffix == ".gz" else open
    meta: dict = {}
    rows: list[dict] = []
    complete = False
    with opener(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.endswith("\n"):
                break
            rec = json.loads(ln)
            if "meta" in rec:
                meta = rec["meta"]
            elif "end" in rec:
                complete = True
            else:
                rows.append(rec)
    return meta, rows, complete
