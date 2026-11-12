"""Scoring a results file against the vectors: LRE bounds, verdicts, ulps (docs/DESIGN.md 4).

``lre_bounds`` and ``verdict`` are ported from certtables (MIT), src/certtables/study.py at
commit 134b0c9f19a88721a47376903ce5abee91fadba0; ``miss_ulps`` from the 2026-11-09
four-library study's score.py. Tolerances per format:

- binary64: relative 1e-12, absolute floor DBL_MIN for probabilities (certtables v1 rule);
- binary32: the same number of ulps, relative 1e-12 * 2^29 = 5.4e-4, floor FLT_MIN.
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from statcensus.lre import EXACT_CAP, clip_lre
from statcensus.vectors import FORMATS, Vector

TOL = {
    "binary64": (1e-12, 2.0**-1022),
    "binary32": (1e-12 * 2**29, 2.0**-126),
}
DTYPE = {"binary64": "float64", "binary32": "float32"}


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
    vq, r, a = Fraction(v), Fraction(rel), Fraction(abs_)
    min_abs = Fraction(0) if lo <= 0 <= hi else min(abs(lo), abs(hi))
    max_abs = max(abs(lo), abs(hi))
    far = max(abs(vq - lo), abs(vq - hi))
    dist = Fraction(0) if lo <= vq <= hi else min(abs(vq - lo), abs(vq - hi))
    if far <= max(r * min_abs, a):
        return "correct"
    if dist > max(r * max_abs, a):
        return "wrong"
    return "undecided"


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


def out_of_range(vec: Vector) -> bool:
    """A non-probability reference outside the format's normal range (not scored)."""
    if vec.is_probability:
        return False
    _, emin, emax = FORMATS[vec.format]
    lo, hi = abs(vec.lo_q), abs(vec.hi_q)
    mx, mn = max(lo, hi), min(lo, hi)
    if mx == 0:
        return False
    return mx >= Fraction(2) ** emax or mn < Fraction(2) ** emin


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


def score_row(rec: dict, vec: Vector | None, fmt: str) -> Scored:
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
    v = parse_value(rec["value"])
    rel, floor = TOL[fmt]
    lo, hi = vec.lo_q, vec.hi_q
    vd = verdict(v, lo, hi, rel, floor if vec.is_probability else 0.0)
    lo_l, hi_l = lre_bounds(v, lo, hi)
    tiny = vec.is_probability and hi < Fraction(floor)
    return Scored(
        pid, api, vec.function, rec["value"], vd, lo_l, hi_l, miss_ulps(v, lo, hi, fmt), tiny
    )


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


def score_file(path: Path, vectors: dict[str, Vector]) -> tuple[dict, Iterator[Scored]]:
    meta, rows, complete = read_results(path)
    if not complete:
        raise ValueError(f"{path}: results file is incomplete")
    fmt = meta["format"]
    return meta, (score_row(r, vectors.get(r["id"]), fmt) for r in rows)
