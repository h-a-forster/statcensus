"""The vector sets: which points each set holds, in binary64 and binary32 (docs/DESIGN.md
section 3).

``grid`` and ``random`` are certtables v1's points (group-sequential rows left out), so a
statcensus row can be compared with the certtables row of the same id. ``everyday``,
``beta``, ``objects`` and every binary32 set are new here.
"""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Callable, Iterator

from statcensus.points import (
    RANDOM_FAMILIES,
    Point,
    _logu,
    deterministic_grid,
    random_points,
)

# ------------------------------------------------------------------------ everyday range
# Parameters and arguments as they appear in ordinary statistical work: small or integer
# degrees of freedom, arguments in the bulk, conventional significance levels. The rate
# over this set answers "how often is the everyday call wrong", which the log-uniform
# draws (heavy in the tails) cannot. Chi2(50).cdf(50) is on it.

EVERYDAY_P = (
    1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75,
    0.9, 0.95, 0.975, 0.99, 0.995, 0.999,
)  # fmt: skip
EVERYDAY_NORM_X = tuple(i / 4 for i in range(-32, 33))
EVERYDAY_T_DF = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 1000.0)
EVERYDAY_T_X = (
    -10.0, -5.0, -3.0, -2.5, -2.0, -1.96, -1.645, -1.0, -0.5, 0.0, 0.5, 1.0, 1.645, 1.96,
    2.0, 2.5, 3.0, 5.0, 10.0,
)  # fmt: skip
EVERYDAY_CHI2_DF = (
    1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0,
)  # fmt: skip
EVERYDAY_CHI2_REL_X = (0.25, 0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0)
EVERYDAY_F_DF = (
    (1.0, 10.0), (1.0, 100.0), (2.0, 20.0), (3.0, 30.0), (4.0, 50.0), (5.0, 100.0),
    (10.0, 10.0), (10.0, 100.0), (20.0, 200.0), (50.0, 1000.0),
)  # fmt: skip
EVERYDAY_F_X = (0.25, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)
EVERYDAY_BETA_AB = (
    (0.5, 0.5), (1.0, 1.0), (1.0, 3.0), (2.0, 5.0), (5.0, 2.0), (2.0, 2.0), (10.0, 10.0),
    (20.0, 80.0), (100.0, 100.0),
)  # fmt: skip
EVERYDAY_BETA_X = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
EVERYDAY_BINOM = (
    (10, 0.5), (20, 0.3), (50, 0.1), (100, 0.5), (100, 0.05), (1000, 0.5), (1000, 0.01),
)  # fmt: skip
EVERYDAY_CP_N = (10, 20, 50, 100, 200, 500, 1000)


def _cont(family: str, dfs: list[dict[str, float]], xs) -> Iterator[Point]:
    for params in dfs:
        items = tuple(params.items())
        xgrid = xs(params) if callable(xs) else xs
        for fn in ("cdf", "sf"):
            for x in xgrid:
                yield Point(family, fn, (*items, ("x", float(x))))
        for fn in ("ppf", "isf"):
            for p in EVERYDAY_P:
                yield Point(family, fn, (*items, ("p", float(p))))


def everyday_points() -> list[Point]:
    """The everyday-range set, in a fixed order."""
    pts: list[Point] = []
    pts += _cont("norm", [{}], EVERYDAY_NORM_X)
    pts += _cont("t", [{"df": d} for d in EVERYDAY_T_DF], EVERYDAY_T_X)
    pts += _cont(
        "chi2",
        [{"df": d} for d in EVERYDAY_CHI2_DF],
        lambda prm: [prm["df"] * r for r in EVERYDAY_CHI2_REL_X],
    )
    pts += _cont("f", [{"dfn": a, "dfd": b} for a, b in EVERYDAY_F_DF], EVERYDAY_F_X)
    pts += _cont("beta", [{"a": a, "b": b} for a, b in EVERYDAY_BETA_AB], EVERYDAY_BETA_X)
    for n, p in EVERYDAY_BINOM:
        sd = math.sqrt(n * p * (1 - p))
        ks = {round(n * p + z * sd) for z in (-3, -2, -1, 0, 1, 2, 3)}
        for k in sorted(k for k in ks if 0 <= k < n):
            for fn in ("cdf", "sf"):
                pts.append(Point("binom", fn, (("n", n), ("p", p), ("k", k))))
    for n in EVERYDAY_CP_N:
        for k in sorted({0, 1, n // 20, n // 10, n // 2, n - 1, n}):
            for side in ("lower", "upper"):
                pts.append(Point("cp", side, (("n", n), ("k", k), ("alpha", 0.05))))
    return pts


# ------------------------------------------------------------------------------- beta
# The beta extension of the 2026-11-09 four-library study (same seed and measure). Points
# with both shapes at or above BETA_SLOW are left out: Arb's beta_lower takes minutes there.
BETA_SEED = "20261109:beta"
BETA_SLOW = 5000.0
BETA_GRID_AB = (
    (0.5, 0.5), (1.0, 3.0), (2.0, 2.0), (2.5, 3.5), (10.0, 1.0), (10.0, 10.0), (50.0, 200.0),
    (100.0, 100.0), (1000.0, 1000.0), (1e4, 1e4), (1e5, 1e5),
)  # fmt: skip


def beta_points() -> list[Point]:
    rng = random.Random(BETA_SEED)
    out: dict[str, Point] = {}
    for a, b in BETA_GRID_AB:
        for x in (1e-10, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999):
            for fn in ("cdf", "sf"):
                pt = Point("beta", fn, (("a", a), ("b", b), ("x", x)))
                out[pt.id] = pt
        for p in (1e-300, 1e-100, 1e-30, 1e-10, 1e-3, 0.05, 0.5, 0.95):
            for fn in ("ppf", "isf"):
                pt = Point("beta", fn, (("a", a), ("b", b), ("p", p)))
                out[pt.id] = pt
    for _ in range(1200):
        a, b = _logu(rng, 0.1, 1e5), _logu(rng, 0.1, 1e5)
        fn = rng.choice(("cdf", "sf", "ppf", "isf"))
        if fn in ("cdf", "sf"):
            m = a / (a + b)
            x = float(f"{min(0.999999, m * 10 ** rng.uniform(-2, 0.3)):.6g}")
            pt = Point("beta", fn, (("a", a), ("b", b), ("x", x)))
        else:
            pt = Point("beta", fn, (("a", a), ("b", b), ("p", _logu(rng, 1e-300, 0.5))))
        out.setdefault(pt.id, pt)
    return [p for p in out.values() if not (float(p.p["a"]) >= BETA_SLOW <= float(p.p["b"]))]


# ---------------------------------------------------------- distribution objects (stub)
# Battery 4 starts with one family: Normal(loc, scale) log_prob, cdf and icdf through the
# frameworks' distribution objects, at non-standard loc and scale.
OBJECTS_SEED = "20261113:objects"


def objects_points(n: int = 600) -> list[Point]:
    rng = random.Random(OBJECTS_SEED)
    out: dict[str, Point] = {}
    for _ in range(n):
        loc = rng.choice((-1, 1)) * _logu(rng, 1e-3, 1e3)
        scale = _logu(rng, 1e-3, 1e3)
        fn = rng.choice(("logpdf", "cdf", "ppf"))
        last: tuple[str, float]
        if fn == "ppf":
            last = ("p", _logu(rng, 1e-30, 0.5))
        else:
            z = rng.choice((-1, 1)) * _logu(rng, 1e-3, 30.0)
            last = ("x", float(f"{loc + scale * z:.6g}"))
        pt = Point("norm", fn, (("loc", loc), ("scale", scale), last))
        out.setdefault(pt.id, pt)
    return list(out.values())


# ----------------------------------------------------------------------------- binary32


def f32(x: float) -> float:
    """Nearest binary32 as the exact double; inf on overflow."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf


#: Families with binary32 sets. Discrete families and Clopper-Pearson take integers or a
#: level that the frameworks route through other functions; they are binary64 only.
F32_FAMILIES = ("norm", "t", "chi2", "f", "beta")


def f32_point(pt: Point) -> Point | None:
    """``pt`` with float inputs rounded to binary32, or None when an input does not survive
    (overflow, a nonzero value that becomes 0 or subnormal, a probability that rounds to 0
    or 1). The binary64 enclosure says nothing about the rounded input, so binary32 rows are
    enclosed afresh."""
    out: list[tuple[str, int | float | str]] = []
    for k, v in pt.params:
        if isinstance(v, float):
            w = f32(v)
            if not math.isfinite(w) or (v != 0.0 and abs(w) < 2.0**-126):
                return None
            if k == "p" and not 0.0 < w < 1.0:
                return None
            out.append((k, w))
        else:
            out.append((k, v))
    return Point(pt.family, pt.function, tuple(out))


def to_binary32(points: list[Point]) -> list[Point]:
    out: dict[str, Point] = {}
    for pt in points:
        if pt.family in F32_FAMILIES:
            q = f32_point(pt)
            if q is not None:
                out.setdefault(q.id, q)
    return list(out.values())


def random_all() -> list[Point]:
    pts: list[Point] = []
    for fam in RANDOM_FAMILIES:
        pts += random_points(fam)
    return pts


#: name -> (point maker, also built in binary32)
SETS: dict[str, tuple[Callable[[], list[Point]], bool]] = {
    "grid": (deterministic_grid, True),
    "random": (random_all, True),
    "everyday": (everyday_points, True),
    "beta": (beta_points, False),
    "objects": (objects_points, False),
}
FORMATS = ("binary64", "binary32")


def set_points(name: str, fmt: str) -> list[Point]:
    if name not in SETS:
        raise ValueError(f"unknown vector set {name!r}")
    make, has32 = SETS[name]
    if fmt == "binary64":
        return make()
    if fmt == "binary32" and has32:
        return to_binary32(make())
    raise ValueError(f"no {fmt} vectors for set {name!r}")


def all_sets() -> list[tuple[str, str]]:
    out = []
    for name, (_, has32) in SETS.items():
        out.append((name, "binary64"))
        if has32:
            out.append((name, "binary32"))
    return out
