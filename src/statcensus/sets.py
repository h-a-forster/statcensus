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
from fractions import Fraction

from statcensus.points import (
    BINOM_N,
    BINOM_P,
    RANDOM_FAMILIES,
    Point,
    _logu,
    deterministic_grid,
    random_points,
)
from statcensus.vectors import FORMATS, TABLE, round_to_format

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


# Table v2 (docs/VECTORS.md, Sets): the same construction with an honest range. Levels
# 0.001 to 0.999, |z| <= 5, |t| <= 5, df <= 1000; anything deeper is the grid's and the
# random draws' job. v1's set reached p = 1e-10, |z| = 8, |t| = 10 and df = 5000.
EVERYDAY_V2_P = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999,
)  # fmt: skip
EVERYDAY_V2_NORM_X = tuple(i / 4 for i in range(-20, 21))
EVERYDAY_V2_T_X = (
    -5.0, -3.0, -2.5, -2.0, -1.96, -1.645, -1.0, -0.5, 0.0, 0.5, 1.0, 1.645, 1.96, 2.0, 2.5,
    3.0, 5.0,
)  # fmt: skip
EVERYDAY_V2_CHI2_DF = (1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
#: Level of the everyday Clopper-Pearson intervals (v2 parametrises cp by level).
EVERYDAY_CP_LEVEL = 0.95


def _cont(family: str, dfs: list[dict[str, float]], xs, ps=EVERYDAY_P) -> Iterator[Point]:
    for params in dfs:
        items = tuple(params.items())
        xgrid = xs(params) if callable(xs) else xs
        for fn in ("cdf", "sf"):
            for x in xgrid:
                yield Point(family, fn, (*items, ("x", float(x))))
        for fn in ("ppf", "isf"):
            for p in ps:
                yield Point(family, fn, (*items, ("p", float(p))))


def everyday_points(v2: bool = False) -> list[Point]:
    """The everyday-range set, in a fixed order (table v1's, or v2's with ``v2``)."""
    ps = EVERYDAY_V2_P if v2 else EVERYDAY_P
    pts: list[Point] = []
    pts += _cont("norm", [{}], EVERYDAY_V2_NORM_X if v2 else EVERYDAY_NORM_X, ps)
    t_x = EVERYDAY_V2_T_X if v2 else EVERYDAY_T_X
    pts += _cont("t", [{"df": d} for d in EVERYDAY_T_DF], t_x, ps)
    pts += _cont(
        "chi2",
        [{"df": d} for d in (EVERYDAY_V2_CHI2_DF if v2 else EVERYDAY_CHI2_DF)],
        lambda prm: [prm["df"] * r for r in EVERYDAY_CHI2_REL_X],
        ps,
    )
    pts += _cont("f", [{"dfn": a, "dfd": b} for a, b in EVERYDAY_F_DF], EVERYDAY_F_X, ps)
    pts += _cont("beta", [{"a": a, "b": b} for a, b in EVERYDAY_BETA_AB], EVERYDAY_BETA_X, ps)
    for n, p in EVERYDAY_BINOM:
        sd = math.sqrt(n * p * (1 - p))
        ks = {round(n * p + z * sd) for z in (-3, -2, -1, 0, 1, 2, 3)}
        for k in sorted(k for k in ks if 0 <= k < n):
            for fn in ("cdf", "sf"):
                pts.append(Point("binom", fn, (("n", n), ("p", p), ("k", k))))
    for n in EVERYDAY_CP_N:
        for k in sorted({0, 1, n // 20, n // 10, n // 2, n - 1, n}):
            for side in ("lower", "upper"):
                level = ("level", EVERYDAY_CP_LEVEL) if v2 else ("alpha", 0.05)
                pts.append(Point("cp", side, (("n", n), ("k", k), level)))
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


# ------------------------------------------------- distribution objects (battery 4 proper)
# The log-tail census and more families (docs/DESIGN.md section 9). Log tails and log
# densities at the parameters and arguments of battery 1's deterministic points (grid and
# everyday, so the deep tails are in), a fixed share of its random draws, the objects stub's
# Normal(loc, scale) rows under the same ids, new families on small grids, and named rows.
# Scales of gamma and the exponential are powers of two, so an API that takes the rate
# 1/scale receives the same number as one that takes the scale.
DISTS_RANDOM_PER_FAMILY = 300
DISTS_P = (1e-300, 1e-100, 1e-30, 1e-10, 1e-5, 0.001, 0.025, 0.05, 0.5, 0.95, 0.975, 0.999)
GAMMA_SHAPES = (0.1, 0.5, 1.0, 2.5, 10.0, 100.0, 1e4)
GAMMA_SCALES = (2.0**-10, 0.25, 1.0, 4.0, 2.0**10)
GAMMA_REL_X = (1e-6, 1e-3, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 3.0, 10.0, 100.0)
EXPON_SCALES = (2.0**-10, 0.125, 1.0, 8.0, 2.0**10)
EXPON_Z = (1e-12, 1e-8, 1e-3, 0.1, 0.5, 1.0, 5.0, 30.0, 700.0)
LOCSCALE = ((0.0, 1.0), (-3.5, 0.25), (1000.0, 7.0))
LOCSCALE_Z = (-1e8, -1e3, -30.0, -2.0, -0.1, 0.0, 0.5, 1.0, 3.0, 30.0, 1e5)
POISSON_MU = (0.001, 0.5, 3.0, 30.0, 1000.0, 1e4, 1e6, 1e8)
LOG_TAIL_X = (-1e10, -1e5, -1000.0, -100.0, -40.0, 40.0, 100.0, 1000.0, 1e5, 1e10)
T_LOGPDF_DF = (1e6, 1e8, 1e10)


def dists_points() -> list[Point]:
    out: dict[str, Point] = {}

    def add(fam: str, fn: str, *params: tuple[str, int | float]) -> None:
        pt = Point(fam, fn, params)
        out.setdefault(pt.id, pt)

    log_fn = {"cdf": "logcdf", "sf": "logsf"}
    beta_grid = [
        Point("beta", fn, (("a", a), ("b", b), ("x", x)))
        for a, b in BETA_GRID_AB
        if max(a, b) <= 1000.0
        for x in (1e-10, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)
        for fn in ("cdf", "sf")
    ]
    fixed = [*deterministic_grid(), *everyday_points(v2=True), *beta_grid]
    for pt in fixed:
        if pt.family in LOW_FAMILIES and pt.function in log_fn:
            add(pt.family, log_fn[pt.function], *pt.params)
            if pt.family != "norm":
                add(pt.family, "logpdf", *pt.params)
    for fam in RANDOM_FAMILIES:
        if fam in LOW_FAMILIES:
            draws = [pt for pt in random_points(fam) if pt.function in log_fn]
            for pt in draws[:DISTS_RANDOM_PER_FAMILY]:
                add(pt.family, log_fn[pt.function], *pt.params)
    for x in LOG_TAIL_X:
        for fn in ("logcdf", "logsf"):
            add("norm", fn, ("x", x))
    for pt in objects_points():
        out.setdefault(pt.id, pt)
    for s in GAMMA_SHAPES:
        for sc in GAMMA_SCALES:
            for r in GAMMA_REL_X:
                x = float(f"{s * r:.6g}") * sc
                for fn in ("cdf", "sf", "logcdf", "logsf", "logpdf"):
                    add("gamma", fn, ("shape", s), ("scale", sc), ("x", x))
            for q in DISTS_P:
                for fn in ("ppf", "isf"):
                    add("gamma", fn, ("shape", s), ("scale", sc), ("p", q))
    for sc in EXPON_SCALES:
        for z in EXPON_Z:
            for fn in ("cdf", "sf", "logcdf"):
                add("expon", fn, ("scale", sc), ("x", z * sc))
        for q in DISTS_P:
            add("expon", "ppf", ("scale", sc), ("p", q))
    for fam in ("cauchy", "laplace"):
        for loc, sc in LOCSCALE:
            for z in LOCSCALE_Z:
                for fn in ("cdf", "sf"):
                    add(fam, fn, ("loc", loc), ("scale", sc), ("x", float(f"{loc + sc * z:.6g}")))
            for q in DISTS_P:
                add(fam, "ppf", ("loc", loc), ("scale", sc), ("p", q))
    for n in BINOM_N:
        for q in BINOM_P:
            for k in sorted({0, 1, round(n * q), n // 2, n - 1, n}):
                add("binom", "logpmf", ("n", n), ("p", q), ("k", k))
    for mu in POISSON_MU:
        sd = math.sqrt(mu)
        for k in sorted({0, 1, *(round(mu + z * sd) for z in (-5, -1, 0, 1, 5, 50))}):
            if k >= 0:
                add("poisson", "logpmf", ("mu", mu), ("k", k))
    for df in T_LOGPDF_DF:
        for x in (0.0, 1.0, 3.0, 30.0):
            add("t", "logpdf", ("df", df), ("x", x))
    return list(out.values())


# ---------------------------------------------- lower formats (binary32, binary16, bfloat16)


def f32(x: float) -> float:
    """Nearest binary32 as the exact double; inf on overflow."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def round_input(x: float, fmt: str) -> float:
    """Nearest value of ``fmt`` (ties to even) as the exact double; inf on overflow."""
    if fmt == "binary64":
        return x
    if fmt == "binary32":
        return f32(x)
    r = round_to_format(Fraction(x), fmt)
    if r is None:
        return math.inf if x > 0 else -math.inf
    return float(r)


#: Families with lower-format sets. Discrete families and Clopper-Pearson take integers or a
#: level that the frameworks route through other functions; they are binary64 only.
LOW_FAMILIES = ("norm", "t", "chi2", "f", "beta", "gamma", "expon", "cauchy", "laplace")
F32_FAMILIES = LOW_FAMILIES


def low_point(pt: Point, fmt: str) -> Point | None:
    """``pt`` with float inputs rounded to ``fmt``, or None when an input does not survive
    (overflow, a nonzero value that becomes 0 or subnormal, a probability that rounds to 0
    or 1). The binary64 enclosure says nothing about the rounded input, so lower-format rows
    are enclosed afresh."""
    _, emin, _ = FORMATS[fmt]
    out: list[tuple[str, int | float | str]] = []
    for k, v in pt.params:
        if isinstance(v, float):
            w = round_input(v, fmt)
            if not math.isfinite(w) or (v != 0.0 and abs(w) < 2.0**emin):
                return None
            if k == "p" and not 0.0 < w < 1.0:
                return None
            out.append((k, w))
        else:
            out.append((k, v))
    return Point(pt.family, pt.function, tuple(out))


def f32_point(pt: Point) -> Point | None:
    return low_point(pt, "binary32")


def to_format(points: list[Point], fmt: str) -> list[Point]:
    if fmt == "binary64":
        return points
    out: dict[str, Point] = {}
    for pt in points:
        if pt.family in LOW_FAMILIES:
            q = low_point(pt, fmt)
            if q is not None:
                out.setdefault(q.id, q)
    return list(out.values())


def to_binary32(points: list[Point]) -> list[Point]:
    return to_format(points, "binary32")


def random_all() -> list[Point]:
    pts: list[Point] = []
    for fam in RANDOM_FAMILIES:
        pts += random_points(fam)
    return pts


def by_level(points: list[Point]) -> list[Point]:
    """Table v2: Clopper-Pearson points take the level ``1 - alpha`` (a double) instead of
    ``alpha``. For a level in [1/2, 1), ``1 - level`` is exact in binary64 (Sterbenz), so an
    API that takes a level (SciPy's ``proportion_ci``) and one that takes ``alpha``
    (statsmodels) receive the same number, and the reference is at that number."""
    out: dict[str, Point] = {}
    for pt in points:
        if pt.family == "cp":
            p = pt.p
            level = ("level", 1.0 - p["alpha"])
            pt = Point("cp", pt.function, (("n", p["n"]), ("k", p["k"]), level))
        out.setdefault(pt.id, pt)
    return list(out.values())


Maker = Callable[[], list[Point]]
_LOW = ("binary64", "binary32")
_ALL = ("binary64", "binary32", "binary16", "bfloat16")
#: table -> set name -> (point maker for binary64, formats). Lower formats round the binary64
#: points (:func:`to_format`). Table v1 is frozen: its points are pinned by MANIFEST hashes.
TABLE_SETS: dict[str, dict[str, tuple[Maker, tuple[str, ...]]]] = {
    "statcensus-v1": {
        "grid": (deterministic_grid, _LOW),
        "random": (random_all, _LOW),
        "everyday": (everyday_points, _LOW),
        "beta": (beta_points, ("binary64",)),
        "objects": (objects_points, ("binary64",)),
    },
    "statcensus-v2": {
        "grid": (lambda: by_level(deterministic_grid()), _ALL),
        "random": (lambda: by_level(random_all()), _ALL),
        "everyday": (lambda: everyday_points(v2=True), _ALL),
        "beta": (beta_points, ("binary64",)),
        "objects": (objects_points, ("binary64",)),
        "dists": (dists_points, _ALL),
    },
}
SETS = TABLE_SETS[TABLE]
FORMATS_ALL = _ALL


def set_formats(name: str, table: str = TABLE) -> tuple[str, ...]:
    if name not in TABLE_SETS[table]:
        raise ValueError(f"unknown vector set {name!r} in {table}")
    return TABLE_SETS[table][name][1]


def set_points(name: str, fmt: str, table: str = TABLE) -> list[Point]:
    if name not in TABLE_SETS[table]:
        raise ValueError(f"unknown vector set {name!r} in {table}")
    make, formats = TABLE_SETS[table][name]
    if fmt not in formats:
        raise ValueError(f"no {fmt} vectors for set {name!r} in {table}")
    return to_format(make(), fmt)


def all_sets(table: str = TABLE) -> list[tuple[str, str]]:
    return [(name, f) for name, (_, formats) in TABLE_SETS[table].items() for f in formats]
