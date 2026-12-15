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


# -------------------------------------------- noncentral distributions & power (battery 5)
# Declared range: nc <= 1e4 (mu <= 5000 for ncx2/ncf/ncbeta; for nct mu = nc^2/2, grid nc
# covers [-40, 100] plus selected nc = 1000). Includes named repro rows for scipy#25470,
# scipy#26188, statsmodels 1 - nctdtr / 1 - ncfdtr small-power cancellation, and
# es * sqrt(n) > 37.62.
NONCENTRAL_SEED = "20261121:noncentral"
POWER_SEED = "20261121:power"
NC_DF = (1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 1000.0)
NC_VALS = (0.0, 0.5, 2.0, 10.0, 37.62, 40.0, 100.0, 1000.0, 10000.0)
NCT_NC_VALS = (-40.0, -37.62, -10.0, -2.0, 0.0, 0.5, 2.0, 10.0, 37.62, 40.0, 100.0)
NC_F_DF = (
    (1.0, 7.0), (1.0, 10.0), (2.0, 20.0), (5.0, 50.0), (10.0, 100.0), (30.0, 300.0),
    (100.0, 1000.0),
)  # fmt: skip
NC_BETA_AB = ((0.5, 0.5), (1.0, 3.0), (2.0, 5.0), (5.0, 10.0), (10.0, 10.0), (50.0, 50.0))
NC_P = (1e-50, 1e-10, 0.001, 0.05, 0.5, 0.95, 0.999)
POWER_ALPHA = (0.05, 0.01, 0.001, 5e-8)
POWER_ALTS = ("two-sided", "larger", "smaller")


def noncentral_points() -> list[Point]:
    out: dict[str, Point] = {}

    def add(fam: str, fn: str, *params: tuple[str, int | float | str]) -> None:
        pt = Point(fam, fn, params)
        out.setdefault(pt.id, pt)

    # ncx2 grid
    for df in NC_DF:
        for nc in NC_VALS:
            mean = df + nc
            sd = math.sqrt(2.0 * (df + 2.0 * nc))
            xs = sorted(
                {float(f"{mean + z * sd:.6g}") for z in (-3, -1, 0, 1, 3, 10) if mean + z * sd > 0}
                | ({1e-6} if nc <= 10.0 else set())
            )
            for x in xs:
                for fn in ("cdf", "sf"):
                    add("ncx2", fn, ("df", df), ("nc", nc), ("x", x))
    for df in (1.0, 5.0, 30.0, 1000.0):
        for nc in (0.0, 2.0, 37.62, 100.0, 1000.0):
            for p in NC_P:
                for fn in ("ppf", "isf"):
                    add("ncx2", fn, ("df", df), ("nc", nc), ("p", p))

    # ncf grid
    for dfn, dfd in NC_F_DF:
        for nc in NC_VALS:
            mean = dfd * (dfn + nc) / (dfn * (dfd - 2.0))
            if dfd > 4.0:
                num = (dfn + nc) ** 2 + (dfn + 2.0 * nc) * (dfd - 2.0)
                var = 2.0 * (dfd / dfn) ** 2 * num / ((dfd - 2.0) ** 2 * (dfd - 4.0))
                sd = math.sqrt(var)
            else:
                sd = mean
            xs = sorted(
                {float(f"{mean + z * sd:.6g}") for z in (-1, 0, 1, 3, 10) if mean + z * sd > 0}
                | {0.1, 10.0}
            )
            for x in xs:
                for fn in ("cdf", "sf"):
                    add("ncf", fn, ("dfn", dfn), ("dfd", dfd), ("nc", nc), ("x", x))
    for dfn, dfd in ((1.0, 7.0), (2.0, 20.0), (10.0, 100.0), (100.0, 1000.0)):
        for nc in (0.0, 2.0, 37.62, 100.0, 1000.0):
            for p in NC_P:
                for fn in ("ppf", "isf"):
                    add("ncf", fn, ("dfn", dfn), ("dfd", dfd), ("nc", nc), ("p", p))

    # nct grid
    for df in NC_DF:
        for nc in NCT_NC_VALS:
            sd = max(1.0, math.sqrt(1.0 + nc * nc / (2.0 * max(df, 2.0))))
            xs = sorted({float(f"{nc + z * sd:.6g}") for z in (-3, -1, 0, 1, 3, 10)} | {0.0})
            for x in xs:
                for fn in ("cdf", "sf"):
                    add("nct", fn, ("df", df), ("nc", nc), ("x", x))
    for df in (10.0, 100.0):
        for x in (950.0, 1000.0, 1050.0):
            for fn in ("cdf", "sf"):
                add("nct", fn, ("df", df), ("nc", 1000.0), ("x", x))
    for df in (1.0, 5.0, 30.0, 100.0):
        for nc in (-37.62, -2.0, 0.0, 2.0, 37.62, 40.0, 100.0):
            if df >= 100.0 and abs(nc) >= 100.0:
                continue  # large-shape beta_lower quantile corner (same reason as BETA_SLOW)
            for p in NC_P:
                for fn in ("ppf", "isf"):
                    add("nct", fn, ("df", df), ("nc", nc), ("p", p))
    for nc in (-2.0, 0.0, 2.0):
        for p in NC_P:
            for fn in ("ppf", "isf"):
                add("nct", fn, ("df", 1000.0), ("nc", nc), ("p", p))

    # ncbeta grid
    for a, b in NC_BETA_AB:
        for nc in (0.0, 0.5, 2.0, 10.0, 100.0, 1000.0, 10000.0):
            for x in (1e-4, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
                for fn in ("cdf", "sf"):
                    add("ncbeta", fn, ("a", a), ("b", b), ("nc", nc), ("x", x))

    # Named repro rows: scipy#25470 (nct.cdf returns NaN) and scipy#26188 (ncf.sf negative at nc=0)
    for fn in ("cdf", "sf"):
        add("nct", fn, ("df", 36927.726327192555), ("nc", 22.657510627430774),
            ("x", -1.9600282275330887))  # fmt: skip
        for df, nc in ((10000.0, 15.0), (20000.0, 20.0), (40000.0, 30.0)):
            add("nct", fn, ("df", df), ("nc", nc), ("x", -1.96))
        add("ncf", fn, ("dfn", 1.0), ("dfd", 7.0), ("nc", 0.0), ("x", 5.591447851220728))

    # Seeded random draws across all four noncentral families
    rng = random.Random(NONCENTRAL_SEED)
    for _ in range(120):
        df = _logu(rng, 0.5, 1e3)
        nc = _logu(rng, 0.1, 1e4)
        fn = rng.choice(("cdf", "sf", "ppf", "isf"))
        if fn in ("cdf", "sf"):
            mean = df + nc
            sd = math.sqrt(2.0 * (df + 2.0 * nc))
            x = max(1e-6, float(f"{mean + rng.uniform(-3.0, 8.0) * sd:.6g}"))
            add("ncx2", fn, ("df", df), ("nc", nc), ("x", x))
        else:
            add("ncx2", fn, ("df", df), ("nc", nc), ("p", _logu(rng, 1e-30, 0.5)))
    for _ in range(120):
        dfn, dfd = _logu(rng, 0.5, 500.0), _logu(rng, 2.5, 1e3)
        nc = _logu(rng, 0.1, 1e4)
        fn = rng.choice(("cdf", "sf", "ppf", "isf"))
        if fn in ("cdf", "sf"):
            mean = dfd * (dfn + nc) / (dfn * (dfd - 2.0))
            x = float(f"{mean * 10 ** rng.uniform(-1.5, 1.5):.6g}")
            add("ncf", fn, ("dfn", dfn), ("dfd", dfd), ("nc", nc), ("x", x))
        else:
            add("ncf", fn, ("dfn", dfn), ("dfd", dfd), ("nc", nc), ("p", _logu(rng, 1e-30, 0.5)))
    for _ in range(120):
        df = _logu(rng, 1.0, 1e3)
        nc = rng.choice((-1.0, 1.0)) * _logu(rng, 0.1, 100.0)
        fn = rng.choice(("cdf", "sf", "ppf", "isf"))
        if fn in ("cdf", "sf"):
            sd = max(1.0, math.sqrt(1.0 + nc * nc / (2.0 * max(df, 2.0))))
            x = float(f"{nc + rng.uniform(-4.0, 8.0) * sd:.6g}")
            add("nct", fn, ("df", df), ("nc", nc), ("x", x))
        else:
            if df > 100.0 and abs(nc) > 20.0:
                df = _logu(rng, 1.0, 100.0)
            if abs(nc) > 40.0:
                nc = math.copysign(_logu(rng, 0.1, 40.0), nc)
            add("nct", fn, ("df", df), ("nc", nc), ("p", _logu(rng, 1e-30, 0.5)))
    for _ in range(120):
        a, b = _logu(rng, 0.5, 100.0), _logu(rng, 0.5, 100.0)
        nc = _logu(rng, 0.1, 1e4)
        fn = rng.choice(("cdf", "sf"))
        x = float(f"{rng.uniform(1e-4, 0.9999):.6g}")
        add("ncbeta", fn, ("a", a), ("b", b), ("nc", nc), ("x", x))
    return list(out.values())


def power_points() -> list[Point]:
    out: dict[str, Point] = {}

    def add(fam: str, *params: tuple[str, int | float | str]) -> None:
        pt = Point(fam, "power", params)
        out.setdefault(pt.id, pt)

    # ttest1.power
    for es in (0.0, 0.1, 0.2, 0.5, 0.8, 1.2, 2.0):
        for n in (2, 10, 30, 100, 1000, 10000):
            for alpha in (0.05, 0.005, 5e-8):
                for alt in POWER_ALTS:
                    add("ttest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))
    # Negative es one-sided rows (exposes statsmodels 1 - nctdtr small-power cancellation)
    for es in (-0.5, -0.2):
        for n in (10, 30, 100, 1000):
            for alpha in (0.05, 0.001, 5e-8):
                for alt in ("larger", "smaller"):
                    add("ttest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))
    # Named repro rows: scipy#25470 propagation into TTestPower and es*sqrt(n) > 37.62
    for es, n, alpha, alt in (
        (0.15, 10000, 0.05, "two-sided"),
        (0.12, 10000, 0.05, "two-sided"),
        (0.15, 20000, 0.05, "two-sided"),
        (0.1179039672626854, 36929, 0.05, "two-sided"),
        (1.2, 1000, 0.05, "two-sided"),
        (2.0, 500, 5e-8, "two-sided"),
        (2.0, 500, 5e-8, "smaller"),
        (2.0, 1000, 5e-8, "smaller"),
    ):
        add("ttest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))

    # ttest2.power
    for es in (0.0, 0.2, 0.5, 1.2, 2.0):
        for n in (3, 10, 100, 1000, 10000):
            for ratio in (0.5, 1.0, 2.0):
                for alpha in (0.05, 5e-8):
                    for alt in POWER_ALTS:
                        add("ttest2", ("es", es), ("n", n), ("ratio", ratio), ("alpha", alpha),
                            ("alternative", alt))  # fmt: skip
    for es in (-0.5,):
        for n in (10, 100, 1000):
            for ratio in (0.5, 1.0, 2.0):
                for alpha in (0.05, 5e-8):
                    for alt in ("larger", "smaller"):
                        add("ttest2", ("es", es), ("n", n), ("ratio", ratio), ("alpha", alpha),
                            ("alternative", alt))  # fmt: skip

    # ztest1.power & ztest2.power
    for es in (-0.5, 0.0, 0.2, 0.5, 1.2, 2.0):
        for n in (2, 10, 100, 1000, 10000):
            for alpha in (0.05, 0.005, 5e-8):
                for alt in POWER_ALTS:
                    add("ztest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))
    for es in (-0.5, 0.0, 0.2, 0.5, 1.2, 2.0):
        for n in (5, 20, 100, 1000, 10000):
            for ratio in (0.5, 1.0, 2.0):
                for alpha in (0.05, 5e-8):
                    for alt in POWER_ALTS:
                        add("ztest2", ("es", es), ("n", n), ("ratio", ratio), ("alpha", alpha),
                            ("alternative", alt))  # fmt: skip

    # anova.power (n > k and es^2 * n <= 1e4)
    for es in (0.0, 0.1, 0.25, 0.5, 1.0):
        for n in (12, 30, 100, 500, 1000):
            for k in (2, 3, 5, 10):
                for alpha in (0.05, 0.001, 5e-8):
                    add("anova", ("es", es), ("n", n), ("k", k), ("alpha", alpha))

    # ftest.power
    for es in (0.0, 0.1, 0.25, 0.5, 1.0):
        for dfn, dfd in (
            (1.0, 10.0), (2.0, 20.0), (2.0, 97.0), (5.0, 50.0), (10.0, 100.0), (20.0, 500.0),
        ):  # fmt: skip
            for ncc in (0, 1):
                for alpha in (0.05, 0.001, 5e-8):
                    add("ftest", ("es", es), ("dfn", dfn), ("dfd", dfd), ("ncc", ncc),
                        ("alpha", alpha))  # fmt: skip

    # gof.power
    for es in (0.0, 0.1, 0.3, 0.5, 1.0):
        for n in (10, 30, 100, 500, 1000):
            for bins, ddof in ((2, 0), (3, 0), (5, 0), (5, 1), (10, 0), (10, 1)):
                for alpha in (0.05, 0.001, 5e-8):
                    add("gof", ("es", es), ("n", n), ("bins", bins), ("ddof", ddof),
                        ("alpha", alpha))  # fmt: skip

    # Seeded random draws reaching es*sqrt(n) > 37.62 and tiny powers (< 1e-6)
    rng = random.Random(POWER_SEED)
    for _ in range(40):
        es = rng.choice((-1.0, 1.0)) * _logu(rng, 0.05, 2.0)
        n = int(round(_logu(rng, 5.0, 1e4)))
        alpha = _logu(rng, 1e-8, 0.1)
        alt = rng.choice(POWER_ALTS)
        add("ttest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))
    for _ in range(40):
        es = rng.choice((-1.0, 1.0)) * _logu(rng, 0.05, 2.0)
        n = int(round(_logu(rng, 5.0, 1e4)))
        ratio = rng.choice((0.5, 1.0, 2.0))
        alpha = _logu(rng, 1e-8, 0.1)
        alt = rng.choice(POWER_ALTS)
        add("ttest2", ("es", es), ("n", n), ("ratio", ratio), ("alpha", alpha),
            ("alternative", alt))  # fmt: skip
    for _ in range(30):
        es = rng.choice((-1.0, 1.0)) * _logu(rng, 0.05, 2.0)
        n = int(round(_logu(rng, 5.0, 1e4)))
        alpha = _logu(rng, 1e-8, 0.1)
        alt = rng.choice(POWER_ALTS)
        add("ztest1", ("es", es), ("n", n), ("alpha", alpha), ("alternative", alt))
    for _ in range(30):
        es = _logu(rng, 0.05, 1.5)
        k = rng.choice((2, 3, 4, 5, 8, 10))
        n = max(k + 2, int(round(_logu(rng, k + 2, min(1e4, 1e4 / (es * es))))))
        alpha = _logu(rng, 1e-8, 0.1)
        add("anova", ("es", es), ("n", n), ("k", k), ("alpha", alpha))
    for _ in range(30):
        es = _logu(rng, 0.05, 1.5)
        dfn = float(rng.randint(1, 20))
        dfd = float(rng.randint(5, min(500, max(10, int(8000 / (es * es))))))
        ncc = rng.choice((0, 1))
        alpha = _logu(rng, 1e-8, 0.1)
        add("ftest", ("es", es), ("dfn", dfn), ("dfd", dfd), ("ncc", ncc), ("alpha", alpha))
    for _ in range(30):
        es = _logu(rng, 0.05, 1.5)
        bins = rng.randint(2, 10)
        ddof = rng.randint(0, max(0, bins - 2))
        n = int(round(_logu(rng, 5.0, min(1e4, 9000 / (es * es)))))
        alpha = _logu(rng, 1e-8, 0.1)
        add("gof", ("es", es), ("n", n), ("bins", bins), ("ddof", ddof), ("alpha", alpha))
    return list(out.values())


# ------------------------------------------------------- autodiff gradients (battery 6)
# Targeted derivative set (~1,200 rows per format, binary64 and binary32): covers closed-form
# derivatives and parameter jets across Normal, Student-t, Gamma, Chi2, and Beta, plus named
# stress rows (norm.dlogcdf at x=-2^30/-2^35 for pytorch#205654, t.dlogpdf at df=1e8/1e10,
# chi2.dcdf at df=1e4, x=1e4, and gammainc/betainc parameter gradients).
GRAD_SEED = "20261121:grad"


def grad_points() -> list[Point]:
    out: dict[str, Point] = {}

    def add(fam: str, fn: str, *params: tuple[str, int | float | str]) -> None:
        pt = Point(fam, fn, params)
        out.setdefault(pt.id, pt)

    # 1. norm.dlogpdf (x, loc, scale) — includes exact-zero rows (x = loc; |x - loc| = scale)
    for loc, sc in ((0.0, 1.0), (-3.5, 0.25), (1000.0, 4.0)):
        for z in (-30.0, -3.0, -1.0, 0.0, 1.0, 3.0, 30.0):
            x = float(f"{loc + sc * z:.6g}")
            for wrt in ("x", "loc", "scale"):
                add("norm", "dlogpdf", ("loc", loc), ("scale", sc), ("x", x), ("wrt", wrt))

    # 2. norm.dcdf and norm.dsf (wrt=x)
    for x in (
        -45.0, -38.0, -20.0, -10.0, -5.0, -3.0, -2.0, -1.0, -0.5, -1e-4, 0.0,
        1e-4, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 38.0, 45.0,
    ):  # fmt: skip
        for fn in ("dcdf", "dsf"):
            add("norm", fn, ("x", x), ("wrt", "x"))

    # 3. norm.dlogcdf (wrt=x) — includes named pytorch#205654 stress rows (-2^30, -2^35)
    for x in (
        -(2.0**35), -(2.0**30), -1e8, -1e6, -1e4, -1e3, -100.0, -40.0, -30.0, -20.0,
        -10.0, -5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 40.0,
    ):  # fmt: skip
        add("norm", "dlogcdf", ("x", x), ("wrt", "x"))

    # 4. norm.dppf (wrt=p)
    for p in (
        1e-30, 1e-20, 1e-10, 1e-7, 1e-5, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5,
        0.75, 0.9, 0.95, 0.99, 0.999, 0.99999,
    ):  # fmt: skip
        add("norm", "dppf", ("p", p), ("wrt", "p"))

    # 5. t.dlogpdf (df, loc, scale, x; wrt in df, x, scale) — includes df=1e6, 1e8, 1e10
    for df in (0.5, 1.0, 2.0, 5.0, 30.0, 100.0, 1e4, 1e6, 1e8, 1e10):
        for x in (0.0, 1.0, 3.0, 30.0):
            add("t", "dlogpdf", ("df", df), ("loc", 0.0), ("scale", 1.0), ("x", x), ("wrt", "df"))
        for x in (-10.0, -1.0, 0.0, 2.0):
            for wrt in ("x", "scale"):
                add(
                    "t", "dlogpdf", ("df", df), ("loc", 0.0), ("scale", 1.0), ("x", x), ("wrt", wrt)
                )
    for loc, sc in ((-2.5, 0.5), (100.0, 4.0)):
        for df in (1.0, 5.0, 100.0, 1e6):
            for z in (-3.0, 0.0, 2.0):
                x = float(f"{loc + sc * z:.6g}")
                for wrt in ("df", "x", "scale"):
                    add("t", "dlogpdf", ("df", df), ("loc", loc), ("scale", sc), ("x", x),
                        ("wrt", wrt))  # fmt: skip

    # 6. gamma.dlogpdf (shape, scale, x; wrt in shape, x, scale) — power-of-two scales
    for sh in (0.1, 0.5, 1.0, 2.5, 10.0, 100.0, 1e4):
        for sc in (0.25, 1.0, 4.0):
            for rel in (0.01, 1.0, 10.0):
                x = float(f"{sh * rel:.6g}") * sc
                for wrt in ("shape", "x", "scale"):
                    add("gamma", "dlogpdf", ("shape", sh), ("scale", sc), ("x", x), ("wrt", wrt))

    # 7. chi2.dcdf & chi2.dsf (df, x; wrt in x, df) — includes df=50, x=50 and df=1e4, x=1e4
    for df in (0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0, 1e4):
        for rel in (0.1, 0.5, 1.0, 2.0):
            x = float(f"{df * rel:.6g}")
            for fn in ("dcdf", "dsf"):
                for wrt in ("x", "df"):
                    add("chi2", fn, ("df", df), ("x", x), ("wrt", wrt))

    # 8. gamma.dcdf (shape, scale, x; wrt in x, shape)
    for sh in (0.5, 1.0, 2.5, 10.0, 50.0, 500.0, 5000.0):
        for sc in (0.25, 1.0, 4.0):
            for rel in (0.1, 1.0, 2.0):
                x = float(f"{sh * rel:.6g}") * sc
                for wrt in ("x", "shape"):
                    add("gamma", "dcdf", ("shape", sh), ("scale", sc), ("x", x), ("wrt", wrt))

    # 9. beta.dcdf (a, b, x; wrt in x, a, b)
    for a, b in (
        (0.5, 0.5), (1.0, 1.0), (1.0, 3.0), (2.0, 5.0), (5.0, 2.0),
        (10.0, 10.0), (50.0, 200.0), (100.0, 100.0),
    ):  # fmt: skip
        for x in (0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
            for wrt in ("x", "a", "b"):
                add("beta", "dcdf", ("a", a), ("b", b), ("x", x), ("wrt", wrt))

    # 10. gamma.dsample (shape, x; wrt=shape) — implicit reparameterisation dx/d(shape)
    for sh in (0.1, 0.5, 1.0, 2.5, 10.0, 50.0, 500.0):
        for rel in (0.05, 0.25, 0.5, 1.0, 1.5, 2.5):
            x = float(f"{sh * rel:.6g}")
            add("gamma", "dsample", ("shape", sh), ("x", x), ("wrt", "shape"))

    # Seeded random draws across all gradient families
    rng = random.Random(GRAD_SEED)
    for _ in range(15):
        loc = rng.choice((-1.0, 1.0)) * _logu(rng, 1e-2, 1e3)
        sc = _logu(rng, 1e-2, 1e2)
        z = rng.choice((-1.0, 1.0)) * _logu(rng, 1e-2, 20.0)
        x = float(f"{loc + sc * z:.6g}")
        for wrt in ("x", "loc", "scale"):
            add("norm", "dlogpdf", ("loc", loc), ("scale", sc), ("x", x), ("wrt", wrt))
    for _ in range(15):
        x = rng.choice((-1.0, 1.0)) * _logu(rng, 1e-3, 35.0)
        add("norm", "dcdf", ("x", x), ("wrt", "x"))
        add("norm", "dsf", ("x", x), ("wrt", "x"))
    for _ in range(20):
        x = -_logu(rng, 1e-2, 1e6) if rng.random() < 0.7 else _logu(rng, 1e-2, 35.0)
        add("norm", "dlogcdf", ("x", x), ("wrt", "x"))
    for _ in range(15):
        p = _logu(rng, 1e-25, 0.5)
        if rng.random() < 0.3:
            p = float(f"{1.0 - max(p, 1e-5):.6g}")
        add("norm", "dppf", ("p", p), ("wrt", "p"))
    for _ in range(20):
        df = _logu(rng, 0.5, 1e8)
        loc = rng.choice((0.0, -2.0, 5.0))
        sc = rng.choice((0.5, 1.0, 2.0))
        z = rng.choice((-1.0, 1.0)) * _logu(rng, 1e-2, 50.0)
        x = float(f"{loc + sc * z:.6g}")
        for wrt in ("df", "x", "scale"):
            add("t", "dlogpdf", ("df", df), ("loc", loc), ("scale", sc), ("x", x), ("wrt", wrt))
    for _ in range(15):
        sh = _logu(rng, 0.2, 500.0)
        sc = rng.choice((0.25, 0.5, 1.0, 2.0, 4.0))
        x = float(f"{sh * 10 ** rng.uniform(-1.5, 0.8):.6g}") * sc
        for wrt in ("shape", "x", "scale"):
            add("gamma", "dlogpdf", ("shape", sh), ("scale", sc), ("x", x), ("wrt", wrt))
    for _ in range(15):
        df = _logu(rng, 0.5, 2000.0)
        x = float(f"{df * 10 ** rng.uniform(-1.0, 0.5):.6g}")
        for fn in ("dcdf", "dsf"):
            for wrt in ("x", "df"):
                add("chi2", fn, ("df", df), ("x", x), ("wrt", wrt))
    for _ in range(15):
        sh = _logu(rng, 0.5, 500.0)
        sc = rng.choice((0.25, 1.0, 4.0))
        x = float(f"{sh * 10 ** rng.uniform(-1.0, 0.4):.6g}") * sc
        for wrt in ("x", "shape"):
            add("gamma", "dcdf", ("shape", sh), ("scale", sc), ("x", x), ("wrt", wrt))
    for _ in range(15):
        a, b = _logu(rng, 0.5, 100.0), _logu(rng, 0.5, 100.0)
        x = float(f"{rng.uniform(0.01, 0.99):.6g}")
        for wrt in ("x", "a", "b"):
            add("beta", "dcdf", ("a", a), ("b", b), ("x", x), ("wrt", wrt))
    for _ in range(15):
        sh = _logu(rng, 0.2, 200.0)
        x = float(f"{sh * 10 ** rng.uniform(-1.0, 0.3):.6g}")
        add("gamma", "dsample", ("shape", sh), ("x", x), ("wrt", "shape"))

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
        "noncentral": (noncentral_points, ("binary64",)),
        "power": (power_points, ("binary64",)),
        "grad": (grad_points, _LOW),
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
