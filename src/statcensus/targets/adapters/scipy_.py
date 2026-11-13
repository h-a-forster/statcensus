"""SciPy adapter (binary64, CPU). Standalone: standard library and SciPy only.

Calls (ported from certtables' scipy target at 134b0c9): ``scipy.stats`` distribution
methods, ``binomtest(...).proportion_ci(method='exact')`` and the beta quantile route for
Clopper-Pearson, ``fisher_exact``, ``wilcoxon`` and ``mannwhitneyu`` (exact), ``kstwo``.
"""

NAME = "scipy"
PACKAGES = ["scipy", "numpy"]
CONT = ("norm", "t", "chi2", "f", "beta")
SHAPES = ("df", "dfn", "dfd", "a", "b")


def wilcoxon_differences(n, w):
    """Differences with |d| = 1..n whose positive ranks sum to w (greedy from the top)."""
    signs = [-1] * (n + 1)
    rem = w
    for r in range(n, 0, -1):
        if r <= rem:
            signs[r] = 1
            rem -= r
    if rem:
        raise AssertionError("greedy subset sum failed")
    return [float(signs[r] * r) for r in range(1, n + 1)]


def mannwhitney_samples(m, n, u):
    """Samples x (size m) and y (size n), no ties, with U = #{x_i > y_j} = u."""
    y = [float(j + 1) for j in range(n)]
    x = []
    rem = u
    for i in range(m):
        r = min(n, rem)
        rem -= r
        x.append(r + 0.5 + i * 1e-3)
    return x, y


def setup(fmt, device):
    """binary32 is for battery 2 only: scipy.stats computes in double whatever it is given."""
    if device != "cpu":
        raise SystemExit("scipy adapter: cpu only")
    import numpy as np
    from scipy import stats

    dt = np.float64 if fmt == "binary64" else np.float32
    return {"stats": stats, "np": np, "dt": dt}


def _f(v):
    dtype = getattr(v, "dtype", None)
    if dtype is None:
        dtype = "float64" if isinstance(v, float) else type(v).__name__
    return float(v), str(dtype)


def _quiet(fn):
    """A call returning (value, dtype). Warnings are not silenced: the runner records them
    in the row's ``warnings`` field."""

    def call():
        return _f(fn())

    return call


def apis(function, a, ctx):
    stats = ctx["stats"]
    fam, fn = function.split(".")
    if fam in CONT and "scale" not in a:
        dist = getattr(stats, fam)
        shape = [a[k] for k in SHAPES if k in a]
        arg = a["x"] if fn in ("cdf", "sf") else a["p"]
        yield "stats.%s.%s" % (fam, fn), _quiet(lambda: getattr(dist, fn)(arg, *shape))
    elif fam == "norm" and fn in ("cdf", "ppf", "logpdf"):
        arg = a["x"] if fn != "ppf" else a["p"]
        yield (
            "stats.norm.%s(loc,scale)" % fn,
            _quiet(lambda: getattr(stats.norm, fn)(arg, loc=a["loc"], scale=a["scale"])),
        )
    elif fam == "cp":
        n, k = a["n"], a["k"]
        # Table v2 gives the level itself, so SciPy receives exactly the reference's input;
        # table v1 gave alpha, and 1 - alpha rounds (about 1e-12 relative at alpha = 1e-4).
        level = a["level"] if "level" in a else 1 - a["alpha"]

        def ci():
            r = stats.binomtest(k, n).proportion_ci(confidence_level=level, method="exact")
            return r.low if fn == "lower" else r.high

        yield "stats.binomtest.proportion_ci(exact)", _quiet(ci)
    elif fam == "binom":
        f = stats.binom.cdf if fn == "cdf" else stats.binom.sf
        yield "stats.binom.%s" % fn, _quiet(lambda: f(a["k"], a["n"], a["p"]))
    elif fam == "fisher":
        t = [int(v) for v in a["table"].split(",")]
        yield (
            "stats.fisher_exact",
            _quiet(lambda: stats.fisher_exact([t[:2], t[2:]], alternative=a["alternative"]).pvalue),
        )
    elif fam == "wilcoxon":
        d = wilcoxon_differences(a["n"], a["w"])
        yield (
            "stats.wilcoxon(exact)",
            _quiet(lambda: stats.wilcoxon(d, alternative=a["alternative"], method="exact").pvalue),
        )
    elif fam == "mannwhitney":
        x, y = mannwhitney_samples(a["m"], a["n"], a["u"])
        yield (
            "stats.mannwhitneyu(exact)",
            _quiet(
                lambda: (
                    stats.mannwhitneyu(x, y, alternative=a["alternative"], method="exact").pvalue
                )
            ),
        )
    elif fam == "ks":
        f = stats.kstwo.cdf if fn == "cdf" else stats.kstwo.sf
        yield "stats.kstwo.%s" % fn, _quiet(lambda: f(a["d"], a["n"]))


# ------------------------------------------------------------------- battery 2 (StRD)


def _design(np, task, dt):
    x = task["x"]
    cols = []
    if task["intercept"]:
        cols.append(np.ones(len(task["y"]), dtype=dt))
    if task["degree"] is not None:
        xv = np.array([float(s) for s in x["x"]], dtype=dt)
        cols += [xv**j for j in range(1, task["degree"] + 1)]
    else:
        cols += [np.array([float(s) for s in x[c]], dtype=dt) for c in task["predictors"]]
    return np.stack(cols, axis=1)


def strd_apis(task, ctx):
    import scipy.linalg

    np, dt = ctx["np"], ctx["dt"]
    y = np.array([float(s) for s in task["y"]], dtype=dt)
    name = task["name"]
    if task["suite"] == "univariate":
        yield name + "/mean", "numpy.mean", _quiet(lambda: np.mean(y))
        yield name + "/sd", "numpy.std(ddof=1)", _quiet(lambda: np.std(y, ddof=1))
        yield name + "/sd", "scipy.stats.tstd", _quiet(lambda: ctx["stats"].tstd(y))
        return
    X = _design(np, task, dt)
    solvers = (
        ("numpy.linalg.lstsq", lambda: np.linalg.lstsq(X, y, rcond=None)[0]),
        ("scipy.linalg.lstsq", lambda: scipy.linalg.lstsq(X, y)[0]),
    )
    for api, solve in solvers:
        for j, p in enumerate(task["params"]):
            yield "%s/%s" % (name, p), api, _quiet(lambda s=solve, j=j: s()[j])
