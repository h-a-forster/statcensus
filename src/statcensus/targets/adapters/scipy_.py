"""SciPy adapter (binary64, CPU). Standalone: standard library and SciPy only.

Calls (ported from certtables' scipy target at 134b0c9): ``scipy.stats`` distribution
methods, ``binomtest(...).proportion_ci(method='exact')`` and the beta quantile route for
Clopper-Pearson, ``fisher_exact``, ``wilcoxon`` and ``mannwhitneyu`` (exact), ``kstwo``.
Battery 4 adds the log methods, ``special.log_ndtr``, and the new distribution
infrastructure (``stats.Normal``, ``stats.Binomial``, ``stats.make_distribution``) where
the installed release has it.
"""

NAME = "scipy"
PACKAGES = ["scipy", "numpy"]
CONT = ("norm", "t", "chi2", "f", "beta")
NC_CONT = ("ncx2", "ncf", "nct")
SHAPES = ("df", "dfn", "dfd", "a", "b")
#: statcensus function -> method of the new infrastructure (scipy.stats.ContinuousDistribution)
NEW = {"logcdf": "logcdf", "logsf": "logccdf", "logpdf": "logpdf", "cdf": "cdf", "sf": "ccdf",
       "ppf": "icdf", "isf": "iccdf"}  # fmt: skip
LOG = ("logcdf", "logsf", "logpdf")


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


_MADE = {}


def _make_cls(stats, fam):
    """Cached ``stats.make_distribution(getattr(stats, fam))``, or None if absent."""
    make = getattr(stats, "make_distribution", None)
    if make is None:
        return None
    key = (id(stats), fam)
    cls = _MADE.get(key)
    if cls is None:
        cls = make(getattr(stats, fam))
        _MADE[key] = cls
    return cls


def _new_infra(stats, fam, shape_args):
    """The new-infrastructure object, or None when the release does not have it."""
    if fam == "norm":
        return getattr(stats, "Normal", None) and stats.Normal(mu=0.0, sigma=1.0)
    cls = _make_cls(stats, fam)
    if cls is None:
        return None
    return cls(**shape_args)


def _battery4(stats, special, fam, fn, a):
    """APIs for the battery 4 functions (log tails, log densities, more families)."""
    arg = a["x"] if "x" in a else a.get("p")
    if fn in ("logcdf", "logsf") and fam in CONT:
        shape = [a[k] for k in SHAPES if k in a]
        method = getattr(getattr(stats, fam), fn)
        yield "stats.%s.%s" % (fam, fn), _quiet(lambda: method(arg, *shape))
        if fam == "norm":
            sign = 1.0 if fn == "logcdf" else -1.0
            yield (
                "special.log_ndtr" + ("" if sign > 0 else "(-x)"),
                _quiet(lambda: special.log_ndtr(sign * arg)),
            )
        d = _new_infra(stats, fam, {k: a[k] for k in SHAPES if k in a})
        if d is not None:
            yield "stats.%s.%s" % (_name(fam), NEW[fn]), _quiet(lambda: getattr(d, NEW[fn])(arg))
    elif fn == "logpdf" and fam in CONT:
        shape = [a[k] for k in SHAPES if k in a]
        yield "stats.%s.logpdf" % fam, _quiet(lambda: getattr(stats, fam).logpdf(arg, *shape))
        d = _new_infra(stats, fam, {k: a[k] for k in SHAPES if k in a})
        if d is not None:
            yield "stats.%s.logpdf" % _name(fam), _quiet(lambda: d.logpdf(arg))
    elif fam == "gamma":
        yield (
            "stats.gamma.%s(scale)" % fn,
            _quiet(lambda: getattr(stats.gamma, fn)(arg, a["shape"], scale=a["scale"])),
        )
        cls = _make_cls(stats, "gamma")
        if cls is not None:
            d = cls(a=a["shape"]) * a["scale"]
            yield (
                "stats.make_distribution(gamma)*scale.%s" % NEW[fn],
                _quiet(lambda: getattr(d, NEW[fn])(arg)),
            )
    elif fam == "expon":
        yield (
            "stats.expon.%s(scale)" % fn,
            _quiet(lambda: getattr(stats.expon, fn)(arg, scale=a["scale"])),
        )
        cls = _make_cls(stats, "expon")
        if cls is not None:
            d = cls() * a["scale"]
            yield (
                "stats.make_distribution(expon)*scale.%s" % NEW[fn],
                _quiet(lambda: getattr(d, NEW[fn])(arg)),
            )
    elif fam in ("cauchy", "laplace"):
        yield (
            "stats.%s.%s(loc,scale)" % (fam, fn),
            _quiet(lambda: getattr(getattr(stats, fam), fn)(arg, loc=a["loc"], scale=a["scale"])),
        )
        cls = _make_cls(stats, fam)
        if cls is not None:
            d = cls() * a["scale"] + a["loc"]
            yield (
                "stats.make_distribution(%s)*scale+loc.%s" % (fam, NEW[fn]),
                _quiet(lambda: getattr(d, NEW[fn])(arg)),
            )
    elif (fam, fn) == ("binom", "logpmf"):
        yield "stats.binom.logpmf", _quiet(lambda: stats.binom.logpmf(a["k"], a["n"], a["p"]))
        if getattr(stats, "Binomial", None) is not None:
            yield (
                "stats.Binomial.logpmf",
                _quiet(lambda: stats.Binomial(n=a["n"], p=a["p"]).logpmf(a["k"])),
            )
    elif (fam, fn) == ("poisson", "logpmf"):
        yield "stats.poisson.logpmf", _quiet(lambda: stats.poisson.logpmf(a["k"], a["mu"]))


def _name(fam):
    return "Normal" if fam == "norm" else "make_distribution(%s)" % fam


def _battery5(stats, special, fam, fn, a):
    """APIs for battery 5 noncentral distributions (stats.nct/ncx2/ncf and special.*)."""
    arg = a["x"] if fn in ("cdf", "sf") else a["p"]
    if fam == "ncx2":
        yield (
            "stats.ncx2.%s" % fn,
            _quiet(lambda: getattr(stats.ncx2, fn)(arg, a["df"], a["nc"])),
        )
        if fn == "cdf":
            yield "special.chndtr", _quiet(lambda: special.chndtr(a["x"], a["df"], a["nc"]))
        elif fn == "ppf":
            yield "special.chndtrix", _quiet(lambda: special.chndtrix(a["p"], a["df"], a["nc"]))
    elif fam == "ncf":
        yield (
            "stats.ncf.%s" % fn,
            _quiet(lambda: getattr(stats.ncf, fn)(arg, a["dfn"], a["dfd"], a["nc"])),
        )
        if fn == "cdf":
            yield (
                "special.ncfdtr",
                _quiet(lambda: special.ncfdtr(a["dfn"], a["dfd"], a["nc"], a["x"])),
            )
        elif fn == "ppf":
            yield (
                "special.ncfdtri",
                _quiet(lambda: special.ncfdtri(a["dfn"], a["dfd"], a["nc"], a["p"])),
            )
    elif fam == "nct":
        yield (
            "stats.nct.%s" % fn,
            _quiet(lambda: getattr(stats.nct, fn)(arg, a["df"], a["nc"])),
        )
        if fn == "cdf":
            yield "special.nctdtr", _quiet(lambda: special.nctdtr(a["df"], a["nc"], a["x"]))
        elif fn == "ppf":
            yield "special.nctdtrit", _quiet(lambda: special.nctdtrit(a["df"], a["nc"], a["p"]))


def apis(function, a, ctx):
    if "wrt" in a:
        return
    stats = ctx["stats"]
    fam, fn = function.split(".")
    if fam in NC_CONT and fn in ("cdf", "sf", "ppf", "isf"):
        from scipy import special

        yield from _battery5(stats, special, fam, fn, a)
        return
    battery4 = fn in LOG or fn == "logpmf" or fam in ("gamma", "expon", "cauchy", "laplace")
    if battery4 and not (fam == "norm" and "scale" in a):  # Normal(loc, scale): the stub's APIs
        from scipy import special

        yield from _battery4(stats, special, fam, fn, a)
        return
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
