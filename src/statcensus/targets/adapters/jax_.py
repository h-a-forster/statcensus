"""JAX adapter (binary64 with ``jax_enable_x64``, binary32 by default; CPU, or GPU where a
CUDA build exists). Generalised from the 2026-11-09 study: every ``jax.scipy.stats``
method that exists in the installed release is called, so a newer release with more
functions is covered without an edit. Standalone: standard library and jax only."""

NAME = "jax"
PACKAGES = ["jax", "jaxlib", "numpy"]
FAMS = ("norm", "t", "chi2", "f", "beta", "binom", "gamma", "expon", "cauchy", "laplace", "poisson")
SHAPES = ("df", "dfn", "dfd", "a", "b", "shape")


def setup(fmt, device):
    import jax

    jax.config.update("jax_enable_x64", fmt == "binary64")
    platform = {"cpu": "cpu", "cuda": "gpu"}.get(device)
    if platform is None:
        raise SystemExit("jax adapter: unknown device %r" % device)
    try:
        devs = jax.devices(platform)
    except RuntimeError as exc:
        raise SystemExit("jax adapter: no %s device: %s" % (platform, exc)) from None
    import jax.numpy as jnp
    from jax.scipy import stats

    want = {
        "binary64": "float64",
        "binary32": "float32",
        "binary16": "float16",
        "bfloat16": "bfloat16",
    }[fmt]
    dt = getattr(jnp, want)
    got = str(jnp.asarray(1.0, dtype=dt).dtype)
    if got != want:
        raise SystemExit("jax adapter: dtype %s, wanted %s" % (got, want))
    return {
        "jax": jax,
        "jnp": jnp,
        "stats": stats,
        "dt": dt,
        "dev": devs[0],
        "device_name": str(devs[0].device_kind),
    }


def apis(function, a, ctx):
    jax, jnp, stats, dt, dev = ctx["jax"], ctx["jnp"], ctx["stats"], ctx["dt"], ctx["dev"]

    def T(v):
        return jax.device_put(jnp.asarray(v, dtype=dt), dev)

    def run(f):
        def call():
            r = f()
            return float(r), str(r.dtype)

        return call

    fam, fn = function.split(".")
    if fam not in FAMS:
        return
    if fam == "norm" and fn in ("logcdf", "logsf"):
        sign = 1.0 if fn == "logcdf" else -1.0
        name = "scipy.special.log_ndtr" + ("" if sign > 0 else "(-x)")
        yield name, run(lambda: jax.scipy.special.log_ndtr(sign * T(a["x"])))
    dist = getattr(stats, fam, None)
    method = getattr(dist, fn, None)
    if method is None:
        return
    arg = a["p"] if "p" in a and fam not in ("binom",) else a.get("x")
    if "scale" in a:
        kw = {"scale": T(a["scale"])}
        if "loc" in a:
            kw["loc"] = T(a["loc"])
        tag = "(loc,scale)" if "loc" in a else "(scale)"
        shape = [T(a["shape"])] if "shape" in a else []
        yield (
            "scipy.stats.%s.%s%s" % (fam, fn, tag),
            run(lambda: method(T(arg), *shape, **kw)),
        )
        return
    if fam == "binom":
        yield "scipy.stats.binom.%s" % fn, run(lambda: method(T(a["k"]), T(a["n"]), T(a["p"])))
        return
    if fam == "poisson":
        yield "scipy.stats.poisson.%s" % fn, run(lambda: method(T(a["k"]), T(a["mu"])))
        return
    shape = [a[k] for k in SHAPES if k in a]
    yield "scipy.stats.%s.%s" % (fam, fn), run(lambda: method(T(arg), *[T(s) for s in shape]))


def strd_apis(task, ctx):
    """Battery 2: jnp.mean, jnp.std(ddof=1), jnp.linalg.lstsq."""
    jax, jnp, dt, dev = ctx["jax"], ctx["jnp"], ctx["dt"], ctx["dev"]

    def V(strings):
        return jax.device_put(jnp.asarray([float(s) for s in strings], dtype=dt), dev)

    def out(r):
        return float(r), str(r.dtype)

    y = V(task["y"])
    name = task["name"]
    if task["suite"] == "univariate":
        yield name + "/mean", "numpy.mean", lambda: out(jnp.mean(y))
        yield name + "/sd", "numpy.std(ddof=1)", lambda: out(jnp.std(y, ddof=1))
        return
    cols = []
    if task["intercept"]:
        cols.append(jnp.ones(len(task["y"]), dtype=dt))
    if task["degree"] is not None:
        xv = V(task["x"]["x"])
        cols += [xv**j for j in range(1, task["degree"] + 1)]
    else:
        cols += [V(task["x"][c]) for c in task["predictors"]]
    X = jax.device_put(jnp.stack(cols, axis=1), dev)
    for j, p in enumerate(task["params"]):
        yield (
            "%s/%s" % (name, p),
            "numpy.linalg.lstsq",
            (lambda j=j: out(jnp.linalg.lstsq(X, y)[0][j])),
        )
