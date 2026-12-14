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

    def rev(fn_of_t, val):
        def call():
            g = jax.grad(fn_of_t)(T(val))
            return float(g), str(g.dtype)

        return call

    def fwd(fn_of_t, val):
        def call():
            _, g = jax.jvp(fn_of_t, (T(val),), (T(1.0),))
            return float(g), str(g.dtype)

        return call

    def both(name, fn_of_t, val):
        yield "grad:" + name, rev(fn_of_t, val)
        yield "jvp:" + name, fwd(fn_of_t, val)

    fam, fn = function.split(".")
    if "wrt" in a:
        wrt = a["wrt"]
        sp = jax.scipy.special
        if fam == "norm" and fn == "dlogpdf":
            if wrt == "x":
                f = lambda t: stats.norm.logpdf(t, loc=T(a["loc"]), scale=T(a["scale"]))  # noqa: E731
            elif wrt == "loc":
                f = lambda t: stats.norm.logpdf(T(a["x"]), loc=t, scale=T(a["scale"]))  # noqa: E731
            elif wrt == "scale":
                f = lambda t: stats.norm.logpdf(T(a["x"]), loc=T(a["loc"]), scale=t)  # noqa: E731
            else:
                return
            yield from both("scipy.stats.norm.logpdf", f, a[wrt])
        elif fam == "norm" and fn == "dcdf" and wrt == "x":
            yield from both("scipy.stats.norm.cdf", lambda t: stats.norm.cdf(t), a["x"])
            yield from both("scipy.special.ndtr", lambda t: sp.ndtr(t), a["x"])
        elif fam == "norm" and fn == "dsf" and wrt == "x":
            yield from both("scipy.stats.norm.sf", lambda t: stats.norm.sf(t), a["x"])
        elif fam == "norm" and fn == "dlogcdf" and wrt == "x":
            yield from both("scipy.stats.norm.logcdf", lambda t: stats.norm.logcdf(t), a["x"])
            yield from both("scipy.special.log_ndtr", lambda t: sp.log_ndtr(t), a["x"])
        elif fam == "norm" and fn == "dppf" and wrt == "p":
            yield from both("scipy.stats.norm.ppf", lambda t: stats.norm.ppf(t), a["p"])
            yield from both("scipy.special.ndtri", lambda t: sp.ndtri(t), a["p"])
        elif fam == "t" and fn == "dlogpdf":
            if wrt == "df":
                f = lambda t: stats.t.logpdf(T(a["x"]), t, loc=T(a["loc"]), scale=T(a["scale"]))  # noqa: E731
            elif wrt == "x":
                f = lambda t: stats.t.logpdf(t, T(a["df"]), loc=T(a["loc"]), scale=T(a["scale"]))  # noqa: E731
            elif wrt == "scale":
                f = lambda t: stats.t.logpdf(T(a["x"]), T(a["df"]), loc=T(a["loc"]), scale=t)  # noqa: E731
            else:
                return
            yield from both("scipy.stats.t.logpdf", f, a[wrt])
        elif fam == "gamma" and fn == "dlogpdf":
            if wrt == "shape":
                f = lambda t: stats.gamma.logpdf(T(a["x"]), t, scale=T(a["scale"]))  # noqa: E731
            elif wrt == "x":
                f = lambda t: stats.gamma.logpdf(t, T(a["shape"]), scale=T(a["scale"]))  # noqa: E731
            elif wrt == "scale":
                f = lambda t: stats.gamma.logpdf(T(a["x"]), T(a["shape"]), scale=t)  # noqa: E731
            else:
                return
            yield from both("scipy.stats.gamma.logpdf", f, a[wrt])
        elif fam == "chi2" and fn == "dcdf":
            if wrt == "x":
                if hasattr(stats.chi2, "cdf"):
                    yield from both(
                        "scipy.stats.chi2.cdf", lambda t: stats.chi2.cdf(t, T(a["df"])), a["x"]
                    )
                yield from both(
                    "scipy.special.gammainc",
                    lambda t: sp.gammainc(T(a["df"]) / T(2.0), t / T(2.0)),
                    a["x"],
                )
            elif wrt == "df":
                if hasattr(stats.chi2, "cdf"):
                    yield from both(
                        "scipy.stats.chi2.cdf", lambda t: stats.chi2.cdf(T(a["x"]), t), a["df"]
                    )
                yield from both(
                    "scipy.special.gammainc",
                    lambda t: sp.gammainc(t / T(2.0), T(a["x"]) / T(2.0)),
                    a["df"],
                )
        elif fam == "chi2" and fn == "dsf":
            if wrt == "x":
                if hasattr(stats.chi2, "sf"):
                    yield from both(
                        "scipy.stats.chi2.sf", lambda t: stats.chi2.sf(t, T(a["df"])), a["x"]
                    )
                yield from both(
                    "scipy.special.gammaincc",
                    lambda t: sp.gammaincc(T(a["df"]) / T(2.0), t / T(2.0)),
                    a["x"],
                )
            elif wrt == "df":
                if hasattr(stats.chi2, "sf"):
                    yield from both(
                        "scipy.stats.chi2.sf", lambda t: stats.chi2.sf(T(a["x"]), t), a["df"]
                    )
                yield from both(
                    "scipy.special.gammaincc",
                    lambda t: sp.gammaincc(t / T(2.0), T(a["x"]) / T(2.0)),
                    a["df"],
                )
        elif fam == "gamma" and fn == "dcdf":
            if wrt == "x":
                if hasattr(stats.gamma, "cdf"):
                    yield from both(
                        "scipy.stats.gamma.cdf",
                        lambda t: stats.gamma.cdf(t, T(a["shape"]), scale=T(a["scale"])),
                        a["x"],
                    )
                yield from both(
                    "scipy.special.gammainc",
                    lambda t: sp.gammainc(T(a["shape"]), t / T(a["scale"])),
                    a["x"],
                )
            elif wrt == "shape":
                if hasattr(stats.gamma, "cdf"):
                    yield from both(
                        "scipy.stats.gamma.cdf",
                        lambda t: stats.gamma.cdf(T(a["x"]), t, scale=T(a["scale"])),
                        a["shape"],
                    )
                yield from both(
                    "scipy.special.gammainc",
                    lambda t: sp.gammainc(t, T(a["x"]) / T(a["scale"])),
                    a["shape"],
                )
        elif fam == "beta" and fn == "dcdf":
            if wrt == "x":
                if hasattr(stats.beta, "cdf"):
                    yield from both(
                        "scipy.stats.beta.cdf",
                        lambda t: stats.beta.cdf(t, T(a["a"]), T(a["b"])),
                        a["x"],
                    )
                yield from both(
                    "scipy.special.betainc",
                    lambda t: sp.betainc(T(a["a"]), T(a["b"]), t),
                    a["x"],
                )
            elif wrt == "a":
                if hasattr(stats.beta, "cdf"):
                    yield from both(
                        "scipy.stats.beta.cdf",
                        lambda t: stats.beta.cdf(T(a["x"]), t, T(a["b"])),
                        a["a"],
                    )
                yield from both(
                    "scipy.special.betainc",
                    lambda t: sp.betainc(t, T(a["b"]), T(a["x"])),
                    a["a"],
                )
            elif wrt == "b":
                if hasattr(stats.beta, "cdf"):
                    yield from both(
                        "scipy.stats.beta.cdf",
                        lambda t: stats.beta.cdf(T(a["x"]), T(a["a"]), t),
                        a["b"],
                    )
                yield from both(
                    "scipy.special.betainc",
                    lambda t: sp.betainc(T(a["a"]), t, T(a["x"])),
                    a["b"],
                )
        elif fam == "gamma" and fn == "dsample" and wrt == "shape":
            yield (
                "grad:lax.random_gamma_grad",
                run(lambda: jax.lax.random_gamma_grad(T(a["shape"]), T(a["x"]))),
            )
        return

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
