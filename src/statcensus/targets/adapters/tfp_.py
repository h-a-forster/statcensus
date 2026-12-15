"""TensorFlow Probability adapter (binary64 and binary32, CPU). Generalised from the
2026-11-09 study. Distribution objects: ``cdf``, ``survival_function``, ``quantile``,
``log_prob``; Clopper-Pearson lower bounds through ``Beta.quantile`` (TFP has no beta
survival quantile, so upper bounds are not covered). Battery 4: ``log_cdf``,
``log_survival_function`` and ``log_prob`` too, and Gamma, Exponential (rate 1/scale, exact
for the sets' power-of-two scales), Cauchy, Laplace and Poisson. Standalone: standard
library, TF and TFP only."""

import os

NAME = "tfp"
PACKAGES = ["tensorflow-probability", "tensorflow", "tf-keras", "numpy"]
METHOD = {"cdf": "cdf", "sf": "survival_function", "ppf": "quantile", "logpdf": "log_prob",
          "logcdf": "log_cdf", "logsf": "log_survival_function", "logpmf": "log_prob"}  # fmt: skip


def setup(fmt, device):
    if device != "cpu":
        raise SystemExit("tfp adapter: cpu only in this release of statcensus")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    import tensorflow_probability as tfp

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    dt = {
        "binary64": tf.float64,
        "binary32": tf.float32,
        "binary16": tf.float16,
        "bfloat16": tf.bfloat16,
    }[fmt]
    return {"tf": tf, "tfd": tfp.distributions, "dt": dt}


def apis(function, a, ctx):
    tf, tfd, dt = ctx["tf"], ctx["tfd"], ctx["dt"]

    def T(v):
        return tf.constant(v, dtype=dt)

    def run(f):
        def call():
            r = f()
            return float(r.numpy()), r.dtype.name

        return call

    def rev(fn_of_t, val):
        def call():
            t = T(val)
            with tf.GradientTape() as tape:
                tape.watch(t)
                y = fn_of_t(t)
            g = tape.gradient(y, t)
            if g is None:
                raise RuntimeError("GradientTape returned None (no gradient registered)")
            return float(g.numpy()), g.dtype.name

        return call

    def fwd(fn_of_t, val):
        def call():
            t = T(val)
            with tf.autodiff.ForwardAccumulator(primals=t, tangents=T(1.0)) as acc:
                y = fn_of_t(t)
            g = acc.jvp(y)
            if g is None:
                raise RuntimeError("ForwardAccumulator returned None (no JVP registered)")
            return float(g.numpy()), g.dtype.name

        return call

    def both(name, fn_of_t, val):
        yield "grad:" + name, rev(fn_of_t, val)
        yield "jvp:" + name, fwd(fn_of_t, val)

    fam, fn = function.split(".")
    if "wrt" in a:
        wrt = a["wrt"]
        if fam == "norm" and fn == "dlogpdf":
            if wrt == "x":
                f = lambda t: tfd.Normal(T(a["loc"]), T(a["scale"])).log_prob(t)  # noqa: E731
            elif wrt == "loc":
                f = lambda t: tfd.Normal(t, T(a["scale"])).log_prob(T(a["x"]))  # noqa: E731
            elif wrt == "scale":
                f = lambda t: tfd.Normal(T(a["loc"]), t).log_prob(T(a["x"]))  # noqa: E731
            else:
                return
            yield from both("Normal.log_prob", f, a[wrt])
        elif fam == "norm" and fn == "dcdf" and wrt == "x":
            yield from both("Normal.cdf", lambda t: tfd.Normal(T(0.0), T(1.0)).cdf(t), a["x"])
        elif fam == "norm" and fn == "dsf" and wrt == "x":
            yield from both(
                "Normal.survival_function",
                lambda t: tfd.Normal(T(0.0), T(1.0)).survival_function(t),
                a["x"],
            )
        elif fam == "norm" and fn == "dlogcdf" and wrt == "x":
            yield from both(
                "Normal.log_cdf", lambda t: tfd.Normal(T(0.0), T(1.0)).log_cdf(t), a["x"]
            )
        elif fam == "norm" and fn == "dppf" and wrt == "p":
            yield from both(
                "Normal.quantile", lambda t: tfd.Normal(T(0.0), T(1.0)).quantile(t), a["p"]
            )
        elif fam == "t" and fn == "dlogpdf":
            if wrt == "df":
                f = lambda t: tfd.StudentT(t, T(a["loc"]), T(a["scale"])).log_prob(T(a["x"]))  # noqa: E731
            elif wrt == "x":
                f = lambda t: tfd.StudentT(T(a["df"]), T(a["loc"]), T(a["scale"])).log_prob(t)  # noqa: E731
            elif wrt == "scale":
                f = lambda t: tfd.StudentT(T(a["df"]), T(a["loc"]), t).log_prob(T(a["x"]))  # noqa: E731
            else:
                return
            yield from both("StudentT.log_prob", f, a[wrt])
        elif fam == "gamma" and fn == "dlogpdf":
            if wrt == "shape":
                f = lambda t: tfd.Gamma(concentration=t, rate=T(1.0 / a["scale"])).log_prob(  # noqa: E731
                    T(a["x"])
                )
            elif wrt == "x":
                f = lambda t: tfd.Gamma(  # noqa: E731
                    concentration=T(a["shape"]), rate=T(1.0 / a["scale"])
                ).log_prob(t)
            elif wrt == "scale":
                f = lambda t: tfd.Gamma(concentration=T(a["shape"]), rate=T(1.0) / t).log_prob(  # noqa: E731
                    T(a["x"])
                )
            else:
                return
            yield from both("Gamma.log_prob", f, a[wrt])
        elif fam == "chi2" and fn == "dcdf":
            if wrt == "x":
                yield from both("Chi2.cdf", lambda t: tfd.Chi2(T(a["df"])).cdf(t), a["x"])
                yield from both(
                    "tf.math.igamma",
                    lambda t: tf.math.igamma(T(a["df"]) / T(2.0), t / T(2.0)),
                    a["x"],
                )
            elif wrt == "df":
                yield from both("Chi2.cdf", lambda t: tfd.Chi2(t).cdf(T(a["x"])), a["df"])
                yield from both(
                    "tf.math.igamma",
                    lambda t: tf.math.igamma(t / T(2.0), T(a["x"]) / T(2.0)),
                    a["df"],
                )
        elif fam == "chi2" and fn == "dsf":
            if wrt == "x":
                yield from both(
                    "Chi2.survival_function",
                    lambda t: tfd.Chi2(T(a["df"])).survival_function(t),
                    a["x"],
                )
                yield from both(
                    "tf.math.igammac",
                    lambda t: tf.math.igammac(T(a["df"]) / T(2.0), t / T(2.0)),
                    a["x"],
                )
            elif wrt == "df":
                yield from both(
                    "Chi2.survival_function",
                    lambda t: tfd.Chi2(t).survival_function(T(a["x"])),
                    a["df"],
                )
                yield from both(
                    "tf.math.igammac",
                    lambda t: tf.math.igammac(t / T(2.0), T(a["x"]) / T(2.0)),
                    a["df"],
                )
        elif fam == "gamma" and fn == "dcdf":
            rate = T(1.0 / a["scale"])
            if wrt == "x":
                yield from both(
                    "Gamma.cdf",
                    lambda t: tfd.Gamma(concentration=T(a["shape"]), rate=rate).cdf(t),
                    a["x"],
                )
                yield from both(
                    "tf.math.igamma",
                    lambda t: tf.math.igamma(T(a["shape"]), t * rate),
                    a["x"],
                )
            elif wrt == "shape":
                yield from both(
                    "Gamma.cdf",
                    lambda t: tfd.Gamma(concentration=t, rate=rate).cdf(T(a["x"])),
                    a["shape"],
                )
                yield from both(
                    "tf.math.igamma",
                    lambda t: tf.math.igamma(t, T(a["x"]) * rate),
                    a["shape"],
                )
        elif fam == "beta" and fn == "dcdf":
            if wrt == "x":
                yield from both("Beta.cdf", lambda t: tfd.Beta(T(a["a"]), T(a["b"])).cdf(t), a["x"])
                yield from both(
                    "tf.math.betainc", lambda t: tf.math.betainc(T(a["a"]), T(a["b"]), t), a["x"]
                )
            elif wrt == "a":
                yield from both("Beta.cdf", lambda t: tfd.Beta(t, T(a["b"])).cdf(T(a["x"])), a["a"])
                yield from both(
                    "tf.math.betainc", lambda t: tf.math.betainc(t, T(a["b"]), T(a["x"])), a["a"]
                )
            elif wrt == "b":
                yield from both("Beta.cdf", lambda t: tfd.Beta(T(a["a"]), t).cdf(T(a["x"])), a["b"])
                yield from both(
                    "tf.math.betainc", lambda t: tf.math.betainc(T(a["a"]), t, T(a["x"])), a["b"]
                )
        return

    if fam == "cp":
        if fn != "lower" or a["k"] == 0:
            return
        alpha = 1 - a["level"] if "level" in a else a["alpha"]  # exact for a level in [1/2, 1)
        k, n, q = float(a["k"]), float(a["n"]), alpha / 2
        yield "Beta.quantile", run(lambda: tfd.Beta(T(k), T(n - k + 1)).quantile(T(q)))
        return
    if fn not in METHOD:
        return
    m = METHOD[fn]
    if fn == "logpmf":
        if fam == "binom":
            d = lambda: tfd.Binomial(total_count=T(float(a["n"])), probs=T(a["p"]))  # noqa: E731
            yield "Binomial.log_prob", run(lambda: d().log_prob(T(float(a["k"]))))
        elif fam == "poisson":
            yield (
                "Poisson.log_prob",
                run(lambda: tfd.Poisson(rate=T(a["mu"])).log_prob(T(float(a["k"])))),
            )
        return
    if fam == "binom":
        if fn in ("cdf", "sf"):
            yield (
                "Binomial.%s" % m,
                run(
                    lambda: getattr(tfd.Binomial(total_count=T(float(a["n"])), probs=T(a["p"])), m)(
                        T(float(a["k"]))
                    )
                ),
            )
        return
    arg = a["p"] if fn == "ppf" else a.get("x")
    if arg is None:
        return
    if fam == "norm":
        loc, scale = a.get("loc", 0.0), a.get("scale", 1.0)
        tag = "(loc,scale)" if "scale" in a else ""
        yield (
            "Normal.%s%s" % (m, tag),
            run(lambda: getattr(tfd.Normal(T(loc), T(scale)), m)(T(arg))),
        )
    elif fam == "chi2":
        yield "Chi2.%s" % m, run(lambda: getattr(tfd.Chi2(T(a["df"])), m)(T(arg)))
    elif fam == "ncx2":
        d = lambda: tfd.NoncentralChi2(df=T(a["df"]), noncentrality=T(a["nc"]))  # noqa: E731
        yield "NoncentralChi2.%s" % m, run(lambda: getattr(d(), m)(T(arg)))
    elif fam == "t":
        yield (
            "StudentT.%s" % m,
            run(lambda: getattr(tfd.StudentT(T(a["df"]), T(0.0), T(1.0)), m)(T(arg))),
        )
    elif fam == "beta":
        yield "Beta.%s" % m, run(lambda: getattr(tfd.Beta(T(a["a"]), T(a["b"])), m)(T(arg)))
    elif fam == "gamma":
        g = lambda: tfd.Gamma(concentration=T(a["shape"]), rate=T(1.0 / a["scale"]))  # noqa: E731
        yield "Gamma.%s" % m, run(lambda: getattr(g(), m)(T(arg)))
    elif fam == "expon":
        e = lambda: tfd.Exponential(rate=T(1.0 / a["scale"]))  # noqa: E731
        yield "Exponential.%s" % m, run(lambda: getattr(e(), m)(T(arg)))
    elif fam in ("cauchy", "laplace"):
        name = fam.capitalize()
        d = lambda: getattr(tfd, name)(T(a["loc"]), T(a["scale"]))  # noqa: E731
        yield "%s.%s" % (name, m), run(lambda: getattr(d(), m)(T(arg)))
