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

    fam, fn = function.split(".")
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
