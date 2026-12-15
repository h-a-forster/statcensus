"""statsmodels adapter (binary64, CPU): ``proportion_confint(method='beta')`` and
``binomtest`` tails (ported from certtables' statsmodels target at 134b0c9)."""

import warnings

NAME = "statsmodels"
PACKAGES = ["statsmodels", "scipy", "numpy"]


def setup(fmt, device):
    if fmt != "binary64" or device != "cpu":
        raise SystemExit("statsmodels adapter: binary64 on cpu only")
    from statsmodels.stats import power, proportion

    return {"proportion": proportion, "power": power}


def _dtype(v):
    """The result's real type: a Python float is binary64; a NumPy scalar names its dtype."""
    dtype = getattr(v, "dtype", None)
    if dtype is not None:
        return str(dtype)
    return "float64" if isinstance(v, float) else type(v).__name__


def _quiet(fn):
    """A call returning (value, dtype); warnings go to the runner's ``warnings`` field."""

    def call():
        v = fn()
        return float(v), _dtype(v)

    return call


def apis(function, a, ctx):
    prop = ctx["proportion"]
    pw = ctx["power"]
    fam, fn = function.split(".")
    if fn == "power":
        if fam == "ttest1":
            yield (
                "stats.power.TTestPower.power",
                _quiet(
                    lambda: pw.TTestPower().power(
                        a["es"], a["n"], a["alpha"], alternative=a["alternative"]
                    )
                ),
            )
            yield (
                "stats.power.tt_solve_power",
                _quiet(
                    lambda: pw.tt_solve_power(
                        effect_size=a["es"],
                        nobs=a["n"],
                        alpha=a["alpha"],
                        power=None,
                        alternative=a["alternative"],
                    )
                ),
            )
        elif fam == "ttest2":
            yield (
                "stats.power.TTestIndPower.power",
                _quiet(
                    lambda: pw.TTestIndPower().power(
                        a["es"], a["n"], a["alpha"], ratio=a["ratio"], alternative=a["alternative"]
                    )
                ),
            )
            yield (
                "stats.power.tt_ind_solve_power",
                _quiet(
                    lambda: pw.tt_ind_solve_power(
                        effect_size=a["es"],
                        nobs1=a["n"],
                        alpha=a["alpha"],
                        power=None,
                        ratio=a["ratio"],
                        alternative=a["alternative"],
                    )
                ),
            )
        elif fam == "ztest1":
            yield (
                "stats.power.normal_power",
                _quiet(
                    lambda: pw.normal_power(
                        a["es"], a["n"], a["alpha"], alternative=a["alternative"]
                    )
                ),
            )
            yield (
                "stats.power.NormalIndPower.power(ratio=0)",
                _quiet(
                    lambda: pw.NormalIndPower().power(
                        a["es"], a["n"], a["alpha"], ratio=0, alternative=a["alternative"]
                    )
                ),
            )
        elif fam == "ztest2":
            yield (
                "stats.power.NormalIndPower.power",
                _quiet(
                    lambda: pw.NormalIndPower().power(
                        a["es"], a["n"], a["alpha"], ratio=a["ratio"], alternative=a["alternative"]
                    )
                ),
            )
            yield (
                "stats.power.zt_ind_solve_power",
                _quiet(
                    lambda: pw.zt_ind_solve_power(
                        effect_size=a["es"],
                        nobs1=a["n"],
                        alpha=a["alpha"],
                        power=None,
                        ratio=a["ratio"],
                        alternative=a["alternative"],
                    )
                ),
            )
        elif fam == "anova":
            yield (
                "stats.power.FTestAnovaPower.power",
                _quiet(
                    lambda: pw.FTestAnovaPower().power(a["es"], a["n"], a["alpha"], k_groups=a["k"])
                ),
            )
        elif fam == "ftest":
            # FTestPower reverses df_num (denominator df) and df_denom (numerator df);
            # ftest_power(effect_size, df2, df1, alpha, ncc) uses df2=dfd, df1=dfn.
            yield (
                "stats.power.FTestPower.power",
                _quiet(
                    lambda: pw.FTestPower().power(
                        a["es"], a["dfd"], a["dfn"], a["alpha"], ncc=a["ncc"]
                    )
                ),
            )
            yield (
                "stats.power.ftest_power",
                _quiet(
                    lambda: pw.ftest_power(a["es"], a["dfd"], a["dfn"], a["alpha"], ncc=a["ncc"])
                ),
            )
        elif fam == "gof":
            yield (
                "stats.power.GofChisquarePower.power",
                _quiet(
                    lambda: pw.GofChisquarePower().power(
                        a["es"], a["n"], a["alpha"], n_bins=a["bins"], ddof=a["ddof"]
                    )
                ),
            )
        return
    if fam == "cp":
        i = 0 if fn == "lower" else 1
        # table v2 gives the level; 1 - level is exact in binary64 for a level in [1/2, 1)
        alpha = 1 - a["level"] if "level" in a else a["alpha"]
        yield (
            "stats.proportion.proportion_confint(beta)",
            _quiet(lambda: prop.proportion_confint(a["k"], a["n"], alpha=alpha, method="beta")[i]),
        )
    elif fam == "binom":
        bt = getattr(prop, "binom_test", None)
        if bt is None:
            return
        k, n, p = a["k"], a["n"], a["p"]
        if fn == "cdf":  # P(X <= k)
            yield (
                "stats.proportion.binom_test(smaller)",
                _quiet(lambda: bt(k, n, p, alternative="smaller")),
            )
        elif fn == "sf":  # P(X > k) = P(X >= k + 1)
            yield (
                "stats.proportion.binom_test(larger)",
                _quiet(lambda: bt(k + 1, n, p, alternative="larger")),
            )


def strd_apis(task, ctx):
    """Battery 2: OLS (pinv) coefficients, standard errors, residual SD and R^2."""
    if task["suite"] != "linear":
        return
    import numpy as np
    import statsmodels.api as sm

    x = task["x"]
    cols = []
    if task["intercept"]:
        cols.append(np.ones(len(task["y"])))
    if task["degree"] is not None:
        xv = np.array([float(s) for s in x["x"]])
        cols += [xv**j for j in range(1, task["degree"] + 1)]
    else:
        cols += [np.array([float(s) for s in x[c]]) for c in task["predictors"]]
    X = np.stack(cols, axis=1)
    y = np.array([float(s) for s in task["y"]])
    cache = {}

    def fit():
        if "r" not in cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cache["r"] = sm.OLS(y, X).fit()
        return cache["r"]

    name, api = task["name"], "OLS.fit(pinv)"
    for j, p in enumerate(task["params"]):
        yield "%s/%s" % (name, p), api, _quiet(lambda j=j: fit().params[j])
        yield "%s/se_%s" % (name, p), api, _quiet(lambda j=j: fit().bse[j])
    yield name + "/resid_sd", api, _quiet(lambda: np.sqrt(fit().scale))
    yield name + "/r2", api, _quiet(lambda: fit().rsquared)
