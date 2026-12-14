"""PyTorch adapter (binary64 and binary32; CPU and CUDA). Generalised from the 2026-11-09
four-library study (run_lib.py). Standalone: standard library and torch only.

Distribution objects (``torch.distributions``) and the special functions they are built
on. Chi2 and Normal have no survival method, so ``special.gammaincc`` stands in for the
chi-square SF and ``special.ndtr(-x)`` for the normal SF. ``cuda`` fails loudly when CUDA
is not available: there is no silent fall-back to the CPU.

Battery 4: ``log_prob`` of StudentT, Chi2, FisherSnedecor, Beta, Gamma, Binomial and
Poisson; ``cdf`` and ``icdf`` of Gamma, Exponential, Cauchy and Laplace where defined;
``special.log_ndtr`` for the normal log tails. Gamma and Exponential take the rate
1/scale (exact: the sets' scales are powers of two).
"""

NAME = "torch"
PACKAGES = ["torch", "numpy"]


#: family -> (distribution name, constructor from (D, T, args)) for log_prob
LOGPDF = {
    "t": ("StudentT", lambda D, T, a: D.StudentT(T(a["df"]))),
    "chi2": ("Chi2", lambda D, T, a: D.Chi2(T(a["df"]))),
    "f": ("FisherSnedecor", lambda D, T, a: D.FisherSnedecor(T(a["dfn"]), T(a["dfd"]))),
    "beta": ("Beta", lambda D, T, a: D.Beta(T(a["a"]), T(a["b"]))),
    "gamma": ("Gamma", lambda D, T, a: D.Gamma(T(a["shape"]), T(1.0 / a["scale"]))),
}


def setup(fmt, device):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    extra_versions = {}
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "torch adapter: device cuda requested but torch.cuda.is_available() is False"
            )
        torch.cuda.manual_seed_all(0)
        name = torch.cuda.get_device_name(0)
        if torch.version.cuda:
            extra_versions["cuda"] = str(torch.version.cuda)
        major, minor = torch.cuda.get_device_capability(0)
        extra_versions["cuda_capability"] = "%d.%d" % (major, minor)
    elif device == "cpu":
        name = "cpu"
    else:
        raise SystemExit("torch adapter: unknown device %r" % device)
    dt = {
        "binary64": torch.float64,
        "binary32": torch.float32,
        "binary16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[fmt]
    want = str(dt)
    return {
        "torch": torch,
        "dt": dt,
        "dev": device,
        "device_name": name,
        "versions": extra_versions,
        "want": want,
    }


def apis(function, a, ctx):
    torch, dt, dev = ctx["torch"], ctx["dt"], ctx["dev"]
    D = torch.distributions

    def T(v):
        return torch.tensor(v, dtype=dt, device=dev)

    def run(f):
        def call():
            r = f()
            if str(r.device).split(":")[0] != dev:
                raise RuntimeError("result on %s, not %s" % (r.device, dev))
            return float(r.item()), str(r.dtype).replace("torch.", "")

        return call

    fam, fn = function.split(".")
    if fam == "norm" and fn in ("logcdf", "logsf"):
        if fn == "logcdf":
            yield "special.log_ndtr", run(lambda: torch.special.log_ndtr(T(a["x"])))
        else:
            yield "special.log_ndtr(-x)", run(lambda: torch.special.log_ndtr(-T(a["x"])))
        return
    if fn == "logpdf" and fam in LOGPDF:
        name, make = LOGPDF[fam]
        yield "distributions.%s.log_prob" % name, run(lambda: make(D, T, a).log_prob(T(a["x"])))
        return
    if fn == "logpmf":
        if fam == "binom":
            B = lambda: D.Binomial(total_count=T(float(a["n"])), probs=T(a["p"]))  # noqa: E731
            yield "distributions.Binomial.log_prob", run(lambda: B().log_prob(T(float(a["k"]))))
        elif fam == "poisson":
            P = lambda: D.Poisson(T(a["mu"]))  # noqa: E731
            yield "distributions.Poisson.log_prob", run(lambda: P().log_prob(T(float(a["k"]))))
        return
    if fam == "gamma":
        G = lambda: D.Gamma(T(a["shape"]), T(1.0 / a["scale"]))  # noqa: E731
        if fn == "cdf":
            yield "distributions.Gamma.cdf", run(lambda: G().cdf(T(a["x"])))
        elif fn == "sf":
            yield (
                "special.gammaincc(x*rate)",
                run(
                    lambda: torch.special.gammaincc(T(a["shape"]), T(a["x"]) * T(1.0 / a["scale"]))
                ),
            )
        return
    if fam in ("expon", "cauchy", "laplace"):
        if fam == "expon":
            name, make = "Exponential", lambda: D.Exponential(T(1.0 / a["scale"]))
        else:
            name = fam.capitalize()
            make = lambda: getattr(D, name)(T(a["loc"]), T(a["scale"]))  # noqa: E731
        if fn == "cdf":
            yield "distributions.%s.cdf" % name, run(lambda: make().cdf(T(a["x"])))
        elif fn == "ppf":
            yield "distributions.%s.icdf" % name, run(lambda: make().icdf(T(a["p"])))
        return
    if fam == "norm" and "scale" in a:
        N = lambda: D.Normal(T(a["loc"]), T(a["scale"]))  # noqa: E731
        if fn == "logpdf":
            yield "distributions.Normal.log_prob", run(lambda: N().log_prob(T(a["x"])))
        elif fn == "cdf":
            yield "distributions.Normal.cdf", run(lambda: N().cdf(T(a["x"])))
        elif fn == "ppf":
            yield "distributions.Normal.icdf", run(lambda: N().icdf(T(a["p"])))
        return
    if fam == "norm":
        N = lambda: D.Normal(T(0.0), T(1.0))  # noqa: E731
        if fn == "cdf":
            yield "distributions.Normal.cdf", run(lambda: N().cdf(T(a["x"])))
            yield "special.ndtr", run(lambda: torch.special.ndtr(T(a["x"])))
        elif fn == "sf":
            yield "special.ndtr(-x)", run(lambda: torch.special.ndtr(-T(a["x"])))
        elif fn == "ppf":
            yield "distributions.Normal.icdf", run(lambda: N().icdf(T(a["p"])))
            yield "special.ndtri", run(lambda: torch.special.ndtri(T(a["p"])))
    elif fam == "chi2" and fn == "cdf":
        yield "distributions.Chi2.cdf", run(lambda: D.Chi2(T(a["df"])).cdf(T(a["x"])))
        yield "special.gammainc", run(lambda: torch.special.gammainc(T(a["df"]) / 2, T(a["x"]) / 2))
    elif fam == "chi2" and fn == "sf":
        yield (
            "special.gammaincc",
            run(lambda: torch.special.gammaincc(T(a["df"]) / 2, T(a["x"]) / 2)),
        )


def strd_apis(task, ctx):
    """Battery 2: mean, std and linalg.lstsq (default driver: gelsy on CPU, gels on CUDA)."""
    torch, dt, dev = ctx["torch"], ctx["dt"], ctx["dev"]

    def V(strings):
        return torch.tensor([float(s) for s in strings], dtype=dt, device=dev)

    def out(r):
        return float(r.item()), str(r.dtype).replace("torch.", "")

    y = V(task["y"])
    name = task["name"]
    if task["suite"] == "univariate":
        yield name + "/mean", "mean", lambda: out(torch.mean(y))
        yield name + "/sd", "std", lambda: out(torch.std(y))
        return
    cols = []
    if task["intercept"]:
        cols.append(torch.ones(len(task["y"]), dtype=dt, device=dev))
    if task["degree"] is not None:
        xv = V(task["x"]["x"])
        cols += [xv**j for j in range(1, task["degree"] + 1)]
    else:
        cols += [V(task["x"][c]) for c in task["predictors"]]
    X = torch.stack(cols, dim=1)
    for j, p in enumerate(task["params"]):
        yield (
            "%s/%s" % (name, p),
            "linalg.lstsq",
            (lambda j=j: out(torch.linalg.lstsq(X, y.unsqueeze(1)).solution[j, 0])),
        )
