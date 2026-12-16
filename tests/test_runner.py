"""The results-file contract and the watchdog, with a standard-library fake adapter."""

import gzip
import json
import sys
from pathlib import Path

from statcensus import envs
from statcensus.commands import finalize
from statcensus.enclose import enclose_point
from statcensus.points import parse_id
from statcensus.score import read_results, score_row
from statcensus.vectors import make_vector, write_vectors

FAKE = """
import os, time
NAME = "fake"
PACKAGES = []
MODE = os.environ.get("FAKE_MODE", "")

def setup(fmt, device):
    if device != "cpu":
        raise SystemExit("fake: cpu only")
    return {}

def apis(function, a, ctx):
    x = a.get("x", 0.0)
    def call():
        if MODE == "hang" and x == 1.0:
            time.sleep(60)
        if MODE == "crash" and x == 1.0:
            os._exit(3)
        if x == 2.0:
            raise ValueError("boom")
        return 0.5, "float64"
    yield "fake.half", call
"""


def _setup(tmp_path: Path, monkeypatch, mode: str):
    ids = ["norm.cdf(x=0.0)", "norm.cdf(x=1.0)", "norm.cdf(x=2.0)", "norm.cdf(x=3.0)"]
    vecs = [make_vector(parse_id(i), "binary64", enclose_point(parse_id(i))) for i in ids]
    vfile = tmp_path / "v.csv"
    write_vectors(vfile, vecs)
    adapters = tmp_path / "adapters"
    adapters.mkdir()
    (adapters / "fake_.py").write_text(FAKE)
    monkeypatch.setattr(envs, "ADAPTERS", adapters)
    monkeypatch.setenv("FAKE_MODE", mode)
    return vfile, {v.id: v for v in vecs}


def _run(tmp_path, vfile, timeout=60.0):
    out = tmp_path / "out" / "r.jsonl"
    f = envs.run_target(
        envs.python_command(sys.executable, "fake"),
        vfile,
        out,
        "binary64",
        "cpu",
        target="fake-0",
        vectors_sha256="x",
        timeout=timeout,
        log=lambda m: None,
    )
    return out, f


def test_contract_rows_and_scoring(tmp_path, monkeypatch):
    vfile, vecs = _setup(tmp_path, monkeypatch, "")
    out, f = _run(tmp_path, vfile)
    meta, rows, complete = read_results(out)
    assert complete and f == {"timeouts": 0, "crashes": 0}
    assert meta["contract"] == 1 and meta["target"] == "fake-0" and meta["format"] == "binary64"
    by = {r["id"]: r for r in rows}
    assert by["norm.cdf(x=0.0)"]["value"] == "0x1.0000000000000p-1"
    assert by["norm.cdf(x=2.0)"]["error"].startswith("ValueError")
    status = {i: score_row(r, vecs[i], "binary64").status for i, r in by.items()}
    assert status == {
        "norm.cdf(x=0.0)": "correct",
        "norm.cdf(x=1.0)": "wrong",
        "norm.cdf(x=2.0)": "error",
        "norm.cdf(x=3.0)": "wrong",
    }
    # a complete file is left alone on rerun; finalize gives a reproducible gzip
    before = out.read_bytes()
    _run(tmp_path, vfile)
    assert out.read_bytes() == before
    gz = tmp_path / "r.jsonl.gz"
    finalize(out, gz)
    assert gzip.decompress(gz.read_bytes()) == before
    assert gz.read_bytes()[4:8] == b"\0\0\0\0"  # mtime 0


def test_hang_becomes_a_row_and_the_run_resumes(tmp_path, monkeypatch):
    vfile, _ = _setup(tmp_path, monkeypatch, "hang")
    out, f = _run(tmp_path, vfile, timeout=8.0)
    _, rows, complete = read_results(out)
    assert complete and f["timeouts"] == 1
    assert {r["id"]: r.get("error") for r in rows}["norm.cdf(x=1.0)"] == "Timeout"
    assert len(rows) == 4


def test_crash_becomes_a_row(tmp_path, monkeypatch):
    vfile, _ = _setup(tmp_path, monkeypatch, "crash")
    out, f = _run(tmp_path, vfile)
    _, rows, complete = read_results(out)
    assert complete and f["crashes"] == 1
    assert {r["id"]: r.get("error") for r in rows}["norm.cdf(x=1.0)"] == "Crash:3"
    assert [json.loads(x) for x in out.read_text().splitlines()][-1] == {"end": 4}


def test_a_device_request_never_falls_back(tmp_path, monkeypatch):
    """A GPU run where the adapter refuses the device stops before the first call, loudly."""
    import pytest

    vfile, _ = _setup(tmp_path, monkeypatch, "")
    out = tmp_path / "out" / "cuda.jsonl"
    with pytest.raises(RuntimeError, match="before its first call"):
        cmd = envs.python_command(sys.executable, "fake")
        envs.run_target(cmd, vfile, out, "binary64", "cuda", target="fake-0",
                        vectors_sha256="x", log=lambda m: None)  # fmt: skip
    assert not out.exists() or "value" not in out.read_text()


ROUTES = {  # one point per battery 4 family pattern -> the SciPy APIs it must reach
    "norm.logcdf(x=-3.0)": {"stats.norm.logcdf", "special.log_ndtr", "stats.Normal.logcdf"},
    "t.logsf(df=3.0;x=2.0)": {"stats.t.logsf", "stats.make_distribution(t).logccdf"},
    "beta.logpdf(a=2.0;b=5.0;x=0.3)": {"stats.beta.logpdf", "stats.make_distribution(beta).logpdf"},
    "gamma.isf(shape=2.5;scale=4.0;p=0.05)": {
        "stats.gamma.isf(scale)", "stats.make_distribution(gamma)*scale.iccdf"},
    "expon.logcdf(scale=0.125;x=0.001)": {
        "stats.expon.logcdf(scale)", "stats.make_distribution(expon)*scale.logcdf"},
    "cauchy.cdf(loc=-2.0;scale=0.5;x=0.0)": {
        "stats.cauchy.cdf(loc,scale)", "stats.make_distribution(cauchy)*scale+loc.cdf"},
    "laplace.ppf(loc=-3.5;scale=0.25;p=0.975)": {
        "stats.laplace.ppf(loc,scale)", "stats.make_distribution(laplace)*scale+loc.icdf"},
    "binom.logpmf(n=20;p=0.25;k=5)": {"stats.binom.logpmf", "stats.Binomial.logpmf"},
    "poisson.logpmf(mu=3.0;k=2)": {"stats.poisson.logpmf"},
}  # fmt: skip


def test_scipy_adapter_routes_battery_4_functions():
    """Each new family pattern reaches the intended APIs (not a battery 1 method of the same
    family, such as binom.sf for binom.logpmf), and an easy point is scored correct."""
    import pytest

    pytest.importorskip("scipy")
    from statcensus.targets.runner import decode_args, load_adapter

    ad = load_adapter(str(envs.ADAPTERS / "scipy_.py"))
    ctx = ad.setup("binary64", "cpu")
    for pid, want in ROUTES.items():
        v = make_vector(parse_id(pid), "binary64", enclose_point(parse_id(pid)))
        got = {}
        for api, call in ad.apis(v.function, decode_args(v.args), ctx):
            value, dtype = call()
            rec = {"id": pid, "api": api, "value": float(value).hex(), "dtype": dtype}
            got[api] = score_row(rec, v, "binary64").status
        assert set(got) == want, pid
        assert set(got.values()) == {"correct"}, (pid, got)


def test_statsmodels_adapter_skips_battery_4_functions():
    """statsmodels has none of the battery 4 functions: binom.logpmf must not fall into its
    binomial-tail branch (which would score a tail probability as a log pmf)."""
    import pytest

    pytest.importorskip("statsmodels")
    from statcensus.targets.runner import decode_args, load_adapter

    ad = load_adapter(str(envs.ADAPTERS / "statsmodels_.py"))
    ctx = ad.setup("binary64", "cpu")
    for pid in ROUTES:
        v = make_vector(parse_id(pid), "binary64", enclose_point(parse_id(pid)))
        assert list(ad.apis(v.function, decode_args(v.args), ctx)) == [], pid


BATTERY5_SCIPY = {
    "ncx2.cdf(df=5.0;nc=10.0;x=12.0)": {"stats.ncx2.cdf", "special.chndtr"},
    "ncx2.ppf(df=5.0;nc=10.0;p=0.95)": {"stats.ncx2.ppf", "special.chndtrix"},
    "ncf.cdf(dfn=2.0;dfd=20.0;nc=10.0;x=5.0)": {"stats.ncf.cdf", "special.ncfdtr"},
    "ncf.ppf(dfn=2.0;dfd=20.0;nc=10.0;p=0.5)": {"stats.ncf.ppf", "special.ncfdtri"},
    "nct.cdf(df=5.0;nc=3.0;x=2.0)": {"stats.nct.cdf", "special.nctdtr"},
    "nct.ppf(df=5.0;nc=3.0;p=0.05)": {"stats.nct.ppf", "special.nctdtrit"},
    "nct.isf(df=5.0;nc=3.0;p=0.05)": {"stats.nct.isf"},
}

BATTERY5_SM = {
    "ttest1.power(es=0.5;n=30;alpha=0.05;alternative=two-sided)": {
        "stats.power.TTestPower.power",
        "stats.power.tt_solve_power",
    },
    "ttest2.power(es=0.5;n=20;ratio=2.0;alpha=0.05;alternative=two-sided)": {
        "stats.power.TTestIndPower.power",
        "stats.power.tt_ind_solve_power",
    },
    "ztest1.power(es=0.5;n=30;alpha=0.05;alternative=two-sided)": {
        "stats.power.normal_power",
        "stats.power.NormalIndPower.power(ratio=0)",
    },
    "ztest2.power(es=0.5;n=50;ratio=0.5;alpha=0.05;alternative=two-sided)": {
        "stats.power.NormalIndPower.power",
        "stats.power.zt_ind_solve_power",
    },
    "anova.power(es=0.4;n=50;k=5;alpha=0.01)": {"stats.power.FTestAnovaPower.power"},
    "ftest.power(es=0.4;dfn=4.0;dfd=45.0;ncc=1;alpha=0.01)": {
        "stats.power.FTestPower.power",
        "stats.power.ftest_power",
    },
    "gof.power(es=0.3;n=100;bins=5;ddof=1;alpha=0.05)": {"stats.power.GofChisquarePower.power"},
}


def test_scipy_and_statsmodels_adapters_route_battery_5_functions():
    import pytest

    pytest.importorskip("scipy")
    pytest.importorskip("statsmodels")
    from statcensus.targets.runner import decode_args, load_adapter

    for adapter_file, routes in (("scipy_.py", BATTERY5_SCIPY), ("statsmodels_.py", BATTERY5_SM)):
        ad = load_adapter(str(envs.ADAPTERS / adapter_file))
        ctx = ad.setup("binary64", "cpu")
        for pid, want in routes.items():
            v = make_vector(parse_id(pid), "binary64", enclose_point(parse_id(pid)))
            got = {}
            for api, call in ad.apis(v.function, decode_args(v.args), ctx):
                value, dtype = call()
                rec = {"id": pid, "api": api, "value": float(value).hex(), "dtype": dtype}
                got[api] = score_row(rec, v, "binary64").status
            assert set(got) == want, (adapter_file, pid, got)
            assert set(got.values()) == {"correct"}, (adapter_file, pid, got)


def test_scipy_and_statsmodels_skip_battery_6_derivatives():
    """Neither SciPy nor statsmodels is an autodiff target: derivative rows must yield nothing."""
    import pytest

    pytest.importorskip("scipy")
    from statcensus.targets.runner import decode_args, load_adapter

    pids = [
        "norm.dlogpdf(loc=0.0;scale=1.0;x=1.0;wrt=x)",
        "norm.dlogcdf(x=-10.0;wrt=x)",
        "gamma.dcdf(shape=2.5;scale=1.0;x=3.0;wrt=shape)",
        "beta.dcdf(a=2.0;b=5.0;x=0.3;wrt=a)",
    ]
    for adapter_file in ("scipy_.py", "statsmodels_.py"):
        if adapter_file == "statsmodels_.py":
            pytest.importorskip("statsmodels")
        ad = load_adapter(str(envs.ADAPTERS / adapter_file))
        ctx = ad.setup("binary64", "cpu")
        for pid in pids:
            v = make_vector(parse_id(pid), "binary64", enclose_point(parse_id(pid)))
            assert list(ad.apis(v.function, decode_args(v.args), ctx)) == [], (adapter_file, pid)


def test_julia_runner_records_rmath_jll_version(tmp_path):
    """Distributions.jl runner records the indirect Rmath_jll version in meta.versions."""
    import pytest

    cfg = envs.load_config()
    dist_env = next(e for e in envs.environments(cfg) if e.runner == "julia")
    try:
        cmd = envs.runner_command(dist_env)
    except FileNotFoundError:
        pytest.skip("pinned Julia not installed")

    pid = "norm.cdf(x=0.0)"
    v = make_vector(parse_id(pid), "binary64", enclose_point(parse_id(pid)))
    vfile = tmp_path / "v.csv"
    write_vectors(vfile, [v])
    out = tmp_path / "out.jsonl"
    f = envs.run_target(
        cmd,
        vfile,
        out,
        "binary64",
        "cpu",
        target=dist_env.name,
        vectors_sha256="x",
        runner="julia",
        log=lambda m: None,
    )
    meta, rows, complete = read_results(out)
    assert complete and f == {"timeouts": 0, "crashes": 0}
    assert meta["versions"].get("Rmath_jll"), meta["versions"]
    assert len(rows) == 1
    assert score_row(rows[0], v, "binary64").status == "correct"
