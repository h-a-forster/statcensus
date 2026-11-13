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
