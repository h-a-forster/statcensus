"""CPU-safe unit and regression tests for GPU pairing, PyTorch CUDA adapter contracts,
and StRD error-only edge cases."""

from __future__ import annotations

import gzip
import json
import math
import sys
import types
from pathlib import Path

import pytest

from statcensus import envs
from statcensus.census import FileScore, gpu_pairs
from statcensus.score import Scored, read_results
from statcensus.strd import strd_summary
from statcensus.targets.runner import load_adapter

ROOT = Path(__file__).resolve().parents[1]


def _scored(
    pid: str,
    api: str,
    status: str,
    value: str = "",
    lre: float = 15.0,
    tight: str = "",
) -> Scored:
    return Scored(
        id=pid,
        api=api,
        function=pid.split("(")[0],
        value=value,
        status=status,
        lre_lo=lre,
        lre_hi=lre,
        ulps=0.0 if status == "correct" else math.inf,
        tiny=False,
        note="err" if status == "error" else "",
        tight=tight or (status if status in ("correct", "wrong") else ""),
    )


def test_gpu_pairs_does_not_count_dual_errors_as_bit_identical():
    """Regression: two error rows both have value == '', which must not increment
    same_value (Bit-identical). Hardware metadata from the CUDA file is preserved."""
    cpu_meta = {
        "adapter": "torch",
        "format": "binary16",
        "device": "cpu",
        "device_name": "cpu",
        "platform": "Windows-11",
        "versions": {"torch": "2.15.0"},
    }
    gpu_meta = {
        "adapter": "torch",
        "format": "binary16",
        "device": "cuda",
        "device_name": "NVIDIA GeForce RTX 4070 SUPER",
        "platform": "Windows-11",
        "versions": {"torch": "2.15.0+cu132", "cuda": "13.2", "cuda_capability": "8.9"},
    }
    cpu_rows = [
        _scored("norm.cdf(x=0.0)", "special.ndtr", "correct", "0x1p-1", 15.0),
        _scored("norm.ppf(p=0.5)", "special.ndtri", "error", "", math.nan),
        _scored("chi2.cdf(df=50.0;x=50.0)", "special.gammainc", "correct", "0x1p-1", 3.4),
    ]
    gpu_rows = [
        _scored("norm.cdf(x=0.0)", "special.ndtr", "correct", "0x1p-1", 15.0),
        _scored("norm.ppf(p=0.5)", "special.ndtri", "error", "", math.nan),
        _scored("chi2.cdf(df=50.0;x=50.0)", "special.gammainc", "error", "", math.nan),
    ]
    files = [
        FileScore("torch-2.15.0-cpu", "census", cpu_meta, "grid", cpu_rows),
        FileScore("torch-2.15.0-cu132", "census", gpu_meta, "grid", gpu_rows),
    ]
    (pair,) = gpu_pairs(files)
    assert pair["common"] == 3
    assert pair["same_value"] == 1  # only norm.cdf; dual error on norm.ppf is excluded
    assert pair["error_both"] == 1
    assert pair["error_gpu_only"] == 1
    assert pair["error_cpu_only"] == 0
    assert pair["device_name"] == "NVIDIA GeForce RTX 4070 SUPER"
    assert pair["cuda_version"] == "13.2"
    assert pair["gpu_version"] == "2.15.0+cu132"


def _make_stub_torch(*, cuda_available: bool, return_device: str = "cuda"):
    """Minimal pure-Python torch stand-in so adapter contracts run on CPU-only CI."""
    calls: list[tuple] = []

    class StubTensor:
        def __init__(self, v, dtype, device):
            self._v = float(v)
            self.dtype = dtype
            self.device = device

        def item(self):
            return self._v

    torch_mod = types.ModuleType("torch")
    torch_mod.float64 = "torch.float64"
    torch_mod.float32 = "torch.float32"
    torch_mod.float16 = "torch.float16"
    torch_mod.bfloat16 = "torch.bfloat16"
    torch_mod.set_num_threads = lambda n: calls.append(("threads", n))
    torch_mod.manual_seed = lambda s: calls.append(("seed", s))
    torch_mod.tensor = lambda v, dtype, device: StubTensor(v, dtype, device)

    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        manual_seed_all=lambda s: calls.append(("cuda_seed", s)),
        get_device_name=lambda idx: "Stub RTX 4070 SUPER",
        get_device_capability=lambda idx: (8, 9),
    )
    torch_mod.cuda = cuda_ns
    torch_mod.version = types.SimpleNamespace(cuda="13.2")
    torch_mod.special = types.SimpleNamespace(
        ndtr=lambda t: StubTensor(0.5, t.dtype, return_device),
        log_ndtr=lambda t: StubTensor(-0.693, t.dtype, return_device),
    )
    torch_mod.distributions = types.SimpleNamespace(
        Normal=lambda loc, scale: types.SimpleNamespace(
            cdf=lambda t: StubTensor(0.5, t.dtype, return_device),
        ),
    )
    return torch_mod, calls


def test_torch_adapter_cuda_refuses_fallback_and_records_metadata(monkeypatch):
    ad = load_adapter(str(envs.ADAPTERS / "torch_.py"))

    stub_no_cuda, _ = _make_stub_torch(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", stub_no_cuda)
    with pytest.raises(SystemExit, match="cuda requested"):
        ad.setup("binary64", "cuda")

    stub_cuda, calls = _make_stub_torch(cuda_available=True, return_device="cuda:0")
    monkeypatch.setitem(sys.modules, "torch", stub_cuda)
    ctx = ad.setup("binary64", "cuda")
    assert ("threads", 1) in calls
    assert ("seed", 0) in calls
    assert ("cuda_seed", 0) in calls
    assert ctx["device_name"] == "Stub RTX 4070 SUPER"
    assert ctx["versions"] == {"cuda": "13.2", "cuda_capability": "8.9"}
    apis = dict(ad.apis("norm.logcdf", {"x": 0.0}, ctx))
    assert apis["special.log_ndtr"]() == (-0.693, "float64")

    # Wrong device returned by a kernel must fail loudly, never pass silently
    stub_bad_dev, _ = _make_stub_torch(cuda_available=True, return_device="cpu")
    monkeypatch.setitem(sys.modules, "torch", stub_bad_dev)
    ctx_bad = ad.setup("binary64", "cuda")
    apis_bad = dict(ad.apis("norm.logcdf", {"x": 0.0}, ctx_bad))
    with pytest.raises(RuntimeError, match="result on cpu, not cuda"):
        apis_bad["special.log_ndtr"]()


def test_committed_pytorch_cuda_raw_files_include_battery4_and_hardware_meta():
    """Verify committed PyTorch CUDA raw files cover battery 1 and battery 4 (dists)
    across all four precisions, with valid CUDA hardware metadata."""
    cuda_dir = ROOT / "results" / "raw" / "torch-2.15.0-cu132"
    expected_dists = [
        f"dists-{fmt}-cuda.jsonl.gz" for fmt in ("binary64", "binary32", "binary16", "bfloat16")
    ]
    for name in expected_dists:
        path = cuda_dir / name
        assert path.exists(), f"missing Battery 4 CUDA file: {name}"
        meta, rows, complete = read_results(path)
        assert complete and rows
        assert meta["device"] == "cuda"
        assert meta["device_name"]
        assert meta["versions"].get("torch", "").endswith("+cu132")
        assert meta["versions"].get("cuda")


def test_strd_summary_handles_all_error_group(tmp_path: Path):
    """Regression: when every call in a StRD group errors, worst_lre is None / '-'
    rather than the sentinel 99.0."""
    ref = tmp_path / "results" / "strd" / "reference.csv"
    ref.parent.mkdir(parents=True)
    ref.write_text(
        "dataset,suite,difficulty,quantity,certified,cap,ceiling_f64,ceiling_f32\n"
        "PiDigits,univariate,lower,mean,4.5348,15,15.00,7.00\n",
        encoding="utf-8",
    )
    raw = tmp_path / "results" / "strd" / "raw" / "fake-0" / "strd-binary64-cpu.jsonl.gz"
    raw.parent.mkdir(parents=True)
    lines = [
        json.dumps({"meta": {"format": "binary64", "device": "cpu"}}),
        json.dumps({"id": "PiDigits/mean", "api": "mean", "error": "RuntimeError: boom"}),
        json.dumps({"end": 1}),
    ]
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    out = strd_summary(tmp_path)
    (row,) = out["rows"]
    assert row["failures"] == 1
    assert row["worst_lre"] is None
    assert out["markdown"][-1].endswith("| - |")
