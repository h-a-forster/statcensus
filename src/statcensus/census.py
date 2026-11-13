"""Battery 1 (certified tables), battery 3 (drift) and the GPU comparison: score every raw
results file and aggregate (docs/DESIGN.md 4).

Everything here is deterministic in the committed inputs (vectors and ``results/raw``), so
CI can regenerate the summaries and ``git diff --exit-code results/`` catches drift.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from statcensus.score import Scored, read_results, score_row
from statcensus.vectors import TABLE, Vector, read_vectors

#: Points shown by name in the scoreboard: (id, label).
SPOTLIGHT = (("chi2.cdf(df=50.0;x=50.0)", "Chi2(50).cdf(50)"),)


@dataclass
class FileScore:
    env: str
    battery: str
    meta: dict
    vset: str
    rows: list[Scored]


@dataclass
class Counts:
    scored: int = 0
    correct: int = 0
    wrong: int = 0
    undecided: int = 0
    error: int = 0
    out_of_range: int = 0
    dtype: int = 0
    lre_min: float = math.inf
    ulps_max: float = 0.0
    worst_id: str = ""
    extra: dict = field(default_factory=dict)

    def add(self, s: Scored) -> None:
        if s.status in ("correct", "wrong", "undecided"):
            self.scored += 1
            setattr(self, s.status, getattr(self, s.status) + 1)
            if not s.tiny:
                lre = 0.0 if math.isnan(s.lre_lo) else s.lre_lo
                if lre < self.lre_min:
                    self.lre_min, self.worst_id = lre, s.id
                if math.isfinite(s.ulps):
                    self.ulps_max = max(self.ulps_max, s.ulps)
        elif s.status == "error":
            self.error += 1
        elif s.status == "out-of-range":
            self.out_of_range += 1
        elif s.status == "dtype":
            self.dtype += 1
        else:
            raise ValueError(f"unexpected status {s.status} for {s.id}")


def load_vectors(root: Path) -> dict[str, dict[str, Vector]]:
    out = {}
    for path in sorted((root / "vectors" / TABLE).glob("*.csv")):
        out[path.name] = {v.id: v for v in read_vectors(path)}
    return out


def raw_files(root: Path) -> list[Path]:
    return sorted((root / "results" / "raw").glob("*/*.jsonl.gz"))


def score_all(root: Path, manifest: dict) -> list[FileScore]:
    vecs = load_vectors(root)
    out = []
    for path in raw_files(root):
        meta, rows, complete = read_results(path)
        if not complete:
            raise ValueError(f"{path}: incomplete results file")
        fname = meta["vectors"]
        if meta["vectors_sha256"] != manifest["files"][fname]["sha256"]:
            raise ValueError(f"{path}: run against a different {fname}")
        vset = manifest["files"][fname]["set"]
        env = path.parent.name
        battery = "drift" if env.startswith("drift-") else "census"
        scored = [score_row(r, vecs[fname].get(r["id"]), meta["format"]) for r in rows]
        out.append(FileScore(env, battery, meta, vset, scored))
    return out


def lib_version(meta: dict) -> str:
    v = meta["versions"]
    lib = {
        "scipy": "scipy",
        "statsmodels": "statsmodels",
        "torch": "torch",
        "jax": "jax",
        "tfp": "tensorflow-probability",
    }[meta["adapter"]]
    s = f"{v.get(lib)}"
    if meta["adapter"] == "tfp":
        s += f" (TF {v.get('tensorflow')})"
    return s


def census_rows(files: list[FileScore]) -> dict[tuple, Counts]:
    """(env, format, device, set, function, api) -> Counts."""
    out: dict[tuple, Counts] = defaultdict(Counts)
    for f in files:
        m = f.meta
        for s in f.rows:
            out[(f.env, m["format"], m["device"], f.vset, s.function, s.api)].add(s)
    return dict(out)


def drift_steps(files: list[FileScore], chains: list[dict]) -> list[dict]:
    """Adjacent releases of each chain: fixes (wrong -> correct), regressions (correct ->
    wrong), values changed, per vector set; plus the changed rows."""
    by_env = defaultdict(dict)
    for f in files:
        if f.battery == "drift":
            for s in f.rows:
                by_env[f.env][(f.vset, s.id, s.api)] = s
    steps = []
    for c in chains:
        names = [f"drift-{c['lib']}-{v}" for v in c["versions"]]
        for a, b in zip(names, names[1:], strict=False):
            if a not in by_env or b not in by_env:
                continue
            A, B = by_env[a], by_env[b]
            common = sorted(set(A) & set(B))
            rec = {
                "lib": c["lib"],
                "from": a.split("-")[-1],
                "to": b.split("-")[-1],
                "common": len(common),
                "fix": 0,
                "regression": 0,
                "changed": 0,
                "wrong_before": 0,
                "wrong_after": 0,
                "rows": [],
            }
            for k in common:
                sa, sb = A[k], B[k]
                rec["wrong_before"] += sa.status == "wrong"
                rec["wrong_after"] += sb.status == "wrong"
                if sa.value != sb.value or sa.status != sb.status:
                    rec["changed"] += 1
                kind = ""
                if sa.status == "wrong" and sb.status == "correct":
                    kind = "fix"
                elif sa.status == "correct" and sb.status == "wrong":
                    kind = "regression"
                elif sa.status != sb.status and "error" in (sa.status, sb.status):
                    kind = f"{sa.status}->{sb.status}"
                if kind in ("fix", "regression"):
                    rec[kind] += 1
                if kind:
                    rec["rows"].append((kind, k[0], k[1], k[2], sa.value, sb.value))
            steps.append(rec)
    return steps


def gpu_pairs(files: list[FileScore]) -> list[dict]:
    """CUDA versus CPU for the same library version, format and set."""
    idx = {}
    for f in files:
        m = f.meta
        if f.battery == "census":
            # the CUDA build carries a local version (2.15.0+cu132): match on the release
            ver = lib_version(m).split("+")[0]
            idx[(m["adapter"], ver, m["format"], m["device"], f.vset)] = f
    out = []
    for (ad, ver, fmt, dev, vset), f in sorted(idx.items()):
        if dev != "cuda":
            continue
        cpu = idx.get((ad, ver, fmt, "cpu", vset))
        if cpu is None:
            continue
        C = {(s.id, s.api): s for s in cpu.rows}
        rec = {
            "adapter": ad,
            "version": ver,
            "format": fmt,
            "set": vset,
            "common": 0,
            "same_value": 0,
            "wrong_both": 0,
            "wrong_gpu_only": 0,
            "wrong_cpu_only": 0,
            "gpu_env": f.env,
            "cpu_env": cpu.env,
            "rows": [],
        }
        for g in f.rows:
            c = C.get((g.id, g.api))
            if c is None:
                continue
            rec["common"] += 1
            rec["same_value"] += g.value == c.value
            gw, cw = g.status == "wrong", c.status == "wrong"
            if gw and cw:
                rec["wrong_both"] += 1
            elif gw:
                rec["wrong_gpu_only"] += 1
                rec["rows"].append(("gpu-only", g.id, g.api, c.value, g.value))
            elif cw:
                rec["wrong_cpu_only"] += 1
                rec["rows"].append(("cpu-only", g.id, g.api, c.value, g.value))
        out.append(rec)
    return out
