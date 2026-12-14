"""Battery 1 (certified tables), battery 3 (drift) and the GPU comparison: score every raw
results file and aggregate (docs/DESIGN.md 1 and 4).

The unit is an **evaluation**: one point through one API group. APIs of a run that return
the same result (bit-identical value, or the same error) at every point where both are
called form one group, labelled ``a = b`` (PyTorch's ``distributions.Chi2.cdf`` is
``special.gammainc``), so an alias is never counted twice. Rates over several functions or
API groups cluster on the point (docs/DESIGN.md 1).

Everything here is deterministic in the committed inputs (vectors and ``results/raw``), so
CI can regenerate the summaries and ``git diff --exit-code results/`` catches drift.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from statcensus.score import Scored, read_results, score_row
from statcensus.vectors import TABLE, Vector, read_vectors

#: Vector set -> battery (docs/DESIGN.md 1): 1 certified tables, 4 distribution objects,
#: 5 noncentral distributions and power calculators, 6 autodiff gradients. Battery 2 (StRD)
#: and battery 3 (drift, a run kind) have no sets of their own.
BATTERIES = {
    "grid": 1, "random": 1, "everyday": 1, "beta": 1, "objects": 4, "dists": 4,
    "noncentral": 5, "power": 5, "grad": 6,
}  # fmt: skip
#: Points shown by name in the scoreboard: (id, label).
SPOTLIGHT = (("chi2.cdf(df=50.0;x=50.0)", "Chi2(50).cdf(50)"),)
SCORED = ("correct", "wrong", "undecided")


@dataclass
class FileScore:
    env: str
    battery: str
    meta: dict
    vset: str
    rows: list[Scored]

    @property
    def run(self) -> tuple[str, str, str]:
        return (self.env, self.meta["format"], self.meta["device"])


@dataclass
class Counts:
    scored: int = 0
    correct: int = 0
    wrong: int = 0
    undecided: int = 0
    error: int = 0
    out_of_range: int = 0
    dtype: int = 0
    wrong_tight: int = 0  # certified wrong at the tight tier (relative 2^(2-p))
    wrong_warned: int = 0  # wrong values that came with a warning
    lre_min: float = math.inf
    ulps_max: float = 0.0
    worst_id: str = ""

    def add(self, s: Scored) -> None:
        if s.status in SCORED:
            self.scored += 1
            setattr(self, s.status, getattr(self, s.status) + 1)
            self.wrong_tight += s.tight == "wrong"
            self.wrong_warned += s.status == "wrong" and s.warned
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

    def merge(self, other: Counts) -> None:
        for k in (
            "scored", "correct", "wrong", "undecided", "error", "out_of_range", "dtype",
            "wrong_tight", "wrong_warned",
        ):  # fmt: skip
            setattr(self, k, getattr(self, k) + getattr(other, k))
        if other.lre_min < self.lre_min:
            self.lre_min, self.worst_id = other.lre_min, other.worst_id
        self.ulps_max = max(self.ulps_max, other.ulps_max)


def merged(cs) -> Counts:
    out = Counts()
    for c in cs:
        out.merge(c)
    return out


def load_vectors(root: Path, table: str = TABLE) -> dict[str, dict[str, Vector]]:
    out = {}
    for path in sorted((root / "vectors" / table).glob("*.csv")):
        out[path.name] = {v.id: v for v in read_vectors(path)}
    return out


def raw_files(root: Path) -> list[Path]:
    return sorted((root / "results" / "raw").glob("*/*.jsonl.gz"))


def score_all(root: Path, manifest: dict) -> list[FileScore]:
    vecs = load_vectors(root, manifest["table"])
    out = []
    for path in raw_files(root):
        meta, rows, complete = read_results(path)
        if not complete:
            raise ValueError(f"{path}: incomplete results file")
        fname = meta["vectors"]
        if (
            fname not in manifest["files"]
            or meta["vectors_sha256"] != manifest["files"][fname]["sha256"]
        ):
            raise ValueError(f"{path}: run against another {fname}; delete it and rerun")
        pairs = [(r["id"], r["api"]) for r in rows]
        if len(set(pairs)) != len(pairs):  # two writers, or a resume that re-ran calls
            raise ValueError(f"{path}: duplicate (id, api) rows; delete it and rerun")
        vset = manifest["files"][fname]["set"]
        env = path.parent.name
        battery = "drift" if env.startswith("drift-") else "census"
        scored = [score_row(r, vecs[fname].get(r["id"]), meta["format"]) for r in rows]
        out.append(FileScore(env, battery, meta, vset, scored))
    return out


#: adapter -> (label, the package whose version names the release)
LIBRARIES = {
    "scipy": ("SciPy", "scipy"),
    "statsmodels": ("statsmodels", "statsmodels"),
    "torch": ("PyTorch", "torch"),
    "jax": ("JAX", "jax"),
    "tfp": ("TFP", "tensorflow-probability"),
    "distributionsjl": ("Distributions.jl", "Distributions"),
}


def lib_version(meta: dict) -> str:
    v = meta["versions"]
    s = f"{v.get(LIBRARIES[meta['adapter']][1])}"
    if meta["adapter"] == "tfp":
        s += f" (TF {v.get('tensorflow')})"
    if meta["adapter"] == "distributionsjl":
        s += f" (Julia {v.get('julia')})"
    return s


# ------------------------------------------------------------------------ API groups


def _token(s: Scored) -> str:
    return s.value if s.status != "error" else "error:" + s.note


def alias_groups(files: list[FileScore]) -> dict[tuple, dict[tuple[str, str], str]]:
    """run -> {(function, api): group label}. Two APIs of one function are aliases when
    they return the same token at every point where both are called (across all sets of
    the run) and share at least one point."""
    tokens: dict[tuple, dict[tuple[str, str], dict[tuple[str, str], str]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for f in files:
        for s in f.rows:
            if s.function:
                tokens[f.run][(s.function, s.api)][(f.vset, s.id)] = _token(s)
    out = {}
    for run, by_api in tokens.items():
        fns: dict[str, list[str]] = defaultdict(list)
        for fn, api in by_api:
            fns[fn].append(api)
        label: dict[tuple[str, str], str] = {}
        for fn, apis in fns.items():
            apis.sort()
            parent = {a: a for a in apis}

            def find(a: str, parent: dict[str, str] = parent) -> str:
                while parent[a] != a:
                    a = parent[a]
                return a

            for i, a in enumerate(apis):
                ta = by_api[(fn, a)]
                for b in apis[i + 1 :]:
                    tb = by_api[(fn, b)]
                    common = ta.keys() & tb.keys()
                    if common and all(ta[k] == tb[k] for k in common):
                        parent[find(b)] = find(a)
            members: dict[str, list[str]] = defaultdict(list)
            for a in apis:
                members[find(a)].append(a)
            for group in members.values():
                name = " = ".join(sorted(group))
                for a in group:
                    label[(fn, a)] = name
        out[run] = label
    return out


def evaluations(f: FileScore, groups: dict[tuple[str, str], str]) -> list[Scored]:
    """The file's rows with aliases merged: one Scored per (point, API group), whose ``api``
    is the group label."""
    seen: set[tuple[str, str]] = set()
    out = []
    for s in f.rows:
        g = groups.get((s.function, s.api), s.api)
        if (s.id, g) in seen:
            continue
        seen.add((s.id, g))
        out.append(replace(s, api=g))
    return out


def all_evaluations(files: list[FileScore]) -> list[tuple[FileScore, list[Scored]]]:
    groups = alias_groups(files)
    return [(f, evaluations(f, groups.get(f.run, {}))) for f in files]


def census_rows(evals: list[tuple[FileScore, list[Scored]]]) -> dict[tuple, Counts]:
    """(env, format, device, set, function, API group) -> Counts."""
    out: dict[tuple, Counts] = defaultdict(Counts)
    for f, rows in evals:
        m = f.meta
        for s in rows:
            out[(f.env, m["format"], m["device"], f.vset, s.function, s.api)].add(s)
    return dict(out)


# ------------------------------------------------------------------------ battery 3


def _meet(ga: dict, gb: dict) -> dict[tuple[str, str], str]:
    """APIs grouped only where they are aliases in both runs."""
    pairs: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for (fn, api), a in ga.items():
        pairs[(fn, a, gb.get((fn, api), api))].append(api)
    out = {}
    for (fn, _, _), apis in pairs.items():
        name = " = ".join(sorted(apis))
        for api in apis:
            out[(fn, api)] = name
    return out


DRIFT_KINDS = (
    "fix", "regression", "into_error", "out_of_error", "into_undecided", "out_of_undecided",
    "worse", "better", "other",
)  # fmt: skip


def transition(sa: Scored, sb: Scored) -> str:
    """The kind of change between two releases at one evaluation ("" for none).

    fix / regression: certified wrong -> correct and back; into_error / out_of_error; into
    or out of undecided; worse / better: wrong in both and at least one digit (LRE) lost or
    gained; other: any other status change (dtype, out-of-range)."""
    a, b = sa.status, sb.status
    if a == b:
        if a == "wrong" and not (sa.tiny or sb.tiny):
            la = 0.0 if math.isnan(sa.lre_lo) else sa.lre_lo
            lb = 0.0 if math.isnan(sb.lre_lo) else sb.lre_lo
            if lb <= la - 1:
                return "worse"
            if lb >= la + 1:
                return "better"
        return ""
    if (a, b) == ("wrong", "correct"):
        return "fix"
    if (a, b) == ("correct", "wrong"):
        return "regression"
    if b == "error":
        return "into_error"
    if a == "error":
        return "out_of_error"
    if b == "undecided":
        return "into_undecided"
    if a == "undecided":
        return "out_of_undecided"
    return "other"


def drift_steps(files: list[FileScore], chains: list[dict]) -> list[dict]:
    """Adjacent releases of each chain, per evaluation (aliases merged where they are
    aliases in both releases): counts per kind of change, values changed, and the rows."""
    drift = [f for f in files if f.battery == "drift"]
    groups = alias_groups(drift)
    by_env: dict[str, list[FileScore]] = defaultdict(list)
    for f in drift:
        by_env[f.env].append(f)
    steps = []
    for c in chains:
        names = [f"drift-{c['lib']}-{v}" for v in c["versions"]]
        for a, b in zip(names, names[1:], strict=False):
            if a not in by_env or b not in by_env:
                continue
            ga = groups.get(by_env[a][0].run, {})
            gb = groups.get(by_env[b][0].run, {})
            g = _meet(ga, gb)
            A = {(f.vset, s.id, s.api): s for f in by_env[a] for s in evaluations(f, g)}
            B = {(f.vset, s.id, s.api): s for f in by_env[b] for s in evaluations(f, g)}
            common = sorted(set(A) & set(B))
            rec = {
                "lib": c["lib"],
                "from": a.split("-")[-1],
                "to": b.split("-")[-1],
                "common": len(common),
                "changed": 0,
                "wrong_before": 0,
                "wrong_after": 0,
                **dict.fromkeys(DRIFT_KINDS, 0),
                "rows": [],
            }
            for k in common:
                sa, sb = A[k], B[k]
                rec["wrong_before"] += sa.status == "wrong"
                rec["wrong_after"] += sb.status == "wrong"
                rec["changed"] += sa.value != sb.value or sa.status != sb.status
                kind = transition(sa, sb)
                if kind:
                    rec[kind] += 1
                    rec["rows"].append((kind, k[0], k[1], k[2], sa, sb))
            steps.append(rec)
    return steps


# ------------------------------------------------------------------------ GPU


def _lre(s: Scored) -> float:
    return 0.0 if math.isnan(s.lre_lo) else s.lre_lo


def gpu_pairs(files: list[FileScore]) -> list[dict]:
    """CUDA versus CPU for the same library version, format and set, per evaluation.

    Besides the verdicts it compares digits: the LRE of each device at each evaluation, and
    the evaluations where they differ by a digit or more. A verdict that differs while both
    devices lose about the same digits is a threshold effect, not a device bug."""
    groups = alias_groups([f for f in files if f.battery == "census"])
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
        g = _meet(groups.get(f.run, {}), groups.get(cpu.run, {}))
        C = {(s.id, s.api): s for s in evaluations(cpu, g)}
        rec = {
            "adapter": ad,
            "version": ver,
            "gpu_version": lib_version(f.meta),
            "device_name": f.meta.get("device_name", ""),
            "cuda_version": (f.meta.get("versions") or {}).get("cuda") or "",
            "platform": f.meta.get("platform", ""),
            "format": fmt,
            "set": vset,
            "common": 0,
            "same_value": 0,
            "wrong_both": 0,
            "wrong_gpu_only": 0,
            "wrong_cpu_only": 0,
            "error_both": 0,
            "error_gpu_only": 0,
            "error_cpu_only": 0,
            "tight_wrong_gpu_only": 0,
            "tight_wrong_cpu_only": 0,
            "lre_compared": 0,
            "gpu_better_1": 0,  # GPU LRE at least one digit higher
            "cpu_better_1": 0,
            "max_lre_gap": 0.0,
            "gpu_env": f.env,
            "cpu_env": cpu.env,
            "rows": [],
        }
        for gs in evaluations(f, g):
            c = C.get((gs.id, gs.api))
            if c is None:
                continue
            rec["common"] += 1
            ge, ce = gs.status == "error", c.status == "error"
            rec["error_both"] += ge and ce
            rec["error_gpu_only"] += ge and not ce
            rec["error_cpu_only"] += ce and not ge
            rec["same_value"] += not ge and not ce and bool(gs.value) and gs.value == c.value
            gw, cw = gs.status == "wrong", c.status == "wrong"
            rec["wrong_both"] += gw and cw
            rec["wrong_gpu_only"] += gw and not cw
            rec["wrong_cpu_only"] += cw and not gw
            rec["tight_wrong_gpu_only"] += gs.tight == "wrong" and c.tight != "wrong"
            rec["tight_wrong_cpu_only"] += c.tight == "wrong" and gs.tight != "wrong"
            both = gs.status in SCORED and c.status in SCORED and not (gs.tiny or c.tiny)
            gap = _lre(gs) - _lre(c) if both else 0.0
            if both:
                rec["lre_compared"] += 1
                rec["gpu_better_1"] += gap >= 1
                rec["cpu_better_1"] += gap <= -1
                rec["max_lre_gap"] = max(rec["max_lre_gap"], abs(gap))
            if gw != cw or abs(gap) >= 1:
                kind = "gpu-only" if gw and not cw else "cpu-only" if cw and not gw else "digits"
                rec["rows"].append((kind, gs.id, gs.api, c, gs, gap))
        out.append(rec)
    return out
