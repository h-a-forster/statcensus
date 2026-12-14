"""Generate the summaries under ``results/`` and the scoreboard (``results/scoreboard.md``).

Inputs: ``vectors/``, ``results/raw/`` (battery 1, 3 and the GPU runs), ``results/strd/``
(battery 2), ``results/upstream.json`` (outcomes snapshot from ``gh api``). Outputs are a
pure function of the inputs; CI regenerates them and runs ``git diff --exit-code results/``.

Estimands (docs/DESIGN.md 1): the primary table is per function and API group; libraries
are compared only on the functions every compared library covers, with intervals from a
bootstrap clustered on the point.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from statcensus.census import (
    BATTERIES,
    DRIFT_KINDS,
    LIBRARIES,
    SCORED,
    SPOTLIGHT,
    Counts,
    FileScore,
    all_evaluations,
    census_rows,
    drift_steps,
    gpu_pairs,
    lib_version,
    load_vectors,
    merged,
    score_all,
)
from statcensus.envs import ROOT, load_config
from statcensus.score import TOL, Scored, parse_value
from statcensus.stats import clopper_pearson, cluster_bootstrap
from statcensus.vectors import TABLE

LABEL = {k: v[0] for k, v in LIBRARIES.items()}
FMT = {"binary64": "f64", "binary32": "f32", "binary16": "f16", "bfloat16": "bf16"}
FORMAT_ORDER = tuple(FMT)
#: Sets of the battery 1 tables (with the battery 4 stub's column, as before battery 4 grew).
SETS = ("grid", "random", "everyday", "beta", "objects")
#: Battery sections of the scoreboard after battery 1: number -> title.
BATTERY_TITLES = {
    4: "distribution objects",
    5: "noncentral distributions and power calculators",
    6: "autodiff gradients",
}
BOOT = 2000
#: A run enters the cross-library comparison of its format when it covers at least this
#: many functions (statsmodels covers only Clopper-Pearson and is reported apart).
MIN_SHARED = 3


def _pct(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = clopper_pearson(k, n, 0.05)
    return f"{k}/{n} = {100 * k / n:.2f}% ({100 * lo:.2f} to {100 * hi:.2f})"


def _boot(rows: list[Scored]) -> tuple[int, int, float, float]:
    """(wrong, scored, lo, hi): a 95% percentile interval for the share of wrong
    evaluations, resampling points (an evaluation's cluster is its point)."""
    rows = [s for s in rows if s.status in SCORED]
    if not rows:
        return 0, 0, math.nan, math.nan
    vals = [1.0 if s.status == "wrong" else 0.0 for s in rows]
    _, lo, hi = cluster_bootstrap(vals, [s.id for s in rows], n_resamples=BOOT, seed=0)
    return int(sum(vals)), len(rows), lo, hi


def _boot_str(rows: list[Scored]) -> str:
    k, n, lo, hi = _boot(rows)
    if n == 0:
        return "-"
    if math.isnan(lo):
        return f"{k}/{n} = {100 * k / n:.2f}%"
    return f"{k}/{n} = {100 * k / n:.2f}% ({100 * lo:.2f} to {100 * hi:.2f})"


def _frac(k: int, n: int) -> str:
    return "-" if n == 0 else f"{k}/{n}"


def _lre(x: float) -> str:
    return "-" if not math.isfinite(x) else f"{x:.1f}"


def _dec(hexval: str) -> str:
    if not hexval:
        return ""
    return repr(parse_value(hexval))


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _tol_text() -> str:
    parts = []
    for f in FORMAT_ORDER:
        rel = TOL[f][0]
        parts.append(f"{f} {rel:.2g}")
    return ", ".join(parts)


# ------------------------------------------------------------------------------- runs


class Run:
    """One census run (env, format, device) and its evaluations by set."""

    def __init__(self, key: tuple[str, str, str], meta: dict) -> None:
        self.key, self.meta = key, meta
        self.by_set: dict[str, list[Scored]] = defaultdict(list)

    @property
    def env(self) -> str:
        return self.key[0]

    @property
    def format(self) -> str:
        return self.key[1]

    @property
    def device(self) -> str:
        return self.key[2]

    @property
    def label(self) -> str:
        return LABEL[self.meta["adapter"]]

    def covered(self, vset: str = "random") -> set[str]:
        return {s.function for s in self.by_set.get(vset, []) if s.status in SCORED}

    def rows(self, vset: str, functions: set[str] | None = None) -> list[Scored]:
        rs = self.by_set.get(vset, [])
        return rs if functions is None else [s for s in rs if s.function in functions]

    def sort_key(self) -> tuple:
        return (FORMAT_ORDER.index(self.format), self.label.lower(), self.device, self.env)


def _runs(evals: list[tuple[FileScore, list[Scored]]]) -> dict[tuple, Run]:
    runs: dict[tuple, Run] = {}
    for f, rows in evals:
        if f.battery != "census":
            continue
        r = runs.setdefault(f.run, Run(f.run, f.meta))
        r.by_set[f.vset].extend(rows)
    return runs


def shared_functions(runs: dict[tuple, Run]) -> dict[str, tuple[list[str], list[str]]]:
    """format -> (functions every compared run covers on the random set, runs left out
    because they cover fewer than MIN_SHARED functions)."""
    out = {}
    for fmt in FORMAT_ORDER:
        rs = [r for r in runs.values() if r.format == fmt]
        if not rs:
            continue
        inside = [r for r in rs if len(r.covered()) >= MIN_SHARED]
        common = set.intersection(*(r.covered() for r in inside)) if inside else set()
        out[fmt] = (sorted(common), sorted(r.env for r in rs if r not in inside))
    return out


def _spot(run: Run) -> float | None:
    best = None
    for vset in SETS:
        for s in run.rows(vset):
            for sid, _ in SPOTLIGHT:
                if s.id == sid and s.status in SCORED:
                    v = 0.0 if math.isnan(s.lre_lo) else s.lre_lo
                    best = v if best is None else min(best, v)
    return best


# --------------------------------------------------------------------------- generate


def generate(root: Path = ROOT) -> dict:
    manifest = json.loads((root / "vectors" / TABLE / "MANIFEST.json").read_text(encoding="utf-8"))
    cfg = load_config(root)
    files = score_all(root, manifest)
    evals = all_evaluations(files)
    cen = census_rows(evals)
    runs = _runs(evals)
    shared = shared_functions(runs)
    res = root / "results"
    vecs = load_vectors(root, TABLE)

    # census.csv: every (env, format, device, set, function, API group)
    _write_csv(
        res / "census.csv",
        [
            "env", "format", "device", "set", "function", "api", "scored", "correct", "wrong",
            "undecided", "error", "out_of_range", "dtype", "wrong_tight", "wrong_warned",
            "lre_min", "ulps_max", "worst_id",
        ],
        [
            [
                *k, c.scored, c.correct, c.wrong, c.undecided, c.error, c.out_of_range, c.dtype,
                c.wrong_tight, c.wrong_warned, _lre(c.lre_min), f"{c.ulps_max:.3g}", c.worst_id,
            ]
            for k, c in sorted(cen.items())
        ],
    )  # fmt: skip

    # wrong.csv: every certified-wrong evaluation (census battery)
    wrong = []
    for f, rows in evals:
        if f.battery != "census":
            continue
        vfile = vecs[f.meta["vectors"]]
        for s in rows:
            if s.status == "wrong":
                v = vfile[s.id]
                wrong.append(
                    [
                        *f.run, f.vset, s.id, s.api, _dec(s.value), v.lo, v.hi, _lre(s.lre_lo),
                        f"{s.ulps:.3g}", int(s.warned),
                    ]
                )  # fmt: skip
    wrong.sort()
    _write_csv(
        res / "wrong.csv",
        ["env", "format", "device", "set", "id", "api", "value", "lo", "hi", "lre_lo", "ulps",
         "warned"],
        wrong,
    )  # fmt: skip

    head = _headline(runs, shared)
    functions = _function_rows(runs)
    _write_csv(
        res / "functions.csv",
        ["target", "version", "env", "format", "device", "function", "api", "grid_wrong",
         "grid_scored", "random_wrong", "random_scored", "random_lo", "random_hi",
         "random_wrong_tight", "everyday_wrong", "everyday_scored", "beta_wrong", "beta_scored",
         "objects_wrong", "objects_scored", "errors", "lre_min"],
        [r["csv"] for r in functions],
    )  # fmt: skip

    steps = drift_steps(files, cfg.get("chains", []))
    gpu = gpu_pairs(files)
    drift_cols = ["lib", "from", "to", "common", *DRIFT_KINDS, "changed", "wrong_before",
                  "wrong_after"]  # fmt: skip
    _write_csv(res / "drift.csv", drift_cols, [[s[k] for k in drift_cols] for s in steps])
    _write_csv(
        res / "drift-changes.csv",
        ["lib", "from", "to", "kind", "set", "id", "api", "value_before", "value_after",
         "lre_before", "lre_after"],
        sorted(
            [s["lib"], s["from"], s["to"], kind, vset, pid, api, _dec(a.value), _dec(b.value),
             _lre(a.lre_lo), _lre(b.lre_lo)]
            for s in steps
            for kind, vset, pid, api, a, b in s["rows"]
        ),
    )  # fmt: skip
    gpu_cols = ["adapter", "version", "format", "set", "common", "same_value", "wrong_both",
                "wrong_gpu_only", "wrong_cpu_only", "tight_wrong_gpu_only",
                "tight_wrong_cpu_only", "lre_compared", "gpu_better_1", "cpu_better_1"]  # fmt: skip
    _write_csv(res / "gpu.csv", gpu_cols, [[g[k] for k in gpu_cols] for g in gpu])
    _write_csv(
        res / "gpu-differences.csv",
        ["adapter", "version", "format", "set", "kind", "id", "api", "cpu_value", "gpu_value",
         "cpu_lre", "gpu_lre", "lre_gap"],
        sorted(
            [g["adapter"], g["version"], g["format"], g["set"], kind, pid, api, _dec(c.value),
             _dec(gs.value), _lre(c.lre_lo), _lre(gs.lre_lo), f"{gap:+.1f}"]
            for g in gpu
            for kind, pid, api, c, gs, gap in g["rows"]
        ),
    )  # fmt: skip

    from statcensus.strd import strd_summary
    from statcensus.upstream import upstream_table

    strd = strd_summary(root)
    upstream = upstream_table(root)
    highlights = _highlights(runs, steps, gpu, files, vecs)
    summary = {
        "table": TABLE,
        "vectors": {
            k: {"set": v["set"], "format": v["format"], "rows": v["rows"], "points": v["points"]}
            for k, v in manifest["files"].items()
        },
        "shared_functions": {f: {"functions": a, "left_out": b} for f, (a, b) in shared.items()},
        "headline": [h["json"] for h in head],
        "drift": [{k: v for k, v in s.items() if k != "rows"} for s in steps],
        "gpu": [{k: v for k, v in g.items() if k != "rows"} for g in gpu],
        "strd": strd,
        # rows only: the snapshot date stays out of this file so that a refresh that
        # changes no outcome changes nothing here (CI's weekly outcomes job)
        "upstream": upstream["rows"],
        "highlights": highlights,
        "wrong_total": len(wrong),
    }
    (res / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    board = scoreboard(
        head, shared, functions, cen, steps, gpu, strd, upstream, highlights, _coverage(runs),
        _logtail_rows(runs),
    )  # fmt: skip
    (res / "scoreboard.md").write_text(board, encoding="utf-8", newline="\n")
    return summary


def _headline(runs: dict[tuple, Run], shared: dict) -> list[dict]:
    out = []
    for r in sorted(runs.values(), key=Run.sort_key):
        fns, left_out = shared.get(r.format, ([], []))
        if r.env in left_out:
            continue
        S = set(fns)
        grid = Counts()
        for s in r.rows("grid", S):
            grid.add(s)
        every = Counts()
        for s in r.rows("everyday", S):
            every.add(s)
        rnd = r.rows("random", S)
        k, n, lo, hi = _boot(rnd)
        tight = sum(s.tight == "wrong" for s in rnd if s.status in SCORED)
        spot = _spot(r)
        cells = [
            r.label,
            lib_version(r.meta),
            FMT[r.format],
            r.device,
            _frac(grid.wrong, grid.scored),
            _boot_str(rnd),
            _frac(tight, n),
            _frac(every.wrong, every.scored),
            _lre(every.lre_min),
            "-" if spot is None else _lre(spot),
        ]
        out.append(
            {
                "cells": cells,
                "json": {
                    "target": r.label,
                    "env": r.env,
                    "version": lib_version(r.meta),
                    "format": r.format,
                    "device": r.device,
                    "functions": fns,
                    "grid": [grid.wrong, grid.scored],
                    "random": [k, n, None if math.isnan(lo) else round(lo, 6),
                               None if math.isnan(hi) else round(hi, 6)],
                    "random_wrong_tight": tight,
                    "everyday": [every.wrong, every.scored],
                    "everyday_lre_min": None if not math.isfinite(every.lre_min)
                    else round(every.lre_min, 2),
                    "spotlight_lre": None if spot is None else round(spot, 2),
                },
            }
        )  # fmt: skip
    return out


def _coverage(runs: dict[tuple, Run]) -> list[list]:
    """Per run, over every set and function: what was scored and what failed to run."""
    rows = []
    for r in sorted(runs.values(), key=Run.sort_key):
        c = Counts()
        for rs in r.by_set.values():
            for s in rs:
                c.add(s)
        fns = {s.function for rs in r.by_set.values() for s in rs if s.status in SCORED}
        rows.append(
            [r.env, FMT[r.format], r.device, len(fns), c.scored, c.wrong, c.error, c.dtype,
             c.out_of_range]
        )  # fmt: skip
    return rows


def _function_rows(runs: dict[tuple, Run]) -> list[dict]:
    """The primary table: one row per (run, function, API group)."""
    cells: dict[tuple, dict[str, list[Scored]]] = defaultdict(lambda: defaultdict(list))
    for r in runs.values():
        for vset, rows in r.by_set.items():
            if vset not in SETS:
                continue
            for s in rows:
                cells[(r.key, s.function, s.api)][vset].append(s)
    out = []
    for (key, fn, api), sets in sorted(
        cells.items(), key=lambda kv: (runs[kv[0][0]].sort_key(), kv[0][1], kv[0][2])
    ):
        r = runs[key]
        c = {vs: Counts() for vs in SETS}
        for vs, rows in sets.items():
            for s in rows:
                c[vs].add(s)
        tot = merged(c.values())
        rnd = c["random"]
        lo = hi = ""
        if rnd.scored:
            a, b = clopper_pearson(rnd.wrong, rnd.scored, 0.05)
            lo, hi = f"{a:.6f}", f"{b:.6f}"
        out.append(
            {
                "run": r,
                "function": fn,
                "api": api,
                "counts": c,
                "total": tot,
                "csv": [
                    r.label, lib_version(r.meta), r.env, r.format, r.device, fn, api,
                    c["grid"].wrong, c["grid"].scored, rnd.wrong, rnd.scored, lo, hi,
                    rnd.wrong_tight, c["everyday"].wrong, c["everyday"].scored, c["beta"].wrong,
                    c["beta"].scored, c["objects"].wrong, c["objects"].scored, tot.error,
                    _lre(tot.lre_min),
                ],
            }
        )  # fmt: skip
    return out


# ------------------------------------------------------------------------- highlights


def _find(runs, adapter, fmt, device):
    for r in runs.values():
        if r.meta["adapter"] == adapter and r.format == fmt and r.device == device:
            return r
    return None


def _at(run: Run | None, pid: str, api_part: str) -> Scored | None:
    if run is None:
        return None
    for vset in SETS:
        for s in run.rows(vset):
            if s.id == pid and api_part in s.api and s.status in SCORED:
                return s
    return None


def _highlights(runs, steps, gpu, files, vecs) -> list[str]:
    """Sentences with numbers, generated so the README prose cannot drift from the data
    (tests/test_numbers.py)."""
    out: list[str] = []
    pid = SPOTLIGHT[0][0]
    cpu = _at(_find(runs, "torch", "binary64", "cpu"), pid, "special.gammainc")
    gpu_ = _at(_find(runs, "torch", "binary64", "cuda"), pid, "special.gammainc")
    if cpu and gpu_:
        line = (
            f"- PyTorch's double `special.gammainc` keeps {_lre(cpu.lre_lo)} digits at "
            f"`Chi2(50).cdf(50)` on the CPU and {_lre(gpu_.lre_lo)} on CUDA: the "
            "single-precision pi of pytorch#204127 is in the CPU path only"
        )
        vals = {
            s.value
            for f in files
            if f.battery == "drift" and f.meta["adapter"] == "torch"
            for s in f.rows
            if s.id == pid and s.api == "special.gammainc"
        }
        chain = sorted(
            {f.env.split("-")[-1] for f in files if f.env.startswith("drift-torch-")},
            key=lambda v: tuple(int(x) for x in v.split(".")),
        )
        if len(vals) == 1 and chain:
            line += f", and the CPU value has not changed from {chain[0]} to {chain[-1]}"
        out.append(line + ".")
    fixes = [s for s in steps if s["lib"] == "scipy" and s["fix"]]
    if fixes:
        parts = [f"{s['from']} -> {s['to']} fixed {s['fix']}" for s in fixes]
        sc = _find(runs, "scipy", "binary64", "cpu")
        fisf = Counts()
        if sc:
            for vset in SETS:
                for s in sc.rows(vset):
                    if s.function == "f.isf":
                        fisf.add(s)
        line = "- SciPy, grid and everyday sets: " + "; ".join(parts) + " evaluations"
        if fisf.scored:
            line += (
                f"; `stats.f.isf` is still wrong at {fisf.wrong} of {fisf.scored} evaluations "
                "(scipy#26692)"
            )
        out.append(line + ".")
    t32 = _find(runs, "torch", "binary32", "cpu")
    if t32:
        icdf = [s for s in t32.rows("random") if "Normal.icdf" in s.api and s.status in SCORED]
        ndtri = [s for s in t32.rows("random") if s.api == "special.ndtri" and s.status in SCORED]
        if icdf and ndtri:
            ninf = sum(s.value == "-inf" for s in icdf)
            out.append(
                "- PyTorch's `Normal.icdf` computes `erfinv(2p - 1)` (the defect listed on "
                "2026-11-09 in docs/origin.md, and in a 2020 PyTorch forum thread): in binary32 "
                f"on the CPU it is wrong at {sum(s.status == 'wrong' for s in icdf)} of "
                f"{len(icdf)} random points ({ninf} of them -inf), `special.ndtri` at "
                f"{sum(s.status == 'wrong' for s in ndtri)} of {len(ndtri)}."
            )
    tfp = _find(runs, "tfp", "binary64", "cpu")
    if tfp:
        sf = [s for s in tfp.rows("everyday") if "survival_function" in s.api]
        cdf = [s for s in tfp.rows("everyday") if s.api.endswith(".cdf") and s.status in SCORED]
        sf = [s for s in sf if s.status in SCORED]
        if sf and cdf:
            out.append(
                "- TFP's `survival_function` falls back to `1 - cdf` (tfp#2040): wrong at "
                f"{sum(s.status == 'wrong' for s in sf)} of {len(sf)} everyday binary64 "
                f"evaluations, against {sum(s.status == 'wrong' for s in cdf)} of {len(cdf)} for "
                "its `cdf`."
            )
    f32_flips = [
        row
        for g in gpu
        if g["format"] == "binary32" and BATTERIES[g["set"]] == 1
        for row in g["rows"]
        if row[0] in ("gpu-only", "cpu-only")
    ]
    if f32_flips:
        gap = max(abs(row[5]) for row in f32_flips)
        kind, rid, api, c, gs, _ = min(f32_flips, key=lambda row: (row[1], row[2]))
        tol = TOL["binary32"][0]
        note = ": a threshold effect, not a CUDA-only defect." if gap < 1.0 else "."
        out.append(
            f"- CPU and CUDA verdicts differ at {len(f32_flips)} binary32 evaluations of "
            f"PyTorch in battery 1, each within {gap:.1f} digits of LRE (for example `{rid}`: "
            f"{_lre(c.lre_lo)} digits on the CPU, {_lre(gs.lre_lo)} on CUDA). The binary32 "
            f"tolerance ({tol:.2g} relative, about {-math.log10(tol):.1f} digits) falls between "
            f"them{note}"
        )
    edge_n: dict[str, int] = defaultdict(int)
    edge_wrong: dict[tuple[str, str, str], int] = defaultdict(int)
    for f in files:
        if f.battery != "census" or f.meta["format"] != "binary64" or BATTERIES[f.vset] != 1:
            continue  # the quantiles table v1 left out: battery 1's sets
        vf = vecs[f.meta["vectors"]]
        for s in f.rows:
            v = vf.get(s.id)
            if v is None or v.function.split(".")[1] not in ("ppf", "isf"):
                continue
            side = next((sd for sd in EDGE_SIDES if f";{sd}" in v.method), None)
            if side and s.status in SCORED:
                lab = LABEL[f.meta["adapter"]]
                edge_n[lab] += 1
                if s.status == "wrong":
                    edge_wrong[lab, side, returned_kind(s.value)] += 1
    if edge_n:
        parts = []
        for lab in sorted(edge_n):
            wrong = sum(c for (lb, _, _), c in edge_wrong.items() if lb == lab)
            sides = []
            for sd in EDGE_SIDES:
                kinds = [
                    f"{edge_wrong[lab, sd, k]} {k}"
                    for k in RETURNED_KINDS
                    if edge_wrong.get((lab, sd, k))
                ]
                if kinds:
                    sides.append(f"{EDGE_SIDES[sd]}: " + ", ".join(kinds))
            parts.append(
                f"{lab} {wrong} of {edge_n[lab]}" + (f" ({'; '.join(sides)})" if sides else "")
            )
        out.append(
            "- Quantiles whose true value lies below 2^-1100 or beyond 2^1100 (table v1 left "
            "them out) are now scored in binary64; beyond 2^1100 only an infinity of the right "
            "sign is right, below 2^-1100 anything within DBL_MIN of zero. Wrong, by what was "
            "returned: " + "; ".join(parts) + "."
        )
    out += _battery4_highlights(runs)
    jl = _find(runs, "distributionsjl", "binary64", "cpu")
    if jl:
        by: dict[tuple[str, str], Counts] = defaultdict(Counts)
        for vset in SETS:
            for s in jl.rows(vset):
                by[(s.function, s.api)].add(s)
        worst = sorted(by.items(), key=lambda kv: (-kv[1].wrong, kv[0]))[:3]
        worst = [kv for kv in worst if kv[1].wrong]
        if worst:
            parts = [f"`{api}` {c.wrong} of {c.scored}" for (_, api), c in worst]
            out.append(
                f"- Distributions.jl {lib_version(jl.meta)} (all sets, binary64): most wrong "
                "values in " + ", ".join(parts) + "."
            )
    return out


def _battery4_highlights(runs: dict[tuple, Run]) -> list[str]:
    """The log-tail census in two sentences: binary64 log tails by library (and how many
    wrong values were 0 or an infinity, the signature of log(cdf) and log(sf)), and the
    lgamma cancellation rows of t.logpdf at large df."""
    out = []
    parts, named = [], []
    for r in sorted(runs.values(), key=Run.sort_key):
        if r.format != "binary64" or r.device != "cpu":
            continue
        ds = r.rows("dists")
        tails = [s for s in ds if s.function.split(".")[1] in ("logcdf", "logsf")]
        tails = [s for s in tails if s.status in SCORED]
        if tails:
            wrong = [s for s in tails if s.status == "wrong"]
            flat = sum(returned_kind(s.value) in ("zero", "infinite") for s in wrong)
            parts.append(f"{r.label} {len(wrong)} of {len(tails)} ({flat} of them 0 or -inf)")
        big = [s for s in ds if s.function == "t.logpdf" and s.status in SCORED
               and float(s.id.split("df=")[1].split(";")[0]) >= 1e8]  # fmt: skip
        if big:
            worst = min(big, key=lambda s: (_lre_or0(s), s.id))
            named.append(f"{r.label} {_lre(_lre_or0(worst))} (`{worst.api}`)")
    if parts:
        out.append(
            "- Log tails (`logcdf`, `logsf`, binary64, `dists` set): wrong at "
            + "; ".join(parts)
            + ". At every such point the true log is finite and nonzero; 0 and -inf are what the "
            "log of a probability rounded to 1 or 0 returns."
        )
    if named:
        out.append(
            "- `t.logpdf` at df 1e8 and 1e10, where `lgamma((df+1)/2) - lgamma(df/2)` cancels "
            "if computed as written, worst digits in binary64: " + "; ".join(named) + "."
        )
    t_cpu = _find(runs, "torch", "binary64", "cpu")
    t_gpu = _find(runs, "torch", "binary64", "cuda")
    if t_cpu and t_gpu:
        c_gam = [
            s
            for s in t_cpu.rows("dists")
            if s.function in ("gamma.cdf", "gamma.sf") and s.status in SCORED
        ]
        g_gam = [
            s
            for s in t_gpu.rows("dists")
            if s.function in ("gamma.cdf", "gamma.sf") and s.status in SCORED
        ]
        if c_gam and g_gam:
            cw = sum(s.status == "wrong" for s in c_gam)
            gw = sum(s.status == "wrong" for s in g_gam)
            if cw != gw:
                out.append(
                    "- On the `dists` set in binary64, PyTorch's `gamma.cdf` and `gamma.sf` "
                    f"are wrong at {cw} of {len(c_gam)} evaluations on the CPU against {gw} of "
                    f"{len(g_gam)} on CUDA (the same CPU-only `gammainc` defect, pytorch#204127)."
                )
    return out


def _lre_or0(s: Scored) -> float:
    return 0.0 if math.isnan(s.lre_lo) else s.lre_lo


#: What a wrong value was, in the order the highlights list them.
RETURNED_KINDS = ("nan", "infinite", "zero", "finite")
#: Vector method tags of the quantile rows table v1 left out, and how the highlights name them.
EDGE_SIDES = {"beyond-2^1100": "beyond 2^1100", "below-2^-1100": "below 2^-1100"}


def returned_kind(value: str) -> str:
    """The kind of a returned value: nan, infinite, zero or finite (nonzero)."""
    v = parse_value(value)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "infinite"
    return "zero" if v == 0 else "finite"


# ------------------------------------------------------------------------- scoreboard


#: Battery 4 summary columns: function name suffixes per group.
LOGTAIL_GROUPS = (
    ("Log tails", ("logcdf", "logsf")),
    ("Log densities and pmfs", ("logpdf", "logpmf")),
    ("Other", ("cdf", "sf", "ppf", "isf")),
)


def _logtail_rows(runs: dict[tuple, Run]) -> list[list]:
    """The log-tail census: per run, wrong / scored and the worst LRE on the `dists` set,
    by group of functions (log tails; log densities and pmfs; the rest)."""
    rows = []
    for r in sorted(runs.values(), key=Run.sort_key):
        ds = r.rows("dists")
        if not ds:
            continue
        cells = [r.label, lib_version(r.meta), FMT[r.format], r.device]
        err = 0
        for _, suffixes in LOGTAIL_GROUPS:
            c = Counts()
            for s in ds:
                if s.function.split(".")[1] in suffixes:
                    c.add(s)
            err += c.error
            cells += [_frac(c.wrong, c.scored), _lre(c.lre_min) if c.scored else "-"]
        rows.append([*cells, err])
    return rows


def _battery_section(
    n: int, title: str, cen: dict[tuple, Counts], summary: list[list]
) -> list[str]:
    """Battery ``n``: one row per (run, function, API group) over the battery's sets,
    after an optional summary table (battery 4: the log-tail census)."""
    sets = [vs for vs, b in BATTERIES.items() if b == n]
    by: dict[tuple, Counts] = defaultdict(Counts)
    for (env, fmt, dev, vset, fn, api), c in cen.items():
        if vset in sets and not env.startswith("drift-") and c.scored + c.error:
            by[(env, fmt, dev, fn, api)].merge(c)
    L = [f"## Battery {n}: {title}", ""]
    if summary:
        cols = ["Target", "Version", "Format", "Device"]
        for name, _ in LOGTAIL_GROUPS:
            cols += [f"{name} wrong", f"{name} worst LRE"]
        L += _table([*cols, "Errors"], summary) + ["", LOGTAIL_NOTE, ""]
    if not by:
        names = ", ".join(f"`{s}`" for s in sets)
        return L + [f"{'Set' if len(sets) == 1 else 'Sets'} {names}: no runs yet.", ""]
    rows = [
        [env, FMT[fmt], dev, fn, f"`{api}`", _frac(c.wrong, c.scored), c.error, _lre(c.lre_min)]
        for (env, fmt, dev, fn, api), c in sorted(by.items())
    ]
    cols = ["Env", "Format", "Device", "Function", "API", "Wrong", "Errors", "Worst LRE"]
    return L + _table(cols, rows) + [""]


INTRO = (
    "Generated by `statcensus report` from `vectors/` and `results/`; do not edit. Table `"
    + TABLE
    + "`. A value is *wrong* only when it is certified wrong: farther from the Arb enclosure "
    "than the format's relative tolerance ("
    + _tol_text()
    + "), with an absolute floor at the smallest normal number for probabilities and for "
    "references below the normal range. binary32 keeps binary64's number of ulps (about 3.3 "
    "digits); binary16 and bfloat16 allow 8 to 16 ulps. The tight tier is relative 2^(2-p) "
    "(2 to 4 ulps) in every format. LRE is the number of correct significant digits at the "
    "worst point of the enclosure."
)
UNIT_NOTE = (
    "The unit is an evaluation: one point through one API group, where APIs that return the "
    "same result at every point (an alias such as `distributions.Chi2.cdf = special.gammainc`) "
    "form one group. Libraries cover different functions, so they are compared only on the "
    "functions every compared run covers (listed under the table); intervals are 95% "
    "percentile bootstrap intervals that resample points, because the API groups of one "
    "point are not independent. Errors, out-of-range references and dtype mismatches are not "
    "in the denominators (`results/census.csv`). Per function and API: "
    "`results/functions.csv` and the table below."
)


LOGTAIL_NOTE = (
    "The `dists` set: log tails (`logcdf`, `logsf`) and log densities at battery 1's "
    "parameters, deep tails included, where the reference is the log of the Arb ball itself "
    "(a real number with relative digits even where the probability underflows every "
    "format); gamma, exponential, Cauchy and Laplace objects; binomial and Poisson log pmfs. "
    "Libraries cover different functions, so a row is not a ranking. Per function and API: "
    "the battery 4 table of `results/scoreboard.md` and `results/census.csv` (set `dists`)."
)


def scoreboard(
    head, shared, functions, cen, steps, gpu, strd, upstream, highlights, cover, logtail
) -> str:
    L = ["# statcensus scoreboard", "", INTRO, ""]
    L += ["## Headline: libraries on their shared functions (battery 1)", ""]
    cols = ["Target", "Version", "Format", "Device", "Grid wrong", "Random wrong (95% CI)",
            "Random wrong, tight tier", "Everyday wrong", "Everyday worst LRE",
            "Chi2(50).cdf(50) LRE"]  # fmt: skip
    L += _table(cols, [h["cells"] for h in head]) + ["", UNIT_NOTE, ""]
    for fmt, (fns, left) in shared.items():
        line = f"- {FMT[fmt]}: shared functions " + (
            ", ".join(f"`{f}`" for f in fns) if fns else "none"
        )
        if left:
            line += "; left out (fewer than 3 functions): " + ", ".join(f"`{e}`" for e in left)
        L.append(line)
    L += [""]
    if highlights:
        L += ["## What stands out", "", *highlights, ""]

    L += ["## Runs: every set and function (not comparable across libraries)", ""]
    L += _table(
        ["Env", "Format", "Device", "Functions", "Evaluations", "Wrong", "Errors", "Dtype",
         "Out of range"],
        cover,
    )  # fmt: skip
    L += [
        "",
        "Errors are calls that raised (for example no binary16 kernel); they are findings "
        "about coverage and are not in any denominator.",
        "",
    ]
    L += ["## Per function and API (battery 1; rows with a wrong value)", ""]
    rows = []
    for fr in functions:
        if not fr["total"].wrong:
            continue
        r, c = fr["run"], fr["counts"]
        rows.append(
            [r.env, FMT[r.format], r.device, fr["function"], f"`{fr['api']}`",
             _frac(c["grid"].wrong, c["grid"].scored), _pct(c["random"].wrong, c["random"].scored),
             _frac(c["random"].wrong_tight, c["random"].scored),
             _frac(c["everyday"].wrong, c["everyday"].scored),
             _frac(c["beta"].wrong, c["beta"].scored),
             _frac(c["objects"].wrong, c["objects"].scored), _lre(fr["total"].lre_min)]
        )  # fmt: skip
    L += _table(
        ["Env", "Format", "Device", "Function", "API", "Grid", "Random (95% CI)",
         "Random, tight", "Everyday", "Beta", "Objects", "Worst LRE"],
        rows,
    )  # fmt: skip
    L += [
        "",
        "One evaluation per point in each cell, so the random interval is Clopper-Pearson. "
        "Every row, including those with no wrong value: `results/functions.csv`; every wrong "
        "evaluation with its value and enclosure: `results/wrong.csv`.",
        "",
    ]

    for n, title in BATTERY_TITLES.items():
        L += _battery_section(n, title, cen, logtail if n == 4 else [])

    L += ["## Battery 3: version drift, scored against battery 1", ""]
    rows = [
        [s["lib"], f"{s['from']} -> {s['to']}", s["common"], s["fix"], s["regression"],
         s["into_error"], s["out_of_error"], s["into_undecided"] + s["out_of_undecided"],
         s["worse"], s["better"], s["changed"], f"{s['wrong_before']} -> {s['wrong_after']}"]
        for s in steps
    ]  # fmt: skip
    L += _table(
        ["Library", "Step", "Evaluations", "Fixes", "Regressions", "Into error", "Out of error",
         "Undecided in/out", "Wrong, a digit worse", "Wrong, a digit better", "Values changed",
         "Wrong"],
        rows,
    )  # fmt: skip
    L += [
        "",
        "A fix is certified wrong before and certified correct after; a regression the "
        "reverse. 'A digit worse/better': wrong in both releases, LRE down/up by one or more. "
        "Aliased APIs count once. Sets: grid and everyday, binary64, CPU. Rows: "
        "`results/drift-changes.csv`.",
        "",
    ]

    L += ["## GPU versus CPU (same release, same inputs)", ""]
    seen_hw: set[tuple[str, str, str, str]] = set()
    hw_lines: list[str] = []
    for g in gpu:
        hw_key = (g["adapter"], g["gpu_version"], g["device_name"], g["platform"])
        if hw_key in seen_hw or not g["device_name"]:
            continue
        seen_hw.add(hw_key)
        cuda_vers = sorted(
            {x["cuda_version"] for x in gpu if x["gpu_env"] == g["gpu_env"] and x["cuda_version"]}
        )
        cuda_tag = f", CUDA {cuda_vers[-1]}" if cuda_vers else ""
        hw_lines.append(
            f"GPU runs: {LABEL[g['adapter']]} {g['gpu_version']} on {g['device_name']}"
            f"{cuda_tag} ({g['platform']})."
        )
    if hw_lines:
        L += hw_lines + [""]
    keys = ("common", "same_value", "wrong_both", "wrong_gpu_only", "wrong_cpu_only",
            "tight_wrong_gpu_only", "tight_wrong_cpu_only", "gpu_better_1",
            "cpu_better_1")  # fmt: skip
    rows = [
        [g["adapter"], g["version"], FMT[g["format"]], g["set"], *[g[k] for k in keys],
         f"{g['max_lre_gap']:.1f}"]
        for g in gpu
    ]  # fmt: skip
    L += _table(
        ["Library", "Version", "Format", "Set", "Evaluations", "Bit-identical", "Wrong on both",
         "Wrong on GPU only", "Wrong on CPU only", "Tight: GPU only", "Tight: CPU only",
         "GPU a digit better", "CPU a digit better", "Largest LRE gap"],
        rows,
    )  # fmt: skip
    L += [
        "",
        "Verdicts can differ between devices that lose the same number of digits when the "
        "tolerance falls between their errors; the LRE columns compare digits directly. A "
        "CPU-versus-GPU oracle cannot see the 'wrong on both' column; the certified one can. "
        "Rows (every verdict difference and every LRE gap of a digit or more): "
        "`results/gpu-differences.csv`.",
        "",
    ]

    L += ["## Battery 2: NIST StRD (univariate and linear regression)", ""]
    L += strd["markdown"] + [""]
    L += ["## Upstream outcomes", ""]
    L += upstream["markdown"] + [""]
    return "\n".join(L)
