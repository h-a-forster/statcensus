"""Generate the summaries under ``results/`` and the scoreboard (``results/scoreboard.md``).

Inputs: ``vectors/``, ``results/raw/`` (battery 1, 3 and the GPU runs), ``results/strd/``
(battery 2), ``results/upstream.json`` (outcomes snapshot from ``gh api``). Outputs are a
pure function of the inputs; CI regenerates them and runs ``git diff --exit-code results/``.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from statcensus.census import (
    SPOTLIGHT,
    Counts,
    census_rows,
    drift_steps,
    gpu_pairs,
    lib_version,
    score_all,
)
from statcensus.envs import ROOT, load_config
from statcensus.score import parse_value
from statcensus.stats import clopper_pearson
from statcensus.vectors import TABLE

LABEL = {
    "scipy": "SciPy",
    "statsmodels": "statsmodels",
    "torch": "PyTorch",
    "jax": "JAX",
    "tfp": "TFP",
}
FMT = {"binary64": "f64", "binary32": "f32"}


def _pct(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = clopper_pearson(k, n, 0.05)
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


def _merge(cs: list[Counts]) -> Counts:
    out = Counts()
    for c in cs:
        for k in ("scored", "correct", "wrong", "undecided", "error", "out_of_range", "dtype"):
            setattr(out, k, getattr(out, k) + getattr(c, k))
        if c.lre_min < out.lre_min:
            out.lre_min, out.worst_id = c.lre_min, c.worst_id
        out.ulps_max = max(out.ulps_max, c.ulps_max)
    return out


def generate(root: Path = ROOT) -> dict:
    manifest = json.loads((root / "vectors" / TABLE / "MANIFEST.json").read_text(encoding="utf-8"))
    cfg = load_config(root)
    files = score_all(root, manifest)
    cen = census_rows(files)
    res = root / "results"

    # census.csv: every (env, format, device, set, function, api)
    rows = []
    for (env, fmt, dev, vset, fn, api), c in sorted(cen.items()):
        rows.append(
            [
                env,
                fmt,
                dev,
                vset,
                fn,
                api,
                c.scored,
                c.correct,
                c.wrong,
                c.undecided,
                c.error,
                c.out_of_range,
                c.dtype,
                _lre(c.lre_min),
                f"{c.ulps_max:.3g}",
                c.worst_id,
            ]
        )
    _write_csv(
        res / "census.csv",
        [
            "env",
            "format",
            "device",
            "set",
            "function",
            "api",
            "scored",
            "correct",
            "wrong",
            "undecided",
            "error",
            "out_of_range",
            "dtype",
            "lre_min",
            "ulps_max",
            "worst_id",
        ],
        rows,
    )

    # wrong.csv: every certified-wrong evaluation (census battery)
    from statcensus.census import load_vectors

    vecs = load_vectors(root)
    wrong = []
    for f in files:
        if f.battery != "census":
            continue
        m = f.meta
        vfile = vecs[m["vectors"]]
        for s in f.rows:
            if s.status == "wrong":
                v = vfile[s.id]
                wrong.append(
                    [
                        f.env,
                        m["format"],
                        m["device"],
                        f.vset,
                        s.id,
                        s.api,
                        _dec(s.value),
                        v.lo,
                        v.hi,
                        _lre(s.lre_lo),
                        f"{s.ulps:.3g}",
                    ]
                )
    wrong.sort()
    _write_csv(
        res / "wrong.csv",
        ["env", "format", "device", "set", "id", "api", "value", "lo", "hi", "lre_lo", "ulps"],
        wrong,
    )

    # headline per (env, format, device), census battery only
    head: dict[tuple, dict] = {}
    by_run: dict[tuple, dict[str, list[Counts]]] = defaultdict(lambda: defaultdict(list))
    metas = {}
    for (env, fmt, dev, vset, _fn, _api), c in cen.items():
        by_run[(env, fmt, dev)][vset].append(c)
    for f in files:
        metas[(f.env, f.meta["format"], f.meta["device"])] = f.meta
    spot: dict[tuple, dict[str, float]] = defaultdict(dict)
    for f in files:
        for s in f.rows:
            for sid, label in SPOTLIGHT:
                if s.id == sid and s.status in ("correct", "wrong", "undecided"):
                    k = (f.env, f.meta["format"], f.meta["device"])
                    prev = spot[k].get(label, math.inf)
                    spot[k][label] = min(prev, 0.0 if math.isnan(s.lre_lo) else s.lre_lo)
    for key, sets in sorted(by_run.items()):
        env, fmt, dev = key
        if env.startswith("drift-"):
            continue
        meta = metas[key]
        merged = {vs: _merge(cs) for vs, cs in sets.items()}
        allc = _merge(list(merged.values()))
        head[key] = {
            "target": LABEL[meta["adapter"]],
            "version": lib_version(meta),
            "format": fmt,
            "device": dev,
            "evaluations": allc.scored + allc.error + allc.out_of_range + allc.dtype,
            "grid": merged.get("grid", Counts()),
            "random": merged.get("random", Counts()),
            "everyday": merged.get("everyday", Counts()),
            "beta": merged.get("beta", Counts()),
            "objects": merged.get("objects", Counts()),
            "errors": allc.error,
            "spot": spot.get(key, {}),
        }

    steps = drift_steps(files, cfg.get("chains", []))
    gpu = gpu_pairs(files)
    _write_csv(
        res / "drift.csv",
        [
            "lib",
            "from",
            "to",
            "common",
            "fix",
            "regression",
            "changed",
            "wrong_before",
            "wrong_after",
        ],
        [
            [
                s[k]
                for k in (
                    "lib",
                    "from",
                    "to",
                    "common",
                    "fix",
                    "regression",
                    "changed",
                    "wrong_before",
                    "wrong_after",
                )
            ]
            for s in steps
        ],
    )
    _write_csv(
        res / "drift-changes.csv",
        ["lib", "from", "to", "kind", "set", "id", "api", "value_before", "value_after"],
        sorted(
            [s["lib"], s["from"], s["to"], r[0], r[1], r[2], r[3], _dec(r[4]), _dec(r[5])]
            for s in steps
            for r in s["rows"]
        ),
    )
    _write_csv(
        res / "gpu.csv",
        [
            "adapter",
            "version",
            "format",
            "set",
            "common",
            "same_value",
            "wrong_both",
            "wrong_gpu_only",
            "wrong_cpu_only",
        ],
        [
            [
                g[k]
                for k in (
                    "adapter",
                    "version",
                    "format",
                    "set",
                    "common",
                    "same_value",
                    "wrong_both",
                    "wrong_gpu_only",
                    "wrong_cpu_only",
                )
            ]
            for g in gpu
        ],
    )
    _write_csv(
        res / "gpu-differences.csv",
        ["adapter", "version", "format", "set", "kind", "id", "api", "cpu_value", "gpu_value"],
        sorted(
            [
                g["adapter"],
                g["version"],
                g["format"],
                g["set"],
                r[0],
                r[1],
                r[2],
                _dec(r[3]),
                _dec(r[4]),
            ]
            for g in gpu
            for r in g["rows"]
        ),
    )

    from statcensus.strd import strd_summary
    from statcensus.upstream import upstream_table

    strd = strd_summary(root)
    upstream = upstream_table(root)
    summary = {
        "table": TABLE,
        "vectors": {
            k: {"set": v["set"], "format": v["format"], "rows": v["rows"], "points": v["points"]}
            for k, v in manifest["files"].items()
        },
        "headline": [_head_json(h) for h in head.values()],
        "drift": [{k: v for k, v in s.items() if k != "rows"} for s in steps],
        "gpu": [{k: v for k, v in g.items() if k != "rows"} for g in gpu],
        "strd": strd,
        "upstream": upstream,
        "wrong_total": len(wrong),
    }
    (res / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (res / "scoreboard.md").write_text(
        scoreboard(head, cen, steps, gpu, strd, upstream, manifest), encoding="utf-8", newline="\n"
    )
    return summary


def _counts_json(c: Counts) -> dict:
    return {
        "scored": c.scored,
        "wrong": c.wrong,
        "undecided": c.undecided,
        "error": c.error,
        "lre_min": None if not math.isfinite(c.lre_min) else round(c.lre_min, 2),
        "worst_id": c.worst_id,
    }


def _head_json(h: dict) -> dict:
    out = {k: v for k, v in h.items() if not isinstance(v, Counts)}
    for k in ("grid", "random", "everyday", "beta", "objects"):
        out[k] = _counts_json(h[k])
    return out


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


INTRO = (
    "Generated by `statcensus report` from `vectors/` and `results/`; do not edit. Table `"
    + TABLE
    + "`. A value is *wrong* only when it is certified wrong: farther from the Arb enclosure "
    "than relative 1e-12 (binary64) or 5.4e-4 (binary32, the same number of ulps), with an "
    "absolute floor at the smallest normal number for probabilities. LRE is the number of "
    "correct significant digits at the worst point of the enclosure."
)
HEADLINE_NOTE = (
    "Grid counts are exact on the declared grid. The random rate is under the log-uniform "
    "measure (heavy in the tails); the everyday rate is over conventional parameters and "
    "levels (`statcensus.sets.everyday_points`). Counts are evaluations: a point can be called "
    "through more than one API. Errors, out-of-range references and dtype mismatches are not "
    "in the denominators (`results/census.csv`)."
)


def _fr(c: Counts) -> str:
    return _frac(c.wrong, c.scored)


def scoreboard(head, cen, steps, gpu, strd, upstream, manifest) -> str:
    L = ["# statcensus scoreboard", "", INTRO, ""]
    L += ["## Headline (battery 1: certified tables)", ""]
    rows = []
    order = sorted(head.values(), key=lambda h: (h["target"].lower(), h["device"], h["format"]))
    for h in order:
        spot = h["spot"].get("Chi2(50).cdf(50)")
        rnd = h["random"]
        rows.append(
            [
                h["target"],
                h["version"],
                FMT[h["format"]],
                h["device"],
                _fr(h["grid"]),
                _pct(rnd.wrong, rnd.scored),
                _fr(h["everyday"]),
                _lre(h["everyday"].lre_min),
                "-" if spot is None else _lre(spot),
            ]
        )
    head_cols = [
        "Target",
        "Version",
        "Format",
        "Device",
        "Grid wrong",
        "Random wrong (95% CI)",
        "Everyday wrong",
        "Everyday worst LRE",
        "Chi2(50).cdf(50) LRE",
    ]
    L += _table(head_cols, rows) + ["", HEADLINE_NOTE, ""]

    L += ["## Where the wrong values are (battery 1, every API with one)", ""]
    per: dict = defaultdict(lambda: defaultdict(list))
    for (env, fmt, dev, vset, fn, api), c in cen.items():
        if not env.startswith("drift-"):
            per[(env, fmt, dev, fn, api)][vset].append(c)
    rows = []
    for (env, fmt, dev, fn, api), sets in sorted(per.items()):
        m = {vs: _merge(cs) for vs, cs in sets.items()}
        tot = _merge(list(m.values()))
        if tot.wrong:
            cells = [
                _fr(m.get(s, Counts())) for s in ("grid", "random", "everyday", "beta", "objects")
            ]
            rows.append([env, FMT[fmt], dev, fn, f"`{api}`", *cells, _lre(tot.lre_min)])
    L += _table(
        [
            "Env",
            "Format",
            "Device",
            "Function",
            "API",
            "Grid",
            "Random",
            "Everyday",
            "Beta",
            "Objects",
            "Worst LRE",
        ],
        rows,
    )
    L += ["", "Every wrong evaluation, with its value and enclosure: `results/wrong.csv`.", ""]

    L += ["## Battery 4: distribution objects (stub: Normal(loc, scale))", ""]
    rows = []
    for (env, fmt, dev, vset, fn, api), c in sorted(cen.items()):
        if vset == "objects" and not env.startswith("drift-") and c.scored + c.error:
            rows.append([env, FMT[fmt], dev, fn, f"`{api}`", _fr(c), c.error, _lre(c.lre_min)])
    L += _table(
        ["Env", "Format", "Device", "Function", "API", "Wrong", "Errors", "Worst LRE"], rows
    )
    L += [""]

    L += ["## Battery 3: version drift, scored against battery 1", ""]
    rows = [
        [
            s["lib"],
            f"{s['from']} -> {s['to']}",
            s["common"],
            s["fix"],
            s["regression"],
            s["changed"],
            f"{s['wrong_before']} -> {s['wrong_after']}",
        ]
        for s in steps
    ]
    L += _table(
        ["Library", "Step", "Evaluations", "Fixes", "Regressions", "Values changed", "Wrong"], rows
    )
    L += [
        "",
        "A fix is certified wrong before and certified correct after; a regression the "
        "reverse. Sets: grid and everyday, binary64, CPU. Rows: `results/drift-changes.csv`.",
        "",
    ]

    L += ["## GPU versus CPU (same release, same inputs)", ""]
    keys = ("common", "same_value", "wrong_both", "wrong_gpu_only", "wrong_cpu_only")
    rows = [
        [g["adapter"], g["version"], FMT[g["format"]], g["set"], *[g[k] for k in keys]] for g in gpu
    ]
    L += _table(
        [
            "Library",
            "Version",
            "Format",
            "Set",
            "Evaluations",
            "Bit-identical",
            "Wrong on both",
            "Wrong on GPU only",
            "Wrong on CPU only",
        ],
        rows,
    )
    L += [
        "",
        "A CPU-versus-GPU oracle cannot see the 'wrong on both' column; the certified "
        "one can. Rows: `results/gpu-differences.csv`.",
        "",
    ]

    L += ["## Battery 2: NIST StRD (univariate and linear regression)", ""]
    L += strd["markdown"] + [""]
    L += ["## Upstream outcomes", ""]
    L += upstream["markdown"] + [""]
    return "\n".join(L)
