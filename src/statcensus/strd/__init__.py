"""Battery 2: the NIST Statistical Reference Datasets (univariate and linear regression),
through the same results-file contract as battery 1 (docs/DESIGN.md 6).

The StRD files are fetched from NIST and checked against ``data/manifest.json``; they are
never committed. ``prepare`` writes the runner's task file (``runs/strd/tasks.json``) and the
committed ``results/strd/reference.csv``: per certified quantity, the NIST string, its cap
and the representation ceilings (the LRE of the exact statistic of the data rounded to
binary64 and to binary32), from strdcheck's exact rational references. Scoring needs only
that file and the raw results, so CI never touches the network.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

SUITES = ("univariate", "linear")
#: Quantities a library function returns directly (lag-1 autocorrelation would be our own
#: formula, so it is not measured here).
QUANTITIES = {"univariate": ("mean", "sd")}


def datasets() -> list:
    from statcensus.strd.manifest import all_datasets

    return [d for d in all_datasets() if d.suite in SUITES]


def prepare(root: Path, opener=None) -> int:
    import json

    from statcensus.strd import exact, fetch
    from statcensus.strd.parse import load

    infos = datasets()
    fetch.fetch([d.name for d in infos], opener=opener or fetch.curl_opener)
    tasks, ref_rows = [], []
    for info in infos:
        ds = load(info.name)
        t = {"name": ds.name, "suite": ds.suite, "y": list(ds.raw["y"])}
        if ds.suite == "linear":
            spec = ds.linear_spec()
            t |= {
                "intercept": spec.intercept,
                "degree": spec.degree,
                "predictors": list(spec.predictors),
                "params": list(spec.param_names()),
                "x": {c: list(ds.raw[c]) for c in ds.columns if c != "y"},
            }
        tasks.append(t)
        ceil = exact.ceilings(ds)
        for name, cert in ds.certified.items():
            if ds.suite == "univariate" and name not in QUANTITIES["univariate"]:
                continue
            c = ceil.get(name)
            ref_rows.append(
                [
                    ds.name,
                    ds.suite,
                    info.difficulty,
                    name,
                    cert.text,
                    cert.cap,
                    f"{c.f64:.2f}" if c else "",
                    f"{c.f32:.2f}" if c else "",
                ]
            )
    work = root / "runs" / "strd"
    work.mkdir(parents=True, exist_ok=True)
    (work / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    out = root / "results" / "strd" / "reference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(
            [
                "dataset",
                "suite",
                "difficulty",
                "quantity",
                "certified",
                "cap",
                "ceiling_f64",
                "ceiling_f32",
            ]
        )
        w.writerows(ref_rows)
    return len(tasks)


def raw_files(root: Path) -> list[Path]:
    return sorted((root / "results" / "strd" / "raw").glob("*/*.jsonl.gz"))


def strd_summary(root: Path) -> dict:
    """Per (env, format, device, suite): quantities, worst LRE, shortfall below the
    representation ceiling. Rows go to results/strd/scores.csv."""
    from statcensus.lre import lre as lre_of
    from statcensus.score import parse_value, read_results

    ref_path = root / "results" / "strd" / "reference.csv"
    if not ref_path.exists():
        return {"rows": [], "markdown": ["Not run: `statcensus strd prepare` first."]}
    refs = {}
    with open(ref_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            refs[f"{r['dataset']}/{r['quantity']}"] = r
    scores = []
    agg: dict[tuple, dict] = defaultdict(
        lambda: {"n": 0, "fail": 0, "short3": 0, "lre_min": math.inf, "worst": "", "short_max": 0.0}
    )
    for path in raw_files(root):
        meta, rows, complete = read_results(path)
        if not complete:
            raise ValueError(f"{path}: incomplete")
        env, fmt, dev = path.parent.name, meta["format"], meta["device"]
        ckey = "ceiling_f64" if fmt == "binary64" else "ceiling_f32"
        for rec in rows:
            ref = refs.get(rec["id"])
            if ref is None:
                continue
            a = agg[(env, fmt, dev, ref["suite"], rec["api"])]
            a["n"] += 1
            if "error" in rec:
                a["fail"] += 1
                scores.append([env, fmt, dev, rec["api"], rec["id"], "", "error", ""])
                continue
            v = parse_value(rec["value"])
            lre = lre_of(v, float(ref["certified"].replace("D", "E")), cap=int(ref["cap"])).value
            ceiling = float(ref[ckey]) if ref[ckey] else math.nan
            if math.isnan(lre):
                a["fail"] += 1
                lre = 0.0
            short = max(0.0, ceiling - lre) if math.isfinite(ceiling) else 0.0
            a["short3"] += short > 3.0
            a["short_max"] = max(a["short_max"], short)
            if lre < a["lre_min"]:
                a["lre_min"], a["worst"] = lre, rec["id"]
            scores.append(
                [env, fmt, dev, rec["api"], rec["id"], repr(v), f"{lre:.2f}", f"{short:.2f}"]
            )
    scores.sort()
    with open(root / "results" / "strd" / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["env", "format", "device", "api", "id", "value", "lre", "shortfall"])
        w.writerows(scores)
    rows = []
    for (env, fmt, dev, suite, api), a in sorted(agg.items()):
        rows.append(
            {
                "env": env,
                "format": fmt,
                "device": dev,
                "suite": suite,
                "api": api,
                "quantities": a["n"],
                "failures": a["fail"],
                "below_ceiling_by_3": a["short3"],
                "max_shortfall": round(a["short_max"], 2),
                "worst_lre": None if not math.isfinite(a["lre_min"]) else round(a["lre_min"], 2),
                "worst": a["worst"],
            }
        )
    md = [
        "LRE against the NIST certified values (capped at their printed digits). The "
        "*shortfall* is how far the LRE falls below the representation ceiling: the LRE of "
        "the exact statistic of the data after rounding to the format, so only digits the "
        "library itself lost count. Not a claim of a bug: StRD tests numerical stability.",
        "",
        "| Env | Format | Device | Suite | API | Quantities | Failures | >3 digits below ceiling "
        "| Max shortfall | Worst LRE (where) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['env']} | {'f64' if r['format'] == 'binary64' else 'f32'} | {r['device']} "
            f"| {r['suite']} | `{r['api']}` | {r['quantities']} | {r['failures']} | "
            f"{r['below_ceiling_by_3']} | {r['max_shortfall']:.1f} | "
            + (f"{r['worst_lre']:.1f} ({r['worst']})" if r["worst_lre"] is not None else "-")
            + " |"
        )
    return {"rows": rows, "markdown": md}
