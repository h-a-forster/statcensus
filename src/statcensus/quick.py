"""The quick battery: the newest release of each library on the grid and everyday sets,
compared verdict by verdict with the committed census run of the pinned release.

Run weekly by CI. Environments and results live under ``runs/quick/`` (not committed); the
report is ``runs/quick/report.md``. The exit status is 1 when any verdict changed, so a
scheduled run that finds a fix or a regression fails visibly.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

from statcensus.census import load_vectors
from statcensus.commands import finalize, raw_path
from statcensus.envs import ROOT, run_target
from statcensus.score import read_results, score_row
from statcensus.vectors import TABLE


def latest_version(package: str) -> str:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=30) as r:
        return json.load(r)["info"]["version"]


def _env(lib: dict, version: str, work: Path) -> Path:
    d = work / "envs" / f"{lib['lib']}-{version}"
    d.mkdir(parents=True, exist_ok=True)
    deps = ", ".join([f'"{lib["package"]}=={version}"', *[f'"{p}"' for p in lib.get("with", [])]])
    text = (
        f'[project]\nname = "statcensus-quick-{lib["lib"]}"\nversion = "0"\n'
        f'requires-python = "=={lib["python"]}.*"\ndependencies = [{deps}]\n\n'
        "[tool.uv]\npackage = false\n"
    )
    index = lib.get("index_linux") if sys.platform.startswith("linux") else None
    if index:
        text += (
            f'\n[[tool.uv.index]]\nname = "target"\nurl = "{index}"\nexplicit = true\n'
            f'\n[tool.uv.sources]\n{lib["package"]} = {{ index = "target" }}\n'
        )
    (d / "pyproject.toml").write_text(text, encoding="utf-8", newline="\n")
    subprocess.run(["uv", "sync", "--quiet", "--python", lib["python"]], cwd=d, check=True)
    return d / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _statuses(path: Path, vecs: dict) -> tuple[dict, dict]:
    meta, rows, complete = read_results(path)
    if not complete:
        raise ValueError(f"{path}: incomplete")
    v = vecs[meta["vectors"]]
    return meta, {(r["id"], r["api"]): score_row(r, v.get(r["id"]), meta["format"]) for r in rows}


def run_quick(only: list[str] | None = None, root: Path = ROOT) -> int:
    with (root / "configs" / "targets.toml").open("rb") as fh:
        cfg = tomllib.load(fh)["quick"]
    man = json.loads((root / "vectors" / TABLE / "MANIFEST.json").read_text(encoding="utf-8"))
    vecs = load_vectors(root)
    work = root / "runs" / "quick"
    changed_total = 0
    lines = ["# Quick battery", "", "| Library | Baseline | Newest | Evaluations | Fixes | "
             "Regressions | Other verdict changes |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    details = []
    for lib in cfg["libs"]:
        if only and lib["lib"] not in only:
            continue
        version = latest_version(lib["package"])
        py = _env(lib, version, work)
        counts = {"n": 0, "fix": 0, "regression": 0, "other": 0}
        for vset in cfg["sets"]:
            fname = f"{vset}-binary64.csv"
            out = work / "raw" / f"{lib['lib']}-{version}" / f"{vset}-binary64-cpu.jsonl.gz"
            if not out.exists():
                tmp = out.with_suffix("")
                run_target(py, lib["adapter"], root / "vectors" / TABLE / fname, tmp, "binary64",
                           "cpu", target=f"quick-{lib['lib']}-{version}",
                           vectors_sha256=man["files"][fname]["sha256"])  # fmt: skip
                finalize(tmp, out)
            base = raw_path(root, lib["baseline"], vset, "binary64", "cpu")
            _, old = _statuses(base, vecs)
            _, new = _statuses(out, vecs)
            for key in sorted(set(old) & set(new)):
                a, b = old[key].status, new[key].status
                counts["n"] += 1
                if a == b:
                    continue
                kind = {("wrong", "correct"): "fix", ("correct", "wrong"): "regression"}.get(
                    (a, b), "other"
                )
                counts[kind] += 1
                details.append(f"| {lib['lib']} {version} | {kind} | `{key[0]}` | `{key[1]}` | "
                               f"{a} -> {b} |")  # fmt: skip
        changed = counts["fix"] + counts["regression"] + counts["other"]
        changed_total += changed
        lines.append(f"| {lib['lib']} | {lib['baseline']} | {version} | {counts['n']} | "
                     f"{counts['fix']} | {counts['regression']} | {counts['other']} |")  # fmt: skip
    lines += ["", "| Release | Change | Point | API | Verdict |", "|---|---|---|---|---|", *details]
    work.mkdir(parents=True, exist_ok=True)
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[: 4 + len(cfg["libs"])]))
    print(f"{changed_total} verdict changes; details in runs/quick/report.md")
    return 1 if changed_total else 0
