"""The quick battery: the newest release of each library on the grid and everyday sets,
compared evaluation by evaluation with the pinned release on the same platform.

Run weekly by CI. Environments, locks and results live under ``runs/quick/`` (not
committed); the report is ``runs/quick/report.md``, rewritten after every library.

- **Same platform.** The committed census runs were made on one platform (their raw meta
  names it). Where this machine's platform differs (CI runs Linux), the pinned release is
  run here first, from its env's pins, and becomes the baseline; a cross-platform
  comparison would report libm and compiler differences as fixes and regressions.
- **One week back.** Both environments are locked with ``exclude-newer``: the pinned one at
  the project's date, the newest one a week before today, and the newest release is the
  newest one published before that. The ``uv.lock`` files are kept with the report.
- **One failure is one row.** A library whose environment or run fails is reported as
  failed and the others still run.
- **Noise is not a change.** A verdict change where the value moved by at most
  ``MARGINAL_ULPS`` ulps sits on the tolerance boundary (LRE 11 to 12 exists); it is listed
  as marginal and does not fail the job.

Exit status: 1 when a library failed or an evaluation changed verdict beyond the margin.
"""

from __future__ import annotations

import json
import math
import platform
import re
import subprocess
import sys
import traceback
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path

from statcensus.census import FileScore, _meet, alias_groups, evaluations, transition
from statcensus.commands import finalize, raw_path
from statcensus.envs import ROOT, environments, load_config, python_command, run_target
from statcensus.score import parse_value, read_results, score_row, ulp
from statcensus.vectors import TABLE

#: A verdict change with a value move of at most this many ulps is marginal (noise).
MARGINAL_ULPS = 16
FORMAT = "binary64"


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def newest_release(package: str, cutoff: datetime, fetch=None) -> str:
    """The newest final release of ``package`` whose files were all published before
    ``cutoff`` (pre-releases, local versions and yanked releases are skipped)."""
    if fetch is None:
        import urllib.request

        def fetch(url: str) -> dict:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)

    data = fetch(f"https://pypi.org/pypi/{package}/json")
    best = None
    for ver, files in data["releases"].items():
        if not re.fullmatch(r"\d+(\.\d+)*", ver) or not files:
            continue
        if any(f.get("yanked") for f in files):
            continue
        times = [datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00"))
                 for f in files]  # fmt: skip
        if max(times) > cutoff:
            continue
        if best is None or _version_key(ver) > _version_key(best):
            best = ver
    if best is None:
        raise RuntimeError(f"{package}: no final release before {cutoff:%Y-%m-%d}")
    return best


def _env(name: str, lib: dict, pins: dict[str, str], extra: list[str], exclude_newer: str,
         work: Path) -> Path:  # fmt: skip
    """Write, lock and sync a quick environment; return its interpreter."""
    d = work / "envs" / name
    d.mkdir(parents=True, exist_ok=True)
    deps = ", ".join(
        [*(f'"{p}=={v}"' for p, v in sorted(pins.items())), *(f'"{p}"' for p in extra)]
    )
    slug = re.sub(r"[^a-z0-9-]", "-", name.lower())
    text = (
        f'[project]\nname = "statcensus-quick-{slug}"\nversion = "0"\n'
        f'requires-python = "=={lib["python"]}.*"\ndependencies = [{deps}]\n\n'
        f'[tool.uv]\npackage = false\nexclude-newer = "{exclude_newer}"\n'
    )
    index = lib.get("index_linux") if sys.platform.startswith("linux") else None
    if index:
        text += (
            f'\n[[tool.uv.index]]\nname = "target"\nurl = "{index}"\nexplicit = true\n'
            f'\n[tool.uv.sources]\n{lib["package"]} = {{ index = "target" }}\n'
        )
    (d / "pyproject.toml").write_text(text, encoding="utf-8", newline="\n")
    subprocess.run(["uv", "lock", "--quiet", "--python", lib["python"]], cwd=d, check=True)
    subprocess.run(
        ["uv", "sync", "--quiet", "--frozen", "--python", lib["python"]], cwd=d, check=True
    )
    return d / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _run(py: Path, lib: dict, name: str, vset: str, man: dict, root: Path, work: Path) -> Path:
    out = work / "raw" / name / f"{vset}-{FORMAT}-cpu.jsonl.gz"
    if not out.exists():
        fname = f"{vset}-{FORMAT}.csv"
        tmp = out.with_suffix("")
        run_target(python_command(py, lib["adapter"], root), root / "vectors" / TABLE / fname,
                   tmp, FORMAT, "cpu", target=f"quick-{name}",
                   vectors_sha256=man["files"][fname]["sha256"])  # fmt: skip
        finalize(tmp, out)
    return out


def _load(path: Path, vecs: dict, env: str, vset: str) -> FileScore:
    meta, rows, complete = read_results(path)
    if not complete:
        raise ValueError(f"{path}: incomplete")
    v = vecs[meta["vectors"]]
    return FileScore(env, "quick", meta, vset, [score_row(r, v.get(r["id"]), FORMAT) for r in rows])


def _moved_ulps(a: str, b: str) -> float:
    """Distance between two result values in ulps of the larger (inf if one is not finite
    and they differ)."""
    x, y = parse_value(a), parse_value(b)
    if not (math.isfinite(x) and math.isfinite(y)):
        return 0.0 if a == b else math.inf
    big = max(abs(Fraction(x)), abs(Fraction(y)))
    return float(abs(Fraction(x) - Fraction(y)) / ulp(big, FORMAT))


def compare(base: list[FileScore], new: list[FileScore]) -> dict:
    """Per-evaluation comparison (aliases merged where they are aliases in both runs)."""
    groups = alias_groups(base + new)
    g = _meet(groups.get(base[0].run, {}), groups.get(new[0].run, {}))
    A = {(f.vset, s.id, s.api): s for f in base for s in evaluations(f, g)}
    B = {(f.vset, s.id, s.api): s for f in new for s in evaluations(f, g)}
    out = {"n": 0, "marginal": 0, "rows": []}
    for k in sorted(set(A) & set(B)):
        a, b = A[k], B[k]
        out["n"] += 1
        kind = transition(a, b)
        if not kind or kind in ("worse", "better"):
            if kind:
                out["rows"].append((kind, k, a, b))
                out[kind] = out.get(kind, 0) + 1
            continue
        if a.value and b.value and _moved_ulps(a.value, b.value) <= MARGINAL_ULPS:
            out["marginal"] += 1
            out["rows"].append(("marginal " + kind, k, a, b))
            continue
        out[kind] = out.get(kind, 0) + 1
        out["rows"].append((kind, k, a, b))
    return out


def run_quick(only: list[str] | None = None, root: Path = ROOT, now: datetime | None = None,
              fetch=None) -> int:  # fmt: skip
    cfg = load_config(root)
    quick = cfg["quick"]
    man = json.loads((root / "vectors" / TABLE / "MANIFEST.json").read_text(encoding="utf-8"))
    from statcensus.census import load_vectors

    vecs = load_vectors(root, TABLE)
    work = root / "runs" / "quick"
    work.mkdir(parents=True, exist_ok=True)
    cutoff = (now or datetime.now(UTC)) - timedelta(days=7)
    here = platform.system()
    envs = {e.name: e for e in environments(cfg)}
    lines = [
        "# Quick battery",
        "",
        f"Platform {here}; newest releases published before {cutoff:%Y-%m-%d} (one week "
        f"back); binary64, sets {', '.join(quick['sets'])}. A change whose value moved by at "
        f"most {MARGINAL_ULPS} ulps is marginal (tolerance-boundary noise) and does not fail.",
        "",
        "| Library | Baseline | Baseline from | Newest | Evaluations | Fixes | Regressions | "
        "Other changes | Marginal | Status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    details: list[str] = []
    failing = 0

    def write() -> None:
        tail = ["", "| Release | Change | Set | Point | API | Before | After |",
                "|---|---|---|---|---|---|---|", *details]  # fmt: skip
        (work / "report.md").write_text("\n".join(lines + tail) + "\n", encoding="utf-8")

    for lib in quick["libs"]:
        if only and lib["lib"] not in only:
            continue
        base_env = envs[lib["baseline"]]
        try:
            version = newest_release(lib["package"], cutoff, fetch)
            committed = [raw_path(root, base_env.name, vs, FORMAT, "cpu") for vs in quick["sets"]]
            base_platform = read_results(committed[0])[0].get("platform", "").split("-")[0]
            if base_platform == here:
                source = "committed census run"
                base_paths = committed
            else:
                source = f"pinned release run here (census baseline is {base_platform})"
                name = f"{lib['lib']}-{base_env.name}-baseline"
                py = _env(name, lib, dict(base_env.pins), [], cfg["exclude_newer"], work)
                base_paths = [_run(py, lib, name, vs, man, root, work) for vs in quick["sets"]]
            name = f"{lib['lib']}-{version}"
            py = _env(name, lib, {lib["package"]: version}, lib.get("with", []),
                      f"{cutoff:%Y-%m-%dT%H:%M:%SZ}", work)  # fmt: skip
            new_paths = [_run(py, lib, name, vs, man, root, work) for vs in quick["sets"]]
            base = [_load(p, vecs, "base", vs) for p, vs in zip(base_paths, quick["sets"],
                                                                 strict=True)]  # fmt: skip
            new = [
                _load(p, vecs, "new", vs) for p, vs in zip(new_paths, quick["sets"], strict=True)
            ]
            c = compare(base, new)
            other = sum(c.get(k, 0) for k in ("into_error", "out_of_error", "into_undecided",
                                               "out_of_undecided", "other"))  # fmt: skip
            changed = c.get("fix", 0) + c.get("regression", 0) + other
            failing += changed > 0
            status = "changed" if changed else "same"
            lines.append(
                f"| {lib['lib']} | {base_env.name} | {source} | {version} | {c['n']} | "
                f"{c.get('fix', 0)} | {c.get('regression', 0)} | {other} | {c['marginal']} | "
                f"{status} |"
            )
            for kind, (vs, pid, api), a, b in c["rows"]:
                details.append(f"| {lib['lib']} {version} | {kind} | {vs} | `{pid}` | `{api}` | "
                               f"{a.status} {a.value} | {b.status} {b.value} |")  # fmt: skip
        except Exception as exc:  # one library's failure is one row, never the whole job
            failing += 1
            msg = f"{type(exc).__name__}: {exc}".replace("|", "/").replace("\n", " ")[:200]
            lines.append(f"| {lib['lib']} | {base_env.name} | - | - | - | - | - | - | - | "
                         f"failed: {msg} |")  # fmt: skip
            traceback.print_exc()
        write()
    write()
    print("\n".join(lines))
    print(f"{failing} libraries changed or failed; details in runs/quick/report.md")
    return 1 if failing else 0
