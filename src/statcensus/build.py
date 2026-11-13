"""Build the vector files, in parallel and resumably (docs/DESIGN.md section 3.3).

Each finished row is appended and fsynced to ``runs/build/<table>/<set>-<format>/rows.csv``
by the parent process; finished ids are skipped on rerun and a torn last line is dropped.
A proof that a quantile lies outside the search range (``RootOutOfRange``) is final and
goes to ``not_enclosed.jsonl``; any other failure goes to ``errors.jsonl`` and is retried on
the next run. Once every point has a row or a final entry, the vector file and its
manifest entry are written.
"""

from __future__ import annotations

import csv
import io
import json
import multiprocessing as mp
import os
import time
from importlib.metadata import version
from pathlib import Path

from statcensus.points import Point, parse_id
from statcensus.sets import set_points
from statcensus.vectors import (
    COLUMNS,
    TABLE,
    TABLES,
    Vector,
    _line,
    check_vector,
    file_sha256,
    make_vector,
    points_hash,
    write_vectors,
)

ROOT = Path(__file__).resolve().parents[2]


def _work(args: tuple[str, str, str]) -> tuple[str, str, str]:
    """Worker: (id, status, payload). status is row | out-of-range | error."""
    pid, fmt, table = args
    from statcensus.enclose import enclose_point
    from statcensus.enclose.arbutil import RootOutOfRange

    pt = parse_id(pid)
    t0 = time.monotonic()
    try:
        enc = enclose_point(pt, table)
        v = make_vector(pt, fmt, enc, table)
        return pid, "row", _line(v)
    except RootOutOfRange as exc:
        return pid, "out-of-range", str(exc)[:200]
    except Exception as exc:  # recorded, never dropped
        return (
            pid,
            "error",
            f"{type(exc).__name__}: {exc}"[:300] + f" ({time.monotonic() - t0:.1f}s)",
        )


def _read_rows(path: Path) -> dict[str, Vector]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):  # torn by a kill: drop and recompute
        lines = lines[:-1]
        path.write_text("".join(lines), encoding="utf-8", newline="")
    out = {}
    for d in csv.DictReader(io.StringIO(",".join(COLUMNS) + "\n" + "".join(lines))):
        d["prec_bits"] = int(d["prec_bits"])
        v = Vector(**d)
        check_vector(v)
        out[v.id] = v
    return out


def _read_jsonl(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            out[rec["id"]] = rec["reason"]
    return out


def build_set(
    name: str,
    fmt: str,
    *,
    table: str = TABLE,
    root: Path = ROOT,
    workers: int = max(1, (os.cpu_count() or 2) - 2),
    max_minutes: float | None = None,
    log=print,
) -> dict:
    points = set_points(name, fmt, table)
    work = root / "runs" / "build" / table / f"{name}-{fmt}"
    work.mkdir(parents=True, exist_ok=True)
    rows_path, final_path = work / "rows.csv", work / "not_enclosed.jsonl"
    errors_path = work / "errors.jsonl"
    rows = _read_rows(rows_path)
    final = _read_jsonl(final_path)
    errors_path.write_text("", encoding="utf-8")  # retried every run
    todo = [p.id for p in points if p.id not in rows and p.id not in final]
    log(f"{name}-{fmt}: {len(points)} points, {len(rows)} done, {len(todo)} to do")
    t0 = time.monotonic()
    stopped = False
    n_err = 0
    if todo:
        with (
            mp.get_context("spawn").Pool(workers) as pool,
            open(rows_path, "a", encoding="utf-8", newline="") as rh,
            open(final_path, "a", encoding="utf-8", newline="\n") as fh,
            open(errors_path, "a", encoding="utf-8", newline="\n") as eh,
        ):
            last = time.monotonic()
            for i, (pid, status, payload) in enumerate(
                pool.imap_unordered(_work, [(p, fmt, table) for p in todo], chunksize=1), 1
            ):
                if status == "row":
                    rh.write(payload)
                    rh.flush()
                    os.fsync(rh.fileno())
                elif status == "out-of-range":
                    fh.write(json.dumps({"id": pid, "reason": f"out-of-range: {payload}"}) + "\n")
                    fh.flush()
                else:
                    n_err += 1
                    eh.write(json.dumps({"id": pid, "reason": payload}) + "\n")
                    eh.flush()
                if time.monotonic() - last > 30:
                    last = time.monotonic()
                    msg = (
                        f"{name}-{fmt}: {i}/{len(todo)} {time.monotonic() - t0:.0f}s {n_err} errors"
                    )
                    log(msg)
                    with open(work / "progress.log", "a", encoding="utf-8") as ph:
                        ph.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")
                if max_minutes is not None and time.monotonic() - t0 > 60 * max_minutes:
                    stopped = True
                    pool.terminate()
                    break
    rows = _read_rows(rows_path)
    final = _read_jsonl(final_path)
    errors = _read_jsonl(errors_path)
    missing = [p.id for p in points if p.id not in rows and p.id not in final]
    out = {
        "set": name,
        "format": fmt,
        "points": len(points),
        "rows": len(rows),
        "not_enclosed": len(final),
        "errors": len(errors),
        "stopped": stopped,
        "seconds": round(time.monotonic() - t0, 1),
    }
    if missing:
        log(f"{name}-{fmt}: {len(missing)} points without a row; rerun to retry ({out})")
        return out
    path = root / "vectors" / table / f"{name}-{fmt}.csv"
    write_vectors(path, [rows[p.id] for p in points if p.id in rows])
    _manifest_update(root, table, name, fmt, points, path, final)
    log(f"{name}-{fmt}: wrote {path.name} ({out})")
    return out


def _manifest_update(
    root: Path,
    table: str,
    name: str,
    fmt: str,
    points: list[Point],
    path: Path,
    final: dict[str, str],
) -> None:
    mpath = root / "vectors" / table / "MANIFEST.json"
    man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    man.setdefault("table", table)
    man.setdefault("spec", "docs/VECTORS.md")
    man["tools"] = {"python-flint": version("python-flint"), "mpmath": version("mpmath")}
    files = man.setdefault("files", {})
    files[path.name] = {
        "set": name,
        "format": fmt,
        "points": len(points),
        "points_sha256": points_hash(points),
        "rows": len(points) - len(final),
        "sha256": file_sha256(path),
        "not_enclosed": dict(sorted(final.items())),
    }
    man["files"] = dict(sorted(files.items()))
    mpath.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")


def verify(root: Path = ROOT, tables: list[str] | None = None) -> list[str]:
    """Check every vector file of every table (or of ``tables``) against its manifest and
    its declared points. Returns the problems found (empty when all is well)."""
    problems: list[str] = []
    for table in tables or list(TABLES):
        mpath = root / "vectors" / table / "MANIFEST.json"
        if not mpath.exists():
            problems.append(f"{table}: no MANIFEST.json")
            continue
        problems += _verify_table(root, table, json.loads(mpath.read_text(encoding="utf-8")))
    return problems


def _verify_table(root: Path, table: str, man: dict) -> list[str]:
    problems: list[str] = []
    for fname, ent in man["files"].items():
        path = root / "vectors" / table / fname
        fname = f"{table}/{fname}"
        if file_sha256(path) != ent["sha256"]:
            problems.append(f"{fname}: file sha256 differs from MANIFEST")
        pts = set_points(ent["set"], ent["format"], table)
        if points_hash(pts) != ent["points_sha256"]:
            problems.append(f"{fname}: declared points changed (publish a new table version)")
        rows = {}
        for v in _iter_checked(path, problems):
            if v.table != table or v.format != ent["format"]:
                problems.append(f"{fname}: {v.id} has table {v.table}, format {v.format}")
            rows[v.id] = v
        for p in pts:
            if (p.id in rows) == (p.id in ent["not_enclosed"]):
                problems.append(f"{fname}: {p.id} needs exactly one row or not_enclosed entry")
        if len(rows) != ent["rows"]:
            problems.append(f"{fname}: {len(rows)} rows, MANIFEST says {ent['rows']}")
    return problems


def _iter_checked(path: Path, problems: list[str]):
    from statcensus.vectors import read_vectors

    for v in read_vectors(path):
        try:
            check_vector(v)
        except ValueError as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        yield v
