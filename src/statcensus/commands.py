"""CLI commands beyond build/verify: environments, runs, scoring, batteries, reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from statcensus.envs import ROOT
from statcensus.sets import set_formats


def raw_path(root: Path, env: str, vset: str, fmt: str, device: str) -> Path:
    """Finished results file (committed, gzip with a fixed header so it is reproducible)."""
    return root / "results" / "raw" / env / f"{vset}-{fmt}-{device}.jsonl.gz"


def finalize(work: Path, out: Path) -> None:
    import gzip

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(work.read_bytes())
    tmp.replace(out)
    work.unlink()


def _envs(a: argparse.Namespace) -> int:
    from statcensus import envs as E

    chosen = E.select(E.environments(E.load_config()), a.only)
    for env in chosen:
        if a.clean:
            E.clean_env(env)
        elif a.check:
            E.check_lock(env)
        else:
            print(f"{env.name}: lock and sync", flush=True)
            E.create_env(env, sync=not a.lock_only)
    return 0


def _run(a: argparse.Namespace) -> int:
    from statcensus import envs as E
    from statcensus.vectors import TABLE

    man = json.loads((ROOT / "vectors" / TABLE / "MANIFEST.json").read_text(encoding="utf-8"))
    chosen = E.select(E.environments(E.load_config()), a.only)
    if not a.gpu:
        chosen = [e for e in chosen if not e.gpu]
    for env in chosen:
        try:
            cmd = E.runner_command(env)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
        with E.env_lock(env.name):
            _run_env(env, cmd, man, a.set)
    return 0


def _run_env(env, cmd: list[str], man: dict, sets: list[str] | None) -> None:
    from statcensus import envs as E
    from statcensus.vectors import TABLE

    for run in env.runs:
        fmt, device = run.split("/")
        for vset in sets or env.sets:
            fname = f"{vset}-{fmt}.csv"
            if fmt not in set_formats(vset):
                continue  # the set has no vectors in this format
            if fname not in man["files"]:
                raise SystemExit(f"{fname} is not built: run `statcensus build --set {vset}`")
            vec = ROOT / "vectors" / TABLE / fname
            out = raw_path(ROOT, env.name, vset, fmt, device)
            if out.exists():
                continue
            work = ROOT / "runs" / "raw" / env.name / out.name.removesuffix(".gz")
            f = E.run_target(
                cmd,
                vec,
                work,
                fmt,
                device,
                target=env.name,
                vectors_sha256=man["files"][fname]["sha256"],
                timeout=env.call_timeout,
                runner=env.runner,
            )
            finalize(work, out)
            print(f"{env.name} {vset} {fmt} {device}: done {f}", flush=True)


def _strd(a: argparse.Namespace) -> int:
    from statcensus import envs as E
    from statcensus import strd

    if a.action == "prepare":
        print(f"{strd.prepare(ROOT)} datasets prepared")
        return 0
    tasks = ROOT / "runs" / "strd" / "tasks.json"
    if not tasks.exists():
        raise SystemExit("run `statcensus strd prepare` first")
    chosen = E.select(E.environments(E.load_config()), a.only)
    if not a.gpu:
        chosen = [e for e in chosen if not e.gpu]
    for env in chosen:
        if env.strd:
            with E.env_lock(env.name):
                _strd_env(env, tasks)
    return 0


def _strd_env(env, tasks: Path) -> None:
    from statcensus import envs as E

    for run in env.strd:
        fmt, device = run.split("/")
        out = ROOT / "results" / "strd" / "raw" / env.name / f"strd-{fmt}-{device}.jsonl.gz"
        if out.exists():
            continue
        work = ROOT / "runs" / "strd" / "raw" / env.name / out.name.removesuffix(".gz")
        try:
            cmd = E.runner_command(env)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
        f = E.run_target(
            cmd,
            None,
            work,
            fmt,
            device,
            target=env.name,
            vectors_sha256="",
            tasks=tasks,
            timeout=env.call_timeout,
            runner=env.runner,
        )
        finalize(work, out)
        print(f"{env.name} strd {fmt} {device}: done {f}", flush=True)
    return 0


def _report(a: argparse.Namespace) -> int:
    from statcensus.report import generate

    s = generate(ROOT)
    print(f"wrote results/summary.json and results/scoreboard.md ({s['wrong_total']} wrong rows)")
    return 0


def _upstream(a: argparse.Namespace) -> int:
    from statcensus import upstream

    if a.refresh:
        snap = upstream.refresh(ROOT)
        print(f"results/upstream.json: {len(snap['issues'])} issues, fetched {snap['fetched']}")
    for line in upstream.upstream_table(ROOT)["markdown"]:
        print(line)
    return 0


def _quick(a: argparse.Namespace) -> int:
    from statcensus.quick import run_quick

    return run_quick(a.only)


def register(sub) -> None:
    e = sub.add_parser("envs", help="create (lock + sync) target environments")
    e.add_argument("--only", action="append", help="substring of env names (repeatable)")
    e.add_argument("--check", action="store_true", help="uv lock --check in each env")
    e.add_argument("--clean", action="store_true", help="delete the envs' .venv folders")
    e.add_argument("--lock-only", action="store_true")
    e.set_defaults(fn=_envs)

    r = sub.add_parser("run", help="evaluate targets on the vectors (resumable)")
    r.add_argument("--only", action="append")
    r.add_argument("--set", action="append")
    r.add_argument("--gpu", action="store_true", help="include GPU envs (fail if no CUDA)")
    r.set_defaults(fn=_run)

    s = sub.add_parser("strd", help="battery 2: NIST StRD (prepare fetches from NIST)")
    s.add_argument("action", choices=("prepare", "run"))
    s.add_argument("--only", action="append")
    s.add_argument("--gpu", action="store_true")
    s.set_defaults(fn=_strd)

    p = sub.add_parser("report", help="regenerate results/ summaries and the scoreboard")
    p.set_defaults(fn=_report)

    u = sub.add_parser("upstream", help="print the outcomes table; --refresh reads gh api")
    u.add_argument("--refresh", action="store_true")
    u.set_defaults(fn=_upstream)

    q = sub.add_parser("quick", help="newest releases vs the committed baseline (exit 1 on change)")
    q.add_argument("--only", action="append", help="library (repeatable): scipy, torch, ...")
    q.set_defaults(fn=_quick)
