"""Command line: ``statcensus <command>``. Run ``statcensus -h`` for the list."""

from __future__ import annotations

import argparse
import sys


def _build(a: argparse.Namespace) -> int:
    from statcensus.build import build_set
    from statcensus.sets import all_sets

    chosen = [
        (s, f)
        for s, f in all_sets(a.table)
        if (not a.set or s in a.set) and (not a.format or f in a.format)
    ]
    if not chosen:
        raise SystemExit("no vector set matches")
    incomplete = 0
    for name, fmt in chosen:
        out = build_set(name, fmt, table=a.table, workers=a.workers, max_minutes=a.max_minutes)
        incomplete += out["rows"] + out["not_enclosed"] < out["points"]
    return 1 if incomplete else 0


def _verify(a: argparse.Namespace) -> int:
    from statcensus.build import verify

    problems = verify()
    for p in problems:
        print(p)
    print("vectors verified" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    from statcensus.sets import FORMATS_ALL
    from statcensus.vectors import TABLE, TABLES

    ap = argparse.ArgumentParser(prog="statcensus")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build the certified vector files (resumable)")
    b.add_argument("--set", action="append", help="vector set (repeatable); default all")
    b.add_argument("--format", action="append", choices=FORMATS_ALL)
    b.add_argument("--table", default=TABLE, choices=sorted(TABLES))
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--max-minutes", type=float, default=None)
    b.set_defaults(fn=_build)

    v = sub.add_parser("verify", help="check vector files against MANIFEST.json")
    v.set_defaults(fn=_verify)

    from statcensus import commands

    commands.register(sub)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
