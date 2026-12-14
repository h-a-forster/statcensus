"""Evaluate one target library at the points of a vector file and write a results file.

This file runs under each target's own pinned interpreter, never under statcensus: it
imports nothing from statcensus, only the standard library, the adapter given on the
command line and that adapter's target. Keep it Python 3.9 compatible.

usage: python -I runner.py --adapter ADAPTER.py --vectors FILE.csv --out FILE.jsonl
                            --format binary64|binary32 --device cpu|cuda [--target NAME]

Results-file contract (docs/VECTORS.md section 3), one JSON object per line:

    {"meta": {...}}                                     first line
    {"id": ..., "api": ..., "value": "0x1.8p+1", "dtype": "float64"}
    {"id": ..., "api": ..., "value": ..., "dtype": ..., "warnings": ["RuntimeWarning: ..."]}
    {"id": ..., "api": ..., "error": "ValueError: ..."}
    {"end": <rows>}                                     last line once complete

Values are C99 hex literals ("inf", "-inf", "nan" otherwise). Before each call the runner
prints "statcensus-call <n>" and writes the (id, api) pair to <out>.pending, so a parent
that kills a hung or crashed runner knows which call to record. Finished pairs are
skipped on rerun.
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import platform
import sys
import warnings

CONTRACT = 1
CALL_MARK = "statcensus-call "


def decode_args(args):
    out = {}
    for item in args.split(";") if args else []:
        k, _, v = item.partition("=")
        if v.startswith(("0x", "-0x")):
            out[k] = float.fromhex(v)
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def hexval(x):
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x.hex()


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("statcensus_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def versions(packages):
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for p in packages:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def done_pairs(path):
    """(id, api) pairs already in the file; a torn last line is dropped. Returns
    (pairs, complete)."""
    if not os.path.exists(path):
        return set(), False
    with open(path, "rb") as fh:
        data = fh.read()
    lines = data.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        lines = lines[:-1]
        with open(path, "wb") as fh:
            fh.write(b"".join(lines))
    pairs, complete = set(), False
    for ln in lines:
        rec = json.loads(ln)
        if "id" in rec:
            pairs.add((rec["id"], rec["api"]))
        if "end" in rec:
            complete = True
    return pairs, complete


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--vectors", default="")
    ap.add_argument("--tasks", default="", help="battery 2: StRD task file instead of vectors")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--format", required=True, choices=("binary64", "binary32", "binary16", "bfloat16")
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target", default="")
    ap.add_argument("--vectors-sha256", default="")
    a = ap.parse_args(argv)

    adapter = load_adapter(a.adapter)
    ctx = adapter.setup(a.format, a.device)  # must raise if the device or format is unusable
    pairs, complete = done_pairs(a.out)
    if complete:
        return 0
    if a.tasks:
        with open(a.tasks, encoding="utf-8") as th:
            tasks = json.load(th)["tasks"]
        calls = ((i, api, c) for t in tasks for i, api, c in adapter.strd_apis(t, ctx))
    else:
        with open(a.vectors, newline="", encoding="utf-8") as vh:
            rows = [r for r in csv.DictReader(vh) if r["format"] == a.format]
        calls = (
            (r["id"], api, c)
            for r in rows
            for api, c in adapter.apis(r["function"], decode_args(r["args"]), ctx)
        )
    fh = open(a.out, "a", encoding="utf-8", newline="\n")
    if os.path.getsize(a.out) == 0:
        vers = versions(adapter.PACKAGES)
        vers.update(ctx.get("versions", {}))
        meta = {
            "contract": CONTRACT,
            "target": a.target or adapter.NAME,
            "adapter": adapter.NAME,
            "versions": vers,
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
            "machine": platform.machine(),
            "format": a.format,
            "device": a.device,
            "device_name": ctx.get("device_name", ""),
            "vectors": os.path.basename(a.vectors or a.tasks),
            "vectors_sha256": a.vectors_sha256,
        }
        fh.write(json.dumps({"meta": meta}, sort_keys=True) + "\n")
        fh.flush()
    pending = a.out + ".pending"
    n = 0
    for pid, api, call in calls:
        if (pid, api) in pairs:
            continue
        with open(pending, "w", encoding="utf-8") as ph:
            json.dump({"id": pid, "api": api}, ph)
        print(CALL_MARK + str(n), flush=True)
        n += 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                value, dtype = call()
                rec = {"id": pid, "api": api, "value": hexval(value), "dtype": dtype}
            except Exception as exc:  # recorded as a row, never dropped
                msg = (type(exc).__name__ + ": " + str(exc))[:160]
                rec = {"id": pid, "api": api, "error": msg.replace("\n", " ")}
        warned = sorted(
            {(w.category.__name__ + ": " + str(w.message))[:160].replace("\n", " ") for w in caught}
        )
        if warned:
            rec["warnings"] = warned[:5]
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        pairs.add((pid, api))
    fh.write(json.dumps({"end": len(pairs)}) + "\n")
    fh.close()
    if os.path.exists(pending):
        os.remove(pending)
    return 0


if __name__ == "__main__":
    sys.exit(main())
