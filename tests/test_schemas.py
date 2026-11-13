"""The JSON schemas and the function registry under schemas/ describe the committed files."""

import csv
import gzip
import itertools
import json
from pathlib import Path

import jsonschema

from statcensus.vectors import TABLES, decode_args

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"


def _load(name: str) -> dict:
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))


def test_every_vector_row_matches_the_schema_and_the_registry():
    schema = jsonschema.Draft202012Validator(_load("vector-row.schema.json"))
    registry = _load("functions.json")
    fns, types = registry["functions"], registry["arg_types"]
    used: set[tuple[str, tuple[str, ...]]] = set()
    for table in TABLES:
        for path in sorted((ROOT / "vectors" / table).glob("*.csv")):
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    errors = list(schema.iter_errors(row))
                    assert not errors, (path.name, row["id"], errors[0].message)
                    args = decode_args(row["args"])
                    names = tuple(args)
                    assert row["function"] in fns, row["function"]
                    assert list(names) in fns[row["function"]]["args"], (row["id"], names)
                    for k, v in args.items():
                        want = {"float": float, "int": int, "string": str}[types[k]]
                        assert isinstance(v, want), (row["id"], k)
                    used.add((row["function"], names))
    declared = {(f, tuple(a)) for f, d in fns.items() for a in d["args"]}
    assert declared == used, "registry entries without rows: " + str(sorted(declared - used))


def test_results_files_match_the_schema():
    schema = jsonschema.Draft202012Validator(_load("results-line.schema.json"))
    raws = sorted((ROOT / "results").glob("**/raw/*/*.jsonl.gz"))
    assert raws
    for path in raws:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        assert json.loads(lines[-1]).keys() == {"end"}, path
        for ln in itertools.chain(lines[:300], lines[-300:]):
            errors = list(schema.iter_errors(json.loads(ln)))
            assert not errors, (path, ln, errors[0].message)
