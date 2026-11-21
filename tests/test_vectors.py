import csv
import dataclasses
import math
import random
import struct
from fractions import Fraction
from pathlib import Path

import pytest

from statcensus.build import verify
from statcensus.enclose import enclose_point
from statcensus.points import parse_id
from statcensus.sets import f32_point, set_points
from statcensus.vectors import (
    TABLE,
    check_vector,
    decode_args,
    hexfloat,
    make_vector,
    read_vectors,
    round_to_format,
)

ROOT = Path(__file__).resolve().parents[1]
VEC = ROOT / "vectors" / TABLE
V1 = ROOT / "vectors" / "statcensus-v1"


def test_hexfloat_round_trips_and_is_c99():
    rng = random.Random(1)
    for _ in range(2000):
        x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(x):
            assert float.fromhex(hexfloat(x)) == x
    assert hexfloat(50.0) == "0x1.9p+5"
    assert hexfloat(0.0) == "0x0p+0"


def test_round_to_format_matches_hardware_rounding():
    rng = random.Random(2)
    for _ in range(3000):
        q = Fraction(rng.getrandbits(80) + 1, rng.getrandbits(70) + 1) * Fraction(2) ** rng.randint(
            -160, 160
        )
        assert round_to_format(q, "binary64") == Fraction(float(q))
        try:
            f = struct.unpack("<f", struct.pack("<f", float(q)))[0]
        except OverflowError:
            f = math.inf
        r = round_to_format(q, "binary32")
        # binary32 via an intermediate double can double-round; allow that only at a tie.
        if r is None:
            assert f == math.inf or abs(q) > Fraction(2) ** 127
        elif Fraction(f) != r:
            assert abs(Fraction(f) - r) <= Fraction(2) ** -149 or Fraction(f) / r - 1 < Fraction(
                1, 2**23
            )


def test_subnormal_rounding():
    tiny = Fraction(3, 2) * Fraction(2) ** -1074
    assert round_to_format(tiny, "binary64") == Fraction(2) ** -1073  # tie to even
    assert round_to_format(Fraction(2) ** -1076, "binary64") == 0


def test_vector_row_is_self_checking():
    pt = parse_id("chi2.cdf(df=50.0;x=50.0)")
    v = make_vector(pt, "binary64", enclose_point(pt))
    check_vector(v)
    assert v.args == "df=0x1.9p+5;x=0x1.9p+5"
    assert decode_args(v.args) == {"df": 50.0, "x": 50.0}
    # 0.52660153144365064..., the value PyTorch's double gammainc(25, 25) misses by 3e6 ulp
    assert float(v.lo_q) == float(v.hi_q) == 0.5266015314436506
    bad = dataclasses.replace(v, hi="0.6")
    with pytest.raises(ValueError, match="sha"):
        check_vector(bad)


def test_binary32_points_are_exact_binary32():
    pt = f32_point(parse_id("t.cdf(df=0.1;x=1e-05)"))
    assert pt is not None
    for _, v in pt.params:
        assert struct.unpack("<f", struct.pack("<f", v))[0] == v
    assert f32_point(parse_id("norm.ppf(p=1e-300)")) is None


def test_committed_vectors_verify():
    assert verify(ROOT) == []


def test_identical_to_certtables_v1_sample():
    """statcensus-v1 grid and random rows equal certtables v1 rows of the same id (a sample;
    the full comparison, 16,087 of 16,087 identical, is in docs/DESIGN.md 3.4)."""
    ours = {}
    for f in ("grid-binary64.csv", "random-binary64.csv"):
        ours |= {v.id: v for v in read_vectors(V1 / f)}
    with open(ROOT / "tests" / "data" / "certtables-v1-sample.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 150
    for r in rows:
        assert (ours[r["id"]].lo, ours[r["id"]].hi) == (r["lo"], r["hi"]), r["id"]


def test_everyday_set_holds_the_spotlight_point():
    ids = {p.id for p in set_points("everyday", "binary64")}
    assert "chi2.cdf(df=50.0;x=50.0)" in ids


def test_quantiles_beyond_the_range_get_rows_and_are_scored():
    """Table v2 turns a proof that a quantile lies beyond 2^+-1100 into a row (v1 left 353
    such points unscored): only an infinity of the right sign, or 0 / a subnormal, is right."""
    from statcensus.score import score_row

    def score(pid, value):
        pt = parse_id(pid)
        v = make_vector(pt, "binary64", enclose_point(pt))
        check_vector(v)
        return v, score_row(
            {"id": pid, "api": "x", "value": value, "dtype": "float64"}, v, "binary64"
        )

    v, s = score("t.isf(df=0.1;p=1e-100)", "inf")
    assert v.hi == "inf" and v.overflow == 1 and s.status == "correct"
    assert score("t.isf(df=0.1;p=1e-100)", "0x1.fffffffffffffp+1023")[1].status == "wrong"
    v, s = score("t.ppf(df=0.1;p=1e-100)", "-inf")
    assert v.lo == "-inf" and s.status == "correct"
    v, s = score("chi2.ppf(df=0.1;p=1e-300)", "0x0p+0")
    assert v.lo == "0" and "below-2^-1100" in v.method and s.status == "correct"
    assert score("chi2.ppf(df=0.1;p=1e-300)", "0x1p-1074")[1].status == "correct"  # subnormal
    s = score("chi2.ppf(df=0.1;p=1e-300)", "0x1p-1000")[1]
    assert s.status == "wrong" and s.lre_lo == 0.0  # not 15 absolute digits


def test_lower_format_points_and_cp_levels():
    from statcensus.enclose import cp_alpha
    from statcensus.sets import by_level, low_point

    assert low_point(parse_id("norm.cdf(x=100000.0)"), "binary16") is None  # overflow
    assert low_point(parse_id("norm.ppf(p=1e-05)"), "binary16") is None  # subnormal in binary16
    q = low_point(parse_id("t.cdf(df=3.0;x=0.1)"), "bfloat16")
    assert q is not None and q.p["x"] == 0.10009765625
    assert low_point(parse_id("norm.ppf(p=1e-05)"), "bfloat16") is not None
    (pt,) = by_level([parse_id("cp.lower(n=10;k=3;alpha=0.05)")])
    assert pt.id == "cp.lower(n=10;k=3;level=0.95)"
    assert Fraction(cp_alpha(pt.p)) == 1 - Fraction(0.95)


def test_existing_manifest_entries_never_change():
    """Sets are append-only within a table: a new set adds a file, and the entry of every
    file that existed before (file hash, rows, declared points) stays as pinned."""
    import json

    pins = json.loads((ROOT / "tests" / "data" / "manifest-pins.json").read_text("utf-8"))
    assert len(pins["files"]) == 22
    mans = {}
    for name, pin in pins["files"].items():
        table, fname = name.split("/")
        if table not in mans:
            mans[table] = json.loads(
                (ROOT / "vectors" / table / "MANIFEST.json").read_text("utf-8")
            )
        ent = mans[table]["files"][fname]
        assert {k: ent[k] for k in pin} == pin, name


def test_value_kind_comes_from_the_registry(monkeypatch):
    """The absolute floor follows the registry's value kind, not the function's name: a
    power (a probability under another name) 2e-308 off a reference of 3e-308 is within
    DBL_MIN, so correct; relative to the reference it is 67% off."""
    import json

    from statcensus import score, vectors
    from statcensus.score import score_row

    score._VERDICTS.clear()
    reg = json.loads((ROOT / "schemas" / "functions.json").read_text("utf-8"))
    kinds = set(reg["value_kinds"])
    assert {"logprobability", "power", "derivative", "samplesize"} <= kinds
    assert all(f["value"] in kinds for f in reg["functions"].values())
    reg["functions"]["ttest1.power"] = {"value": "power", "args": [["es", "n", "alpha"]]}
    monkeypatch.setattr(vectors, "function_registry", lambda: reg, raising=False)
    pid = "ttest1.power(es=0.0;n=10;alpha=5e-08)"
    v = vectors.Vector(pid, "ttest1.power", "binary64", "", "certified", "test", 0, "3e-308",
                       "3e-308", "", TABLE, "0123456789abcdef")  # fmt: skip
    s = score_row({"id": pid, "api": "x", "value": (1e-308).hex(), "dtype": "float64"}, v,
                  "binary64")  # fmt: skip
    assert s.status == "correct"
    # The same row as a derivative (no floor) is 67% off.
    reg["functions"]["ttest1.power"]["value"] = "derivative"
    score._VERDICTS.clear()
    s = score_row({"id": pid, "api": "x", "value": (1e-308).hex(), "dtype": "float64"}, v,
                  "binary64")  # fmt: skip
    assert s.status == "wrong"
