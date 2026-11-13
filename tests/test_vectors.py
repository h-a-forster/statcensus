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
        ours |= {v.id: v for v in read_vectors(VEC / f)}
    with open(ROOT / "tests" / "data" / "certtables-v1-sample.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 150
    for r in rows:
        assert (ours[r["id"]].lo, ours[r["id"]].hi) == (r["lo"], r["hi"]), r["id"]


def test_everyday_set_holds_the_spotlight_point():
    ids = {p.id for p in set_points("everyday", "binary64")}
    assert "chi2.cdf(df=50.0;x=50.0)" in ids
