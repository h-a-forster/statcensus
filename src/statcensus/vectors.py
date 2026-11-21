"""The language-neutral vector format (docs/VECTORS.md is the specification).

One CSV per (set, format) under ``vectors/<table>/``, plus ``vectors/<table>/MANIFEST.json``.
Columns:

- ``id``: human-readable point id (:mod:`statcensus.points`), unique in a file;
- ``function``: ``family.function``, for example ``chi2.cdf``;
- ``format``: ``binary64`` or ``binary32``: the format the target computes in;
- ``args``: ``name=value`` pairs joined by ``;`` in the function's argument order. Floats
  are C99 hexadecimal literals (``0x1.9p+5``), exact in the row's format; integers and
  strings are written plainly (a string never starts with ``0x``);
- ``kind``: ``certified`` (Arb ball or certified sign change) or ``exact`` (rational);
- ``method``, ``prec_bits``: how it was computed;
- ``lo``, ``hi``: decimal strings rounded outward to 25 significant digits; the true value
  at the exact input lies in ``[lo, hi]``;
- ``nearest``: the correctly rounded value in the row's format (hex), when both ends of the
  enclosure round to the same value; empty otherwise;
- ``table``: the table version (``statcensus-v1``);
- ``sha``: first 16 hex digits of SHA-256 over ``id|format|args|kind|method|prec_bits|lo|hi|table``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path

from statcensus.points import Point, parse_id


@dataclass(frozen=True)
class TableSpec:
    """What a table version fixes besides its points (docs/VECTORS.md section 1)."""

    name: str
    digits: int  # significant digits of lo and hi, rounded outward
    value_rel_width: float  # target relative radius of a function value
    root_rel_width: float  # target relative width of a quantile bracket
    point_bits: int  # mantissa bits of a bracket point (bounds the attainable width)
    formats: tuple[str, ...]
    out_of_range_rows: bool  # a quantile proved beyond 2^+-1100 gets a row (v2), not a gap
    cp_route: str  # beta (certtables v1) | binomial-sum


TABLES = {
    "statcensus-v1": TableSpec(
        "statcensus-v1", 25, 1e-22, 1e-20, 120, ("binary64", "binary32"), False, "beta"
    ),
    "statcensus-v2": TableSpec(
        "statcensus-v2",
        40,
        1e-42,
        1e-42,
        160,
        ("binary64", "binary32", "binary16", "bfloat16"),
        True,
        "binomial-sum",
    ),
}
#: The current table: what `statcensus run` evaluates and `statcensus report` scores.
TABLE = "statcensus-v2"
DIGITS = TABLES[TABLE].digits
COLUMNS = (
    "id",
    "function",
    "format",
    "args",
    "kind",
    "method",
    "prec_bits",
    "lo",
    "hi",
    "nearest",
    "table",
    "sha",
)

#: format -> (precision bits, minimum normal exponent, maximum exponent (exclusive))
FORMATS = {
    "binary64": (53, -1022, 1024),
    "binary32": (24, -126, 128),
    "binary16": (11, -14, 16),
    "bfloat16": (8, -126, 128),
}
#: Bounds of an overflow row: the true value lies beyond 2^1100 in magnitude.
INF = ("inf", "-inf")
#: The function registry: every function a row can name, its arguments and value kind.
REGISTRY = Path(__file__).resolve().parents[2] / "schemas" / "functions.json"
#: Value kinds scored with the absolute floor (docs/VECTORS.md section 2).
FLOOR_KINDS = frozenset({"probability", "power"})


@lru_cache(maxsize=1)
def function_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def value_kind(function: str) -> str:
    """The value kind of ``family.function`` from the registry (the one source)."""
    entry = function_registry()["functions"].get(function)
    if entry is None:
        raise ValueError(f"{function} is not in {REGISTRY.name}")
    return entry["value"]


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def hexfloat(x: float) -> str:
    """C99 hexadecimal literal with trailing zero hex digits dropped (``0x1.9p+5``)."""
    s = float(x).hex()
    if "." not in s:
        return s
    mant, _, exp = s.partition("p")
    mant = mant.rstrip("0").rstrip(".")
    return f"{mant}p{exp}"


def parse_hexfloat(s: str) -> float:
    return float.fromhex(s)


def round_to_format(x: Fraction, fmt: str) -> Fraction | None:
    """``x`` correctly rounded (nearest, ties to even) in ``fmt``, as an exact rational;
    None on overflow. Subnormals are handled."""
    prec, emin, emax = FORMATS[fmt]
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    a = abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    elif Fraction(2) ** (e + 1) <= a:
        e += 1
    q = max(e, emin) - prec + 1  # exponent of the last place
    scaled = a / Fraction(2) ** q
    n = scaled.numerator // scaled.denominator
    rem = scaled - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    r = Fraction(n) * Fraction(2) ** q
    if r >= Fraction(2) ** emax:
        return None
    return sign * r


def encode_args(pt: Point) -> str:
    parts = []
    for k, v in pt.params:
        if isinstance(v, float):
            parts.append(f"{k}={hexfloat(v)}")
        else:
            parts.append(f"{k}={v}")
    return ";".join(parts)


def decode_args(args: str) -> dict[str, float | int | str]:
    out: dict[str, float | int | str] = {}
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


@dataclass(frozen=True)
class Vector:
    id: str
    function: str
    format: str
    args: str
    kind: str
    method: str
    prec_bits: int
    lo: str
    hi: str
    nearest: str
    table: str
    sha: str

    @cached_property
    def lo_q(self) -> Fraction:
        """Exact lower end (``ValueError`` for ``-inf``: see :attr:`overflow`)."""
        return Fraction(self.lo)

    @cached_property
    def hi_q(self) -> Fraction:
        """Exact upper end (``ValueError`` for ``inf``: see :attr:`overflow`)."""
        return Fraction(self.hi)

    @property
    def overflow(self) -> int:
        """+1 when the true value is above 2^1100 (``hi`` is ``inf``), -1 when below -2^1100
        (``lo`` is ``-inf``), 0 for a finite enclosure."""
        return 1 if self.hi == "inf" else -1 if self.lo == "-inf" else 0

    @property
    def point(self) -> Point:
        return parse_id(self.id)

    @property
    def floored(self) -> bool:
        """Scored with the absolute floor: the registry's value kind is a probability."""
        return value_kind(self.function) in FLOOR_KINDS

    def hash_text(self) -> str:
        return "|".join(
            (
                self.id,
                self.format,
                self.args,
                self.kind,
                self.method,
                str(self.prec_bits),
                self.lo,
                self.hi,
                self.table,
            )
        )


def make_vector(pt: Point, fmt: str, enc, table: str = TABLE) -> Vector:
    """The row for ``pt`` in ``fmt`` from an enclosure; ``enc.hi is None`` (``enc.lo is
    None``) marks a value above 2^1100 (below -2^1100), written as ``inf`` (``-inf``)."""
    from statcensus.enclose.arbutil import to_decimal

    digits = TABLES[table].digits
    if enc.lo is not None and enc.hi is not None and enc.lo > enc.hi:
        raise ValueError(f"{pt.id}: lo > hi")
    lo = "-inf" if enc.lo is None else to_decimal(enc.lo, digits, "down")
    hi = "inf" if enc.hi is None else to_decimal(enc.hi, digits, "up")
    nearest = ""
    if enc.lo is None or enc.hi is None:
        nearest = "-inf" if enc.lo is None else "inf"
    else:
        r_lo, r_hi = round_to_format(enc.lo, fmt), round_to_format(enc.hi, fmt)
        if r_lo is not None and r_lo == r_hi:
            nearest = hexfloat(float(r_lo))
    v = Vector(
        pt.id,
        f"{pt.family}.{pt.function}",
        fmt,
        encode_args(pt),
        enc.kind,
        enc.method,
        enc.prec,
        lo,
        hi,
        nearest,
        table,
        "",
    )
    return Vector(**{**asdict(v), "sha": sha16(v.hash_text())})


def check_vector(v: Vector) -> None:
    """Raise if a row is internally inconsistent (hash, ordering, id, args)."""
    pt = parse_id(v.id)
    if f"{pt.family}.{pt.function}" != v.function:
        raise ValueError(f"{v.id}: function column disagrees with id")
    if encode_args(pt) != v.args:
        raise ValueError(f"{v.id}: args column disagrees with id")
    if v.format not in FORMATS:
        raise ValueError(f"{v.id}: unknown format {v.format}")
    if sha16(v.hash_text()) != v.sha:
        raise ValueError(f"{v.id}: sha mismatch")
    if v.overflow == 0 and v.lo_q > v.hi_q:
        raise ValueError(f"{v.id}: lo > hi")
    if v.overflow == 1 and v.lo_q < Fraction(2) ** 1024 or v.overflow == -1 and -v.hi_q < 2**1024:
        raise ValueError(f"{v.id}: an overflow row must lie beyond every format's range")


def _line(v: Vector) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow([getattr(v, c) for c in COLUMNS])
    return buf.getvalue()


def read_vectors(path: str | Path) -> list[Vector]:
    with open(path, newline="", encoding="utf-8") as fh:
        out = []
        for d in csv.DictReader(fh):
            d["prec_bits"] = int(d["prec_bits"])
            out.append(Vector(**d))
    return out


def write_vectors(path: str | Path, rows: Iterable[Vector]) -> None:
    """Write a complete file atomically (temp file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        fh.write(",".join(COLUMNS) + "\n")
        for r in rows:
            fh.write(_line(r))
    os.replace(tmp, path)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def points_hash(points: list[Point]) -> str:
    return hashlib.sha256("\n".join(p.id for p in points).encode()).hexdigest()
