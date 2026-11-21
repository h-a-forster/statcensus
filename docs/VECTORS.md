# Vector format and results-file contract

Tables `statcensus-v1` (frozen) and `statcensus-v2` (current). Both formats are plain text so
any language can produce or consume them without statcensus installed. JSON schemas:
`schemas/vector-row.schema.json` and `schemas/results-line.schema.json`; every function a
row can name, with its arguments and value kind: `schemas/functions.json` (the function
registry). `tests/test_schemas.py` checks every committed file against them.

## 1. Vector files

`vectors/<table>/<set>-<format>.csv`, UTF-8, LF line endings, RFC 4180 CSV with a header.
One row per point. The true value of the function at the exact input lies in `[lo, hi]`.

| Column | Meaning |
|---|---|
| `id` | Human-readable point id, `family.function(name=value;...)`; floats by Python `repr` (shortest round-trip), unique in the file. |
| `function` | `family.function`, for example `chi2.cdf`, `cp.lower`, `norm.logpdf`. |
| `format` | `binary64`, `binary32`, `binary16` or `bfloat16`: the format the implementation computes in. |
| `args` | Arguments in order, `name=value` joined by `;`. Floats are C99 hexadecimal literals, exact in the row's format (`df=0x1.9p+5`); integers and strings are written plainly (a string never starts with `0x`). |
| `kind` | `certified` (Arb ball or certified sign change) or `exact` (rational). |
| `method`, `prec_bits` | How the enclosure was computed; 0 bits for exact rows and for the range proofs below. |
| `lo`, `hi` | Decimal strings rounded outward to 25 (v1) or 40 (v2) significant digits; v2 also `-inf` / `inf` (below). |
| `nearest` | The correctly rounded value in the row's format (hex, or `inf`/`-inf`), when both ends of the enclosure round to it; otherwise empty. |
| `table` | Table version. A changed point list of an existing set is a new table version, never an edit; a new set is a new file of the current table. |
| `sha` | First 16 hex digits of SHA-256 over `id|format|args|kind|method|prec_bits|lo|hi|table`. |

C99 hex literals parse with `strtod` (C), `float.fromhex` (Python), `parse(Float64, s)`
(Julia) and `as.numeric` (R). A lower-format input is a binary64 literal whose value is
exactly representable in that format.

`vectors/<table>/MANIFEST.json` lists every file with its SHA-256, row count, the SHA-256 of
its declared point ids, the points that have no row (`not_enclosed`, with the proof) and the
python-flint and mpmath versions. `statcensus verify` checks every table.

### Table versions

Sets are append-only within a table: a new set is a new file with its own MANIFEST entry,
and no existing file, point list or entry changes (`tests/data/manifest-pins.json` pins the
entries). Changing the points of an existing set is a new table version.

| | v1 (frozen) | v2 (current) |
|---|---|---|
| Digits of `lo`, `hi` | 25 | 40 (enclosures to relative 1e-42; root brackets on 160-bit dyadic points) |
| Formats | binary64, binary32 | binary64, binary32, binary16, bfloat16 |
| Clopper-Pearson points | `alpha` (level `1 - alpha`) | `level`; `alpha = 1 - level` is exact in binary64 for a level in [1/2, 1) (Sterbenz), so an API that takes a level (SciPy) and one that takes `alpha` (statsmodels) receive the same number, and the reference is at that number |
| Clopper-Pearson method | beta quantile (certtables v1) | certified sign change of the binomial CDF summed from the tail (DESIGN 2.6) |
| Quantiles beyond 2^+-1100 | listed in `not_enclosed`, no row | a row: `[0, 2^-1100]` (method suffix `;below-2^-1100`), `[2^1100, inf]` or `[-inf, -2^1100]` (`;beyond-2^1100`) |
| `everyday` set | levels 1e-10 to 0.999, \|z\| <= 8, \|t\| <= 10, df <= 5000 | levels 0.001 to 0.999, \|z\| <= 5, \|t\| <= 5, df <= 1000 |

A quantile row beyond the range is a proof (a certified sign at 2^1100, or at 2^-1100 above
the domain's lower end), so the point is scored: every format's correct answer there is an
infinity of the right sign, or 0 (or a subnormal).

### Families and functions

| Family | Functions | Parameters |
|---|---|---|
| `norm` | `cdf`, `sf`, `ppf`, `isf`; with `loc`, `scale`: `logpdf`, `cdf`, `ppf` | `x` or `p` |
| `t` | `cdf`, `sf`, `ppf`, `isf` | `df` |
| `chi2` | same | `df` |
| `f` | same | `dfn`, `dfd` |
| `beta` | same | `a`, `b` |
| `cp` | `lower`, `upper` (Clopper-Pearson at level `1 - alpha`, or `level`) | `n`, `k`, `alpha` or `level` |
| `binom` | `cdf` (P(X <= k)), `sf` (P(X > k)) | `n`, `p`, `k` |
| `fisher` | `pvalue` | `table` (`a,b,c,d`), `alternative` |
| `wilcoxon` | `pvalue` (exact null) | `n`, `w`, `alternative` |
| `mannwhitney` | `pvalue` (exact null) | `m`, `n`, `u`, `alternative` |
| `ks` | `cdf`, `sf` of the one-sample two-sided statistic | `n`, `d` |
| `norm`, `t`, `chi2`, `f`, `beta` | also `logcdf`, `logsf`; all but `norm` `logpdf` | as above |
| `gamma` | `cdf`, `sf`, `logcdf`, `logsf`, `logpdf`, `ppf`, `isf` | `shape`, `scale` (rate 1/scale) |
| `expon` | `cdf`, `sf`, `logcdf`, `ppf` | `scale` |
| `cauchy`, `laplace` | `cdf`, `sf`, `ppf` | `loc`, `scale` |
| `binom`, `poisson` | `logpmf` | `n`, `p`, `k`; `mu`, `k` |

Each function's value kind is in the registry (`schemas/functions.json`); `cdf`, `sf` and
`pvalue` are probabilities.

### Sets

| Set | Formats | What |
|---|---|---|
| `grid` | all four | certtables v1's declared grid (group-sequential rows left out); deep tails included |
| `random` | all four | certtables v1's seeded log-uniform draws (seed 20261030) |
| `everyday` | all four | conventional parameters and levels (table above); `Chi2(50).cdf(50)` is on it |
| `beta` | binary64 | the beta extension of the 2026-11-09 study (seed `20261109:beta`; both shapes >= 5000 left out) |
| `objects` | binary64 | battery 4 stub: Normal(loc, scale) `logpdf`, `cdf`, `ppf` |
| `dists` | all four (binary64 only for the discrete families) | battery 4: log tails and log densities at the grid's and everyday set's parameters plus 300 random draws per family, the `objects` rows, gamma, exponential, Cauchy, Laplace, binomial and Poisson log pmfs, named rows (DESIGN 9) |

Lower-format sets hold the binary64 points of the continuous families with every float
input rounded to the format (nearest, ties to even) and enclosed afresh; points whose input
does not survive (overflow, a nonzero value that becomes 0 or subnormal, a probability that
rounds to 0 or 1) are dropped. v1 has binary32 sets only.

## 2. Scoring rule

A value `v` is **certified wrong** when its distance to the enclosure exceeds the largest
tolerance over it, **certified correct** when its farthest distance is within the smallest,
**undecided** otherwise. `tol(c) = max(rel |c|, abs)`:

| Format | rel | tight tier | abs |
|---|---|---|---|
| binary64 | 1e-12 | 2^-51 | 2^-1022 |
| binary32 | 1e-12 x 2^29 = 5.4e-4 (binary64's number of ulps, about 3.3 digits) | 2^-22 | 2^-126 |
| binary16 | 2^-7 (8 to 16 ulps) | 2^-9 | 2^-14 |
| bfloat16 | 2^-4 (8 to 16 ulps) | 2^-6 | 2^-126 |

The tight tier is relative 2^(2-p) (2 to 4 ulps of the reference, p the format's precision)
and is reported next to the main verdict. binary16 and bfloat16 do not keep binary64's
number of ulps: with 11 or 8 bits that would allow errors above 100%.

The absolute floor applies to the value kinds `probability` and `power` (the registry,
`schemas/functions.json`, gives each function's kind) and to any reference lying entirely
below the format's smallest normal number (a quantile in `[0, 2^-1100]` is matched by 0 or a
subnormal). A reference at or beyond 2^emax of the row's format in magnitude (including the
`inf` rows) is matched only by an infinity of the right sign. A reference that straddles
the overflow threshold (between the largest finite number and 2^emax) is `out-of-range`
and not scored. Non-finite values against finite references are wrong. A result whose
dtype is not the row's format is `dtype` and not scored.

## 3. Results-file contract (contract 1)

A target writes one file per (vector file, device): JSON Lines, UTF-8.

```text
{"meta": {"contract": 1, "target": "...", "adapter": "...", "versions": {...},
          "python": "..." or "runtime": "julia 1.13.3", "platform": "...", "machine": "...",
          "format": "binary64", "device": "cpu", "device_name": "...",
          "vectors": "grid-binary64.csv", "vectors_sha256": "..."}}
{"id": "chi2.cdf(df=50.0;x=50.0)", "api": "special.gammainc", "value": "0x1.0d9eb740cc8c0p-1", "dtype": "float64"}
{"id": "...", "api": "...", "value": "...", "dtype": "float64", "warnings": ["RuntimeWarning: overflow ..."]}
{"id": "...", "api": "...", "error": "ValueError: ..."}
{"end": 3613}
```

- Every evaluated `(id, api)` pair is one row; an implementation may call a point through
  several APIs. Exceptions are rows with `error`, never dropped. `Timeout` and
  `Crash:<code>` are written by the watchdog for a call that hung or killed the process.
- `value` is a C99 hex literal or `inf`, `-inf`, `nan`; `dtype` names the result type
  (`float64`, `float32`, `float16`, `bfloat16`).
- `warnings` (optional, at most 5): the warnings the call emitted, `Category: message`. A
  wrong value with a warning is counted apart (`wrong_warned` in `results/census.csv`).
- A file without the `end` line is incomplete and is not scored.
- statcensus stores finished files gzipped (`mtime` 0, so the bytes are reproducible) under
  `results/raw/<env>/<set>-<format>-<device>.jsonl.gz`.

A runner is any program; `configs/targets.toml` `[runners]` gives its command and
statcensus appends `--vectors FILE` (or `--tasks FILE`), `--out FILE`, `--format F`,
`--device D`, `--target NAME` and `--vectors-sha256 HEX`. Before each call the runner prints
`statcensus-call <n>` on stdout and writes `{"id": ..., "api": ...}` to `<out>.pending`, so
the parent's watchdog can record a hang or a crash; on rerun it skips the pairs already in
the file. Two runners exist: Python (`src/statcensus/targets/runner.py`, standard library,
with an adapter module: `setup(format, device)`, `apis(function, args, ctx)`) and Julia
(`src/statcensus/targets/julia/runner.jl`, standard library plus the env's packages). An R
runner only has to write the same lines.

Battery 2 (StRD) uses the same contract with task ids `Dataset/quantity` (for example
`Longley/b1`) instead of vector ids, written under `results/strd/raw/`.
