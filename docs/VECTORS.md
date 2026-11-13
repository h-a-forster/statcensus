# Vector format and results-file contract

Version 1 (`statcensus-v1`). Both formats are plain text so any language can produce or
consume them without statcensus installed.

## 1. Vector files

`vectors/<table>/<set>-<format>.csv`, UTF-8, LF line endings, RFC 4180 CSV with a header.
One row per point. The true value of the function at the exact input lies in `[lo, hi]`.

| Column | Meaning |
|---|---|
| `id` | Human-readable point id, `family.function(name=value;...)`; floats by Python `repr` (shortest round-trip), unique in the file. |
| `function` | `family.function`, for example `chi2.cdf`, `cp.lower`, `norm.logpdf`. |
| `format` | `binary64` or `binary32`: the format the implementation computes in. |
| `args` | Arguments in order, `name=value` joined by `;`. Floats are C99 hexadecimal literals, exact in the row's format (`df=0x1.9p+5`); integers and strings are written plainly (a string never starts with `0x`). |
| `kind` | `certified` (Arb ball or certified sign change) or `exact` (rational). |
| `method`, `prec_bits` | How the enclosure was computed; 0 bits for exact rows. |
| `lo`, `hi` | Decimal strings rounded outward to 25 significant digits. |
| `nearest` | The correctly rounded value in the row's format (hex), when both ends of the enclosure round to it; otherwise empty. |
| `table` | Table version. A changed point list is a new table version, never an edit. |
| `sha` | First 16 hex digits of SHA-256 over `id|format|args|kind|method|prec_bits|lo|hi|table`. |

C99 hex literals parse with `strtod` (C), `float.fromhex` (Python), `parse(Float64, s)`
(Julia) and `as.numeric` (R). A binary32 input is a binary64 literal whose value is exactly
representable in binary32.

`vectors/<table>/MANIFEST.json` lists every file with its SHA-256, row count, the SHA-256 of
its declared point ids, the points that have no row (`not_enclosed`, with the proof: for
example a quantile certified to lie beyond 2^1100) and the python-flint and mpmath versions.
`statcensus verify` checks all of it.

### Families and functions

| Family | Functions | Parameters |
|---|---|---|
| `norm` | `cdf`, `sf`, `ppf`, `isf`; with `loc`, `scale`: `logpdf`, `cdf`, `ppf` | `x` or `p` |
| `t` | `cdf`, `sf`, `ppf`, `isf` | `df` |
| `chi2` | same | `df` |
| `f` | same | `dfn`, `dfd` |
| `beta` | same | `a`, `b` |
| `cp` | `lower`, `upper` (Clopper-Pearson at level `1 - alpha`) | `n`, `k`, `alpha` |
| `binom` | `cdf` (P(X <= k)), `sf` (P(X > k)) | `n`, `p`, `k` |
| `fisher` | `pvalue` | `table` (`a,b,c,d`), `alternative` |
| `wilcoxon` | `pvalue` (exact null) | `n`, `w`, `alternative` |
| `mannwhitney` | `pvalue` (exact null) | `m`, `n`, `u`, `alternative` |
| `ks` | `cdf`, `sf` of the one-sample two-sided statistic | `n`, `d` |

`cdf`, `sf` and `pvalue` are probabilities.

### Sets

| Set | Formats | What |
|---|---|---|
| `grid` | binary64, binary32 | certtables v1's declared grid (group-sequential rows left out); deep tails included |
| `random` | binary64, binary32 | certtables v1's seeded log-uniform draws (seed 20261030) |
| `everyday` | binary64, binary32 | conventional parameters and levels; `Chi2(50).cdf(50)` is on it |
| `beta` | binary64 | the beta extension of the 2026-11-09 study (seed `20261109:beta`; both shapes >= 5000 left out) |
| `objects` | binary64 | battery 4 stub: Normal(loc, scale) `logpdf`, `cdf`, `ppf` |

Binary32 sets hold the binary64 points with every float input rounded to binary32 and
enclosed afresh; points whose input does not survive (overflow, a nonzero value that
becomes 0 or subnormal, a probability that rounds to 0 or 1) are dropped.

## 2. Scoring rule

A value `v` is **certified wrong** when its distance to the enclosure exceeds the largest
tolerance over it, **certified correct** when its farthest distance is within the smallest,
**undecided** otherwise. `tol(c) = max(rel |c|, abs)`:

| Format | rel | abs (probabilities only) |
|---|---|---|
| binary64 | 1e-12 | 2^-1022 (smallest normal) |
| binary32 | 1e-12 x 2^29 = 5.4e-4 (the same number of ulps) | 2^-126 |

Non-finite values against finite references are wrong. A non-probability reference outside
the format's normal range is `out-of-range` and not scored. A result whose dtype is not the
row's format is `dtype` and not scored.

## 3. Results-file contract (contract 1)

A target writes one file per (vector file, device): JSON Lines, UTF-8.

```text
{"meta": {"contract": 1, "target": "...", "adapter": "...", "versions": {...},
          "python": "...", "platform": "...", "machine": "...", "format": "binary64",
          "device": "cpu", "device_name": "...", "vectors": "grid-binary64.csv",
          "vectors_sha256": "..."}}
{"id": "chi2.cdf(df=50.0;x=50.0)", "api": "special.gammainc", "value": "0x1.0d9eb740cc8c0p-1", "dtype": "float64"}
{"id": "...", "api": "...", "error": "ValueError: ..."}
{"end": 3613}
```

- Every evaluated `(id, api)` pair is one row; an implementation may call a point through
  several APIs. Exceptions are rows with `error`, never dropped. `Timeout` and
  `Crash:<code>` are written by the watchdog for a call that hung or killed the process.
- `value` is a C99 hex literal or `inf`, `-inf`, `nan`; `dtype` names the result type
  (`float64`, `float32`).
- A file without the `end` line is incomplete and is not scored.
- statcensus stores finished files gzipped (`mtime` 0, so the bytes are reproducible) under
  `results/raw/<env>/<set>-<format>-<device>.jsonl.gz`.

The Python runner (`src/statcensus/targets/runner.py`) implements this for Python targets
with a small adapter module (`setup(format, device)`, `apis(function, args, ctx)`); a Julia or
R runner only has to write the same lines.

Battery 2 (StRD) uses the same contract with task ids `Dataset/quantity` (for example
`Longley/b1`) instead of vector ids, written under `results/strd/raw/`.
