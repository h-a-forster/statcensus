# Milestone 3.0 & 3.1: Distribution Objects & Log-Tail Census (Battery 4)

Summary of the M3.0 scoring/versioning infrastructure and the M3.1 Battery 4 (`dists`)
distribution-object and deep log-tail census on table `statcensus-v2`. All numbers below come
directly from the committed raw runs and generated summaries under `results/`
(`results/scoreboard.md`, `results/census.csv`, `results/wrong.csv`, `results/gpu.csv`,
`results/gpu-differences.csv`).

## 1. M3.0 Infrastructure & M3.1 Reference Enclosures

- **Single-source value kinds (`schemas/functions.json`, `src/statcensus/vectors.py`)**:
  Added value kinds `logprobability`, `power`, `derivative`, and `samplesize`. `Vector.floored`
  reads `value_kind(function) in {"probability", "power"}` from the registry rather than
  inspecting function-name suffixes (`tests/test_vectors.py::test_value_kind_comes_from_the_registry`).
  `logprobability` rows are scored with relative tolerance (no probability floor unless the
  reference itself lies below the format's smallest normal number).
- **Append-only v2 vector sets (`tests/data/manifest-pins.json`)**:
  All 22 pre-M3 vector files across `statcensus-v1` and `statcensus-v2` are pinned by file
  SHA-256, row count, point count, and points hash (`tests/test_vectors.py::test_existing_manifest_entries_never_change`).
  Battery 4 appends four files to `statcensus-v2` without modifying any existing file:
  - `dists-binary64.csv`: 9,922 rows (36 functions)
  - `dists-binary32.csv`: 9,339 rows (34 functions)
  - `dists-binary16.csv`: 7,536 rows (34 functions)
  - `dists-bfloat16.csv`: 9,245 rows (34 functions)
  - Total: **36,042 certified vector rows** (40-digit outward-rounded Arb enclosures).
- **Certified Arb enclosures (`src/statcensus/enclose/objects.py`)**:
  - `logcdf` / `logsf` for `norm`, `t`, `chi2`, `f`, `beta`, `gamma` evaluate `log` directly on
    Arb CDF/SF balls (never via the `[0, 2^-1100]` probability underflow shortcut), switching to
    `log1p(-Q)` when the complementary tail `Q < 1/2` and using the DLMF 7.12.1 asymptotic erfc
    series with rigorous first-omitted-term remainder bounds for normal `|x| >= 1e6`.
  - Closed-form Arb enclosures for `t`, `chi2`, `f`, `beta`, `gamma` log densities; `gamma`
    with power-of-two scales (`cdf`, `sf`, `ppf`, `isf`); `expon` (`cdf`, `sf`, `logcdf`, `ppf`),
    `cauchy` (`cdf`, `sf`, `ppf`), `laplace` (`cdf`, `sf`, `ppf`); and exact-input `binom.logpmf`
    and `poisson.logpmf`.
  - Verified by mathematical identities (`tests/test_enclose.py`) and 60-digit `mpmath` oracle
    checks (`tests/test_oracle.py`), including all named stress rows.

## 2. Visual Summary

![Battery 4 log-tail and distribution census across precisions and devices](figures/m3-logtails-precision-lre.png)

*Regenerated from `results/` via `uv run --with matplotlib python scripts/make_figures.py`
(300 DPI, Okabe-Ito palette). Companion views: [log-tail-census.png](figures/log-tail-census.png)
and [gpu-vs-cpu-pytorch.png](figures/gpu-vs-cpu-pytorch.png).*

## 3. Battery 4 Results Across Libraries, Precisions, and Devices

Libraries implement different subsets of `dists` functions, so counts are per covered API group
rather than a direct cross-library ranking.

| Target | Version | Format | Device | Log tails wrong (0 or -inf collapse) | Log tails worst LRE | Log densities & pmfs wrong | Log densities worst LRE | Other wrong | Errors |
|---|---|---|---|---|---|---|---|---|---|
| Distributions.jl | 0.25.134 (Julia 1.13.3) | f64 | cpu | 338/4,999 (165) | 0.0 | 85/2,477 | 5.0 | 21/2,361 | 85 |
| JAX | 0.12.0.1 | f64 | cpu | 577/2,635 (419) | 0.0 | 111/2,155 | 5.0 | 26/1,457 | 0 |
| PyTorch | 2.15.0 | f64 | cpu | 0/426 (0) | 13.1 | 95/2,477 | 5.1 | 250/1,415 | 0 |
| PyTorch | 2.15.0+cu132 | f64 | cuda | 0/426 (0) | 13.1 | 88/2,477 | 5.1 | 210/1,415 | 0 |
| SciPy | 1.18.1 | f64 | cpu | 996/10,113 (742) | 0.0 | 43/2,477 | 7.1 | 0/2,366 | 0 |
| TFP | 0.25.0 (TF 2.21.0) | f64 | cpu | 802/4,135 (552) | 0.0 | 22/2,155 | 7.7 | 104/1,946 | 0 |
| JAX | 0.12.0.1 | f32 | cpu | 560/2,635 (466) | 0.0 | 66/1,734 | 0.0 | 26/1,441 | 0 |
| PyTorch | 2.15.0 | f32 | cpu | 0/426 (0) | 5.3 | 76/2,056 | 0.0 | 183/1,393 | 0 |
| PyTorch | 2.15.0+cu132 | f32 | cuda | 0/426 (0) | 5.3 | 78/2,056 | 0.0 | 183/1,393 | 0 |
| TFP | 0.25.0 (TF 2.21.0) | f32 | cpu | 797/4,135 (640) | 0.0 | 8/1,734 | 1.7 | 70/1,854 | 0 |
| JAX | 0.12.0.1 | f16 | cpu | 419/1,863 (320) | 0.0 | 240/1,455 | 0.0 | 10/860 | 654 |
| PyTorch | 2.15.0 | f16 | cpu | — (unimplemented) | — | 337/1,719 | 0.0 | 20/1,063 | 411 |
| PyTorch | 2.15.0+cu132 | f16 | cuda | — (unimplemented) | — | 329/1,719 | 0.0 | 19/409 | 1,065 |
| TFP | 0.25.0 (TF 2.21.0) | f16 | cpu | 83/379 (59) | 0.0 | 121/1,455 | 0.0 | 21/255 | 4,198 |
| JAX | 0.12.0.1 | bf16 | cpu | 645/2,209 (595) | 0.0 | 220/1,734 | 0.0 | 15/1,028 | 819 |
| PyTorch | 2.15.0 | bf16 | cpu | — (unimplemented) | — | 339/2,056 | 0.0 | 239/1,380 | 417 |
| PyTorch | 2.15.0+cu132 | bf16 | cuda | — (unimplemented) | — | 333/2,056 | 0.0 | 239/610 | 1,187 |
| TFP | 0.25.0 (TF 2.21.0) | bf16 | cpu | 94/409 (78) | 0.0 | 13/198 | 0.0 | 41/317 | 6,740 |

*CUDA runs: PyTorch 2.15.0+cu132 on NVIDIA GeForce RTX 4070 SUPER (SM 8.9), CUDA 13.2,
15,239 evaluations across the four `dists` formats.*

## 4. Named Stress Rows (`binary64`)

Significant digits kept (LRE; `binary64` tolerance requires >= 12 digits). Bold cells are
certified wrong.

| Stress point | Arb reference (prefix) | SciPy 1.18.1 | Distributions.jl 0.25.134 | TFP 0.25.0 | JAX 0.12.0.1 | PyTorch CPU | PyTorch CUDA |
|---|---|---|---|---|---|---|---|
| `t.logpdf(df=1e6;x=0.0)` | `-0.918938783205` | 15.00 | **9.10** | 15.00 | **9.10** | **9.65** | **9.65** |
| `t.logpdf(df=1e8;x=0.0)` | `-0.918938535705` | 14.80 | **6.83** | 14.80 | **6.83** | **7.70** | **6.83** |
| `t.logpdf(df=1e10;x=0.0)` | `-0.918938533230` | 15.00 | **5.03** | 14.73 | **5.03** | **5.13** | **5.13** |
| `norm.logcdf(x=-40.0)` | `-804.608442014` | 15.00 | 15.00 | 13.70 | 13.70 | 15.00 | 15.00 |
| `norm.logcdf(x=-1e10)` | `-5.00000000000e19` | 15.00 | 15.00 | 15.00 | 15.00 | 15.00 | 15.00 |
| `poisson.logpmf(mu=1e4;k=1e4)` | `-5.52411705253` | 13.68 | 13.68 | **11.79** | **11.58** | 13.68 | **11.58** |
| `poisson.logpmf(mu=1e8;k=1e8)` | `-10.1292789060` | **7.61** | **7.61** | **8.18** | **7.61** | **7.61** | **7.32** |
| `expon.cdf(scale=1.0;x=1e-8)` | `9.99999995000e-9` | 15.00 | 15.00 | 15.00 | 15.00 | **8.97** | **8.97** |
| `expon.cdf(scale=1.0;x=1e-12)` | `9.99999999999e-13` | 15.00 | 15.00 | 15.00 | 15.00 | **4.66** | **4.66** |
| `cauchy.cdf(loc=0;scale=1;x=-1e8)` | `3.18309886184e-9` | 15.00 | **8.16** | **8.16** | **8.16** | **8.16** | **8.16** |

## 5. Key Findings

1. **Underflow collapse dominates non-normal log-tail failures.**
   In `binary64`, 74.5% of SciPy's wrong log-tail evaluations (742/996), 72.6% of JAX's
   (419/577), 68.8% of TFP's (552/802), and 48.8% of Distributions.jl's (165/338) return exact
   `0.0` or `-inf` at points whose true log-probability is finite and nonzero — the signature of
   taking `log` after the probability has already underflowed to `0` or rounded to `1`.
2. **SciPy 1.18.1 `make_distribution` loses log-tail accuracy relative to legacy `rv_continuous`.**
   Across non-normal families in `binary64`, the new `stats.make_distribution(<fam>)` wrapper
   has roughly 2x–5x more log-tail failures than legacy `stats.<fam>`:
   - `beta.logcdf` / `beta.logsf`: 6/182 and 5/182 (legacy) vs 29/182 and 30/182 (`make_distribution`)
   - `t.logcdf` / `t.logsf`: 32/754 and 34/746 (legacy) vs 84/754 and 93/746 (`make_distribution`)
   - `f.logcdf` / `f.logsf`: 40/468 and 41/476 (legacy) vs 71/468 and 66/476 (`make_distribution`)
   - `gamma.logcdf` / `gamma.logsf`: 25/385 and 30/385 (legacy) vs 50/385 and 50/385 (`make_distribution`)
3. **Shared `log_ndtr` precision drop in JAX and TFP.**
   Both `jax-0.12.0.1` and `tfp-0.25.0` fail 14/197 `norm.logcdf` and 12/229 `norm.logsf` rows
   in `binary64` (worst LRE 3.6 and 4.0, with additional drops around `x = -20` and `x in [4.25, 8.2]`),
   whereas SciPy, Distributions.jl, and PyTorch (CPU and CUDA) have 0/426 wrong (worst LRE 13.1–13.2).
4. **Catastrophic cancellation on named stress rows.**
   - `t.logpdf` at `df = 1e10`: `lgamma((df+1)/2) - lgamma(df/2)` loses ~10 digits in
     Distributions.jl (5.03), JAX (5.03), and PyTorch CPU/CUDA (5.13), while SciPy (15.00) and
     TFP (14.73) avoid cancellation.
   - `poisson.logpmf` at `mu = k = 1e8`: every tested library cancels ~7–8 digits (7.32–8.18 LRE).
   - `expon.cdf` at `x * rate = 1e-12`: PyTorch (`1 - exp(-x)`) drops to 4.66 LRE on both CPU and
     CUDA, while SciPy, Distributions.jl, JAX, and TFP keep 15.00 digits via `-expm1(-x)`.
   - `cauchy.cdf` at `x = -1e8`: Distributions.jl, JAX, TFP, and PyTorch (CPU and CUDA) all drop
     to 8.16 LRE (`0.5 + atan(x)/pi`), while SciPy keeps 15.00 digits.
   - `expon.logcdf`: TFP fails 10/45 rows (LRE 3.8 at `z = 30`, collapsing to `0.0` at `z = 700`).
5. **Distributions.jl domain/order errors on deep gamma/chi2 upper log-tails.**
   `distributionsjl-0.25.134` records 85 errors on `dists`: 54 `chi2.logsf` and 25 `gamma.logsf`
   calls raise `ArgumentError: Unsupported order |ν| > 50`, plus 5 `DomainError` on `gamma.isf`
   and 1 timeout on `f.logcdf`. Where it does not error, it leads `binary64` accuracy on
   `chi2.logcdf` (0/521), `beta.logcdf` (0/182), `gamma.logcdf` (0/385), and `gamma.logsf` (0/360).
6. **PyTorch CPU vs RTX 4070 SUPER CUDA on Battery 4 (`dists`).**
   - **`binary64`**: CUDA drops total certified-wrong evaluations from 345 (CPU) to 298 (CUDA),
     eliminating all 40/770 `gamma.cdf` and `gamma.sf` failures (`pytorch#204127` CPU-only
     single-precision pi) and 8 `f.logpdf` CPU-only failures, with 4 GPU-only failures
     (`t.logpdf` 2, `f.logpdf` 1, `poisson.logpmf` 1).
   - **`binary32`**: nearly identical (259 CPU vs 261 CUDA wrong; 7 GPU-only, 5 CPU-only).
   - **`binary16` & `bfloat16`**: `special.log_ndtr` has no Half/BFloat16 kernel on either CPU
     or CUDA (411 errors in `f16`, 417 in `bf16`); CUDA additionally lacks `igamma`/`igammac`
     kernels for `gamma.cdf`/`gamma.sf`, adding 654 GPU-only errors in `f16` (1,065 vs 411) and
     770 in `bf16` (1,187 vs 417).

## 6. Owner Sign-Off Decisions (M3 Plan Sec. 11)

Before merging or advancing to M3.2–M3.4, four scope decisions require owner confirmation:

1. **Table versioning — Append-only sets in `statcensus-v2` (recommended) vs `statcensus-v3` full rerun.**
   - *Current state*: Implemented as append-only in `statcensus-v2` with all 22 pre-M3 MANIFEST
     entries pinned in `tests/data/manifest-pins.json`. Avoids invalidating and rerunning
     Batteries 1–3 across all environments.
   - *Decision needed*: Confirm append-only `statcensus-v2` stands for M3.1–M3.4, or request a
     fresh `statcensus-v3` table.
2. **Private APIs as labelled targets in M3.3 (`torch._standard_gamma_grad`).**
   - *Options*: Include and explicitly label as private (covers the kernel behind `Gamma.rsample`
     backward), or restrict M3.3 to public APIs only.
3. **R runner now vs Rmath via Distributions.jl for M3.2 (recommended: defer R runner).**
   - *Rationale*: `Distributions.jl` routes noncentral `cdf`/`ccdf` through `StatsFuns` ->
     `Rmath` (`pnt`, `pnchisq`, `pnf`, `pnbeta`), measuring R's C implementations in M3.2 without
     maintaining a separate R runtime until M3.2 power-calculator conventions need R directly.
4. **Optional new targets (`numpyro 0.22.0`, `pingouin 0.7.0`).**
   - *Options*: Add locked environments in M3.1/M3.2/M3.3 (JAX-based distributions and
     SciPy-backed power calculators), or keep the current six pinned target libraries.

## 7. Verification Commands

```sh
uv run ruff check . && uv run ruff format --check .
uv run statcensus verify
uv run pytest -q
uv run statcensus report && git diff --exit-code results/
uv run --with matplotlib python scripts/make_figures.py
```
