# statcensus

A living, certified census of the distribution and special functions that statistical code
depends on. For each major library, release, precision (binary64, binary32) and device (CPU,
GPU) it counts how many results are **certified wrong**: provably farther from the true value
than the format's tolerance, where the true value is enclosed by Arb ball arithmetic at the
exact floating-point input. And it tracks whether the defects get fixed.

It merges three earlier studies (certtables, strdcheck, statdrift) into one runner; see
[docs/origin.md](docs/origin.md).

## First scoreboard (2026-11-13)

Battery 1, certified tables. Copied from [results/scoreboard.md](results/scoreboard.md),
which has the per-API tables, battery 2 (NIST StRD), battery 3 (version drift), the GPU
comparison and battery 4 (distribution objects).

| Target | Version | Format | Device | Grid wrong | Random wrong (95% CI) | Everyday wrong | Everyday worst LRE | Chi2(50).cdf(50) LRE |
|---|---|---|---|---|---|---|---|---|
| JAX | 0.12.0.1 | f32 | cpu | 5/702 | 4/2101 = 0.19% (0.05 to 0.49) | 6/684 | 2.7 | 5.8 |
| JAX | 0.12.0.1 | f64 | cpu | 11/710 | 12/2979 = 0.40% (0.21 to 0.70) | 3/684 | 11.8 | 14.7 |
| PyTorch | 2.15.0 | f32 | cpu | 11/1033 | 137/3100 = 4.42% (3.72 to 5.20) | 48/655 | 0.0 | 7.4 |
| PyTorch | 2.15.0 | f64 | cpu | 67/1041 | 663/3934 = 16.85% (15.70 to 18.06) | 122/655 | 1.7 | 9.2 |
| PyTorch | 2.15.0+cu132 | f32 | cuda | 11/1033 | 139/3100 = 4.48% (3.78 to 5.27) | 51/655 | 0.0 | 7.4 |
| PyTorch | 2.15.0+cu132 | f64 | cuda | 25/1041 | 641/3934 = 16.29% (15.15 to 17.49) | 68/655 | 1.7 | 12.1 |
| SciPy | 1.18.1 | f64 | cpu | 167/6365 | 503/9711 = 5.18% (4.75 to 5.64) | 30/3402 | 7.8 | 15.0 |
| statsmodels | 0.15.0 | f64 | cpu | 0/1114 | 0/2000 = 0.00% (0.00 to 0.18) | 0/184 | 14.1 | - |
| TFP | 0.25.0 (TF 2.21.0) | f32 | cpu | 79/2399 | 43/3142 = 1.37% (0.99 to 1.84) | 29/1878 | 0.0 | 5.7 |
| TFP | 0.25.0 (TF 2.21.0) | f64 | cpu | 166/3370 | 84/5329 = 1.58% (1.26 to 1.95) | 44/2009 | 0.0 | 14.7 |

"Wrong" means certified wrong at relative 1e-12 (binary64) or 5.4e-4 (binary32). The
random rate is under a log-uniform measure that is heavy in the tails; the everyday set is
conventional parameters and levels. LRE is the number of correct significant digits.
SciPy and statsmodels are run in binary64 only; statsmodels exposes only Clopper-Pearson and
binomial tails here.

What stands out:

- PyTorch's double `gammainc` keeps 9 digits at `Chi2(50).cdf(50)` on the CPU and 12 on
  CUDA: the single-precision pi of pytorch#204127 is in the CPU path only, and the CPU
  results have not changed from 2.5.1 to 2.15.0.
- SciPy 1.17 fixed 556 grid and everyday evaluations (t and F quantiles) and 1.18 another
  103 (`binomtest(...).proportion_ci`); `f.isf` still loses the upper tail (scipy#26692).
- PyTorch's `Normal.icdf` is `erfinv(2p - 1)`: in the default float32 it returns -inf at
  p = 1e-8 (true -5.612), while `special.ndtri` is right. Not reported upstream yet.
- TFP's `survival_function` falls back to `1 - cdf` (tfp#2040), which is wrong in the
  everyday range too.

## Upstream outcomes

Built from `gh api` (read-only) by `statcensus upstream --refresh`.

| Issue | Finding | Filed | Outcome | Time to close | Labels |
|---|---|---|---|---|---|
| scipy/scipy#26692 | `stats.f.isf` loses the upper tail (inf below q = 1.1e-16) | 2026-11-12 | open, fix proposed (PR #26696) | - | defect, scipy.stats |
| JuliaStats/Distributions.jl#2111 | `KSDist` cdf: missing power in `cdf_durbin` (33% off in the body) | 2026-11-09 | fixed (PR #2112), closed 2026-11-09 | 2.6 h | - |
| pytorch/pytorch#204127 | `special.gammainc`: single-precision pi in the asymptotic series (7 digits lost at Chi2(50).cdf(50)) | 2026-11-09 | open | - | - |
| jax-ml/jax#42458 | `gammainc`/`gammaincc` at large a: cancellation in the prefactor | 2026-11-09 | open | - | - |
| tensorflow/probability#2040 | `survival_function` falls back to `1 - cdf` for Chi2, Gamma, Beta, Binomial | 2026-11-09 | open | - | - |

## How it works

- **Vectors** ([docs/VECTORS.md](docs/VECTORS.md)): language-neutral CSV files under
  `vectors/statcensus-v1/`: function, exact input as C99 hex literals, a certified enclosure
  rounded outward to 25 digits, table version and a row hash. Built by a python-flint (Arb)
  pipeline ported from certtables.
- **Targets** run in their own locked environments (`envs/`) and write a results file
  (JSON Lines: one value per point and API); no target library is a dependency of the core.
  SciPy, statsmodels, PyTorch (CPU and CUDA), JAX and TensorFlow Probability so far.
- **Batteries**: (1) certified tables; (2) NIST StRD; (3) version drift, scored as fixes and
  regressions against battery 1; (4) distribution objects (stub: Normal).
- **`statcensus.stats`** ([docs/STATS.md](docs/STATS.md)): Holm, BH, Wilson, Clopper-Pearson,
  sign-flip test and cluster bootstrap, with the NaN and n = 0 contracts written once.

Design and proofs: [docs/DESIGN.md](docs/DESIGN.md).

## Run it

Python with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --group dev
uv run pytest -q                       # tests, including the number check
uv run statcensus verify               # vector files against their manifest
uv run statcensus report               # regenerate results/ from the committed raw results
```

A full rerun (several GB of environments; the GPU runs need CUDA and fail otherwise):

```sh
uv run statcensus envs                 # lock and sync every target environment
uv run statcensus run --gpu            # batteries 1, 3 and 4, and the GPU runs
uv run statcensus strd prepare         # fetch NIST StRD (checksummed), write references
uv run statcensus strd run --gpu       # battery 2
uv run statcensus upstream --refresh   # outcomes snapshot (read-only gh api)
uv run statcensus report
uv run statcensus quick                # newest releases vs the committed baseline
```

Each step resumes where it stopped. CI (`.github/workflows/ci.yml`) runs the tests, rebuilds
the summaries and fails on `git diff results/`; a weekly job runs the quick battery and
refreshes the outcomes.

## Licence

MIT. NIST StRD files are fetched from NIST and not redistributed.
