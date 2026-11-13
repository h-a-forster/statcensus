# statcensus

A living, certified census of the distribution and special functions that statistical code
depends on. For each major library, release, precision (binary64, binary32, binary16,
bfloat16) and device (CPU, GPU) it counts how many results are **certified wrong**: provably
farther from the true value than the format's tolerance, where the true value is enclosed
by Arb ball arithmetic at the exact floating-point input. And it tracks whether the defects
get fixed.

It merges three earlier studies (certtables, strdcheck, statdrift) into one runner; see
[docs/origin.md](docs/origin.md).

## Scoreboard

Battery 1, certified tables. Every line below is copied from
[results/scoreboard.md](results/scoreboard.md), which also has the per-function and per-API
tables, battery 2 (NIST StRD), battery 3 (version drift), the GPU comparison and battery 4
(distribution objects); `tests/test_numbers.py` fails when a copy drifts.

<!-- scoreboard:headline -->

### What stands out

<!-- scoreboard:highlights -->

## Upstream outcomes

Built from `gh api` (read-only) by `statcensus upstream --refresh`.

<!-- scoreboard:upstream -->

## How it works

- **Vectors** ([docs/VECTORS.md](docs/VECTORS.md)): language-neutral CSV files under
  `vectors/statcensus-v2/`: function, exact input as C99 hex literals, a certified enclosure
  rounded outward to 40 digits, table version and a row hash; JSON schemas and a function
  registry under `schemas/`. Built by a python-flint (Arb) pipeline ported from certtables.
  Table v1 (25 digits) stays frozen beside it.
- **Targets** run in their own locked environments (`envs/`) through a runner command
  (`configs/targets.toml`) and write a results file (JSON Lines: one value per point and
  API, with any warnings); no target library is a dependency of the core. SciPy,
  statsmodels, PyTorch (CPU and CUDA), JAX and TensorFlow Probability through the Python
  runner; Distributions.jl through the Julia runner, under the official Julia build pinned
  and checksummed in `configs/`.
- **Estimands** ([docs/DESIGN.md](docs/DESIGN.md) section 1): the unit is one point through
  one API group (aliases merged); the primary table is per function and API; libraries are
  compared only on the functions they all cover, with intervals that resample points.
- **Batteries**: (1) certified tables; (2) NIST StRD; (3) version drift, scored as fixes,
  regressions, error and digit changes against battery 1; (4) distribution objects (stub:
  Normal).
- **`statcensus.stats`** ([docs/STATS.md](docs/STATS.md)): Holm, BH, Wilson, Clopper-Pearson,
  sign-flip test and cluster bootstrap, with the NaN and n = 0 contracts written once.

## Run it

Python with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --group dev
uv run pytest -q                       # tests, including the number check and the oracle sample
uv run statcensus verify               # vector files against their manifests
uv run statcensus report               # regenerate results/ from the committed raw results
```

A full rerun (several GB of environments; the GPU runs need CUDA and fail otherwise):

```sh
uv run statcensus envs                 # lock and sync every target environment (and Julia)
uv run statcensus run --gpu            # batteries 1, 3 and 4, and the GPU runs
uv run statcensus strd prepare         # fetch NIST StRD (checksummed), write references
uv run statcensus strd run --gpu       # battery 2
uv run statcensus upstream --refresh   # outcomes snapshot (read-only gh api)
uv run statcensus report
uv run statcensus quick                # newest releases vs the pinned ones, same platform
```

Each step resumes where it stopped. CI (`.github/workflows/ci.yml`) runs the tests, rebuilds
the summaries and fails on `git diff results/`; a weekly job runs the quick battery and
refreshes the outcomes.

## Licence

MIT. NIST StRD files are fetched from NIST and not redistributed.
