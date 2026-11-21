# AGENTS.md

What the code cannot show: how to verify, invariants, traps. Design and estimands are in
`docs/DESIGN.md`; the file formats in `docs/VECTORS.md`; the stats contracts in
`docs/STATS.md`. Open work is in `backlog.md` (gitignored).

## Verify

```sh
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run statcensus verify          # every vector file of every table against its MANIFEST
uv run pytest -q                  # number check (README rows and prose, regeneration),
                                  # schemas, sampled mpmath oracle
uv run statcensus report && git diff --exit-code results/
```

Full rerun, in order (each step resumes; finished files are skipped):

```sh
uv run statcensus build           # table v2 vectors, about 1 h on 20 cores; only if sets changed
uv run statcensus envs            # lock + sync every env (several GB); fetches the pinned Julia
uv run statcensus run --gpu       # battery 1 (and GPU); drop --gpu without CUDA
uv run statcensus strd prepare && uv run statcensus strd run --gpu
uv run statcensus upstream --refresh   # read-only gh api
uv run statcensus report
uv run statcensus envs --clean    # delete the .venv folders afterwards
```

`statcensus quick` installs the newest releases under `runs/quick/` and exits 1 when any
verdict differs from the committed baseline.

## Invariants

- The core never imports a target library. Targets run as the command of their runner
  (`configs/targets.toml` `[runners]`): `targets/runner.py` (standard library only, Python
  3.9 syntax) with an adapter file, or `targets/julia/runner.jl`. `CALL_MARK` must match in
  `runner.py`, `runner.jl` and `envs.py`. A results line must validate against
  `schemas/results-line.schema.json`; a new function goes into `schemas/functions.json`.
- Nothing under `enclose/` may read a target; a reference must not depend on an
  implementation under test. A `certified` row is an enclosure, never an estimate.
- A changed point list of an existing set is a new table version (`vectors.TABLES`,
  `sets.TABLE_SETS`), never an edit; a new set is a new file in the current table, and the
  MANIFEST entries of existing files never change (`tests/data/manifest-pins.json`). Register
  a set only together with its points: an empty set, once built, is frozen. v1 is frozen (its
  set definitions are pinned by MANIFEST point hashes; `test_identical_to_certtables_v1_sample`
  pins its rows to certtables v1); v2 is current.
  Every raw result is against the current table: after a new table, delete `results/raw/`
  and rerun.
- The value kind of a function (`schemas/functions.json`) decides how it is scored (the
  absolute floor for `probability` and `power`); never infer it from the function's name.
- Generated, never hand-edited: everything in `results/` except `raw/`, `strd/raw/`,
  `strd/reference.csv` and `upstream.json`, which are the inputs. README table rows are copied
  from `results/scoreboard.md`; a row written by hand must contain `(by hand)`.
- `results/raw/**/*.jsonl.gz` are gzipped with mtime 0 so reruns give identical bytes; a raw
  file is replaced only by deleting it and rerunning.
- Device requests never fall back silently: a `cuda` run without CUDA must fail.
- No pushes, no posting: upstream reports are drafted by people (JAX and SciPy ask for the
  reporter's own words). `gh` is used read-only.

## Traps

- Line endings: `.gitattributes` forces LF. Vector and manifest hashes are over bytes; a CRLF
  checkout would break `statcensus verify`.
- `uv run` re-syncs the project and fails on Windows while a background `statcensus` holds
  `.venv/Scripts/statcensus.exe`; use `uv run --no-sync` for a second command meanwhile (and
  `uv add --no-sync`, then `uv pip install` the locked version, to add a dependency).
- uv's managed Pythons can fail on Windows with os error 448 ("untrusted mount point") when
  their folder under `AppData/Roaming/uv/python` is a junction; `uv sync --python <a system
  Python 3.12>` works.
- Julia and its package depot live in the cache (`STATCENSUS_CACHE`, default
  `~/.cache/statcensus`), never in the repo; `statcensus envs` verifies the download against
  `configs/julia-<version>.sha256` (the official checksum file). Julia runs offline.
- PyTorch has no Half kernels for `gammainc`/`ndtri` on some devices: binary16 runs record
  error rows, which are findings, not failures.
- On some Windows machines Python's OpenSSL rejects NIST's valid certificate (it builds the
  chain to an expired root in the system store). `strd prepare` downloads with `curl`, which
  uses the OS TLS stack; integrity comes from the manifest SHA-256 either way.
- The CUDA torch build carries a local version (`2.15.0+cu132`); the GPU pairing matches on
  the release part.
- A `RootOutOfRange` in the build is a proof (the quantile lies beyond 2^1100), recorded as
  final in `not_enclosed`; any other build error is retried on the next run.
- Slow enclosures: beta points with large shapes take minutes each through `beta_lower`
  (and Clopper-Pearson in table v1, which keeps the beta route); the build waits for them.
- TFP prints oneDNN notices; results are its default (oneDNN on) behaviour.
- Point ids round floats by `repr`, binary32 ids too (`0.10000000149011612`); `args` is the
  authoritative exact input.
