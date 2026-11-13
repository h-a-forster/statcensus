# AGENTS.md

What the code cannot show: how to verify, invariants, traps. Design and estimands are in
`docs/DESIGN.md`; the file formats in `docs/VECTORS.md`; the stats contracts in
`docs/STATS.md`. Open work is in `backlog.md` (gitignored).

## Verify

```sh
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run statcensus verify          # every vector file against MANIFEST.json and its points
uv run pytest -q                  # includes the number check (README rows, regeneration)
uv run statcensus report && git diff --exit-code results/
```

Full rerun, in order (each step resumes; finished files are skipped):

```sh
uv run statcensus build           # vectors, ~25 min on 20 cores; only if sets changed
uv run statcensus envs            # lock + sync every env under envs/ (several GB)
uv run statcensus run --gpu       # battery 1 (and GPU); drop --gpu without CUDA
uv run statcensus strd prepare && uv run statcensus strd run --gpu
uv run statcensus upstream --refresh   # read-only gh api
uv run statcensus report
uv run statcensus envs --clean    # delete the .venv folders afterwards
```

`statcensus quick` installs the newest releases under `runs/quick/` and exits 1 when any
verdict differs from the committed baseline.

## Invariants

- The core never imports a target library. Targets run under their own env's interpreter
  through `targets/runner.py` (standard library only, Python 3.9 syntax) and an adapter file.
  `CALL_MARK` must match in `runner.py` and `envs.py`.
- Nothing under `enclose/` may read a target; a reference must not depend on an
  implementation under test. A `certified` row is an enclosure, never an estimate.
- A changed point list is a new table version (`vectors.TABLE`), never an edit of v1.
  `test_identical_to_certtables_v1_sample` pins the grid and random rows to certtables v1.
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
  `.venv/Scripts/statcensus.exe`; use `uv run --no-sync` for a second command meanwhile.
- On some Windows machines Python's OpenSSL rejects NIST's valid certificate (it builds the
  chain to an expired root in the system store). `strd prepare` downloads with `curl`, which
  uses the OS TLS stack; integrity comes from the manifest SHA-256 either way.
- The CUDA torch build carries a local version (`2.15.0+cu132`); the GPU pairing matches on
  the release part.
- A `RootOutOfRange` in the build is a proof (the quantile lies beyond 2^1100), recorded as
  final in `not_enclosed`; any other build error is retried on the next run.
- Slow enclosures: Clopper-Pearson lower bounds with `k = 2` and `n >= 2000` and beta points
  with large shapes take minutes each through `beta_lower`; the build waits for them.
- TFP prints oneDNN notices; results are its default (oneDNN on) behaviour.
- Point ids round floats by `repr`, binary32 ids too (`0.10000000149011612`); `args` is the
  authoritative exact input.
