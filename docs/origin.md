# Origin

statcensus merges three earlier repositories into one living census, as proposed by a
portfolio audit on 2026-11-12 (project "P2"):

- **certtables** (v0.1.0, commit 134b0c9f19a8): Arb enclosures, the grid and random draws,
  the verdict rule. Ported as `enclose/`, `points.py`, `lre.py`, `score.py`.
- **strdcheck** (v0.1.0, commit 9d065b48b206): the NIST StRD manifest, fetcher, parser and
  exact references. Ported as `strd/`.
- **statdrift** (v0.1.0, commit 45dc478c856d): one locked uv project per release, the
  hang and crash watchdog, the number check in CI. Ported as `envs.py` and
  `tests/test_numbers.py`.

All three are MIT and by the same author; the code was copied and adapted, not depended on.

## Why one census

One day of checking PyTorch, JAX, TensorFlow Probability and Distributions.jl against
certified Arb enclosures (2026-11-09) found a new defect in each:

| Library | Finding | Report |
|---|---|---|
| PyTorch 2.15.0 | single-precision pi inside the double `gammainc` asymptotic series: 7 digits lost at `Chi2(50).cdf(50)` | pytorch#204127 |
| JAX 0.12.0.1 | `gammainc`/`gammaincc` at large a: cancellation in the prefactor `a log x - x - lgamma(a)`; severe in the default float32 (`chi2.sf(1e6, 1e6)` = 0.4335, true 0.4998) | jax#42458 (asked whether a duplicate of #41201) |
| TFP 0.25.0 | `survival_function` falls back to `1 - cdf` for Chi2, Gamma, Beta and Binomial | tfp#2040 |
| Distributions.jl 0.25.134 | `KSDist` cdf missing a power in `cdf_durbin`: up to 33% off in the body | Distributions.jl#2111, fixed 2 h 35 min after filing |

SciPy's `f.isf` tail loss (scipy#26692) followed on 2026-11-12. The study's minimal repros
and root-cause scripts are in `repros/2026-11-09-four-libraries/`; its Distributions.jl
environment (the same Manifest.toml) is the census target `envs/distributionsjl-0.25.134/`,
run by `src/statcensus/targets/julia/runner.jl` on the results-file contract since
2026-11-13.

Real findings from that study without a report: torch `Normal.icdf` (computed as
`erfinv(2p - 1)`, -inf below p = 1e-16; `special.ndtri` is right); Distributions.jl F
quantile and F tail (StatsFuns), a `cquantile(FDist)` hang, chi-square and tiny-p beta
failures (SpecialFunctions); TFP `StudentT.quantile` and `Beta.quantile` at tiny p and
float32 `StudentT.cdf` NaN.

## Gap

The model is Zimmermann et al.'s "Accuracy of Mathematical Functions", a living libm
comparison that maintainers act on. It covers elementary functions, not distributions, and
not ML frameworks. Other work is one-family or one-library (noncentral t tails across
MATLAB, R, SAS, Boost and Mathematica, arXiv 1306.5294; SciPy's one-sided KS, arXiv
1802.06966; Boost's own pages). Deep-learning fuzzers compare CPU with GPU, which cannot see
a bug both share. No living, certified, cross-library census of distribution functions was
found on 2026-11-12.

## Filing etiquette learned so far

| Project | Policy (as read 2026-11-09 to 11-12) |
|---|---|
| PyTorch | AI help allowed if disclosed and kept in a labelled section; a person must understand and own the issue |
| JAX | do not let AI speak for you in discussions (translation and grammar only); no autonomous PRs |
| SciPy | the prose must be the reporter's own words; tables, code and version output can be pasted |
| TFP | no AI section; open an issue before a non-trivial PR; last release 2024-11, so fixes reach users slowly |
| Distributions.jl | no policy of its own; the Julia community norm asks for disclosure of substantive AI help |

The census drafts nothing and posts nothing; a person files.

## What would kill it

The owner's time, not compute: JAX and SciPy want human-written reports, about 15 minutes
each. Second risk: the yield dries up after the first pass and the census becomes a
regression monitor, which is still worth keeping.
