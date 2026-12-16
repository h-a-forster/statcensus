# statcensus design

What is computed, why the references are proofs, how targets are run and scored, and what
each battery measures. `AGENTS.md` points here before any change to a formula, a set, a
tolerance or an estimand.

## 1. Question and estimands

How many digits of the distribution and special functions that statistical code depends on
are right, in each major library, at each release, in binary64 and binary32, on CPU and GPU;
and does it get fixed?

The unit is an **evaluation**: one point through one **API group**. APIs of one function in
one run that return the same result (bit-identical value, or the same error) at every point
where both are called form one group, labelled `a = b` (PyTorch's `distributions.Chi2.cdf`
is `special.gammainc`; until 2026-11-13 the census counted such a pair twice). APIs that
differ anywhere stay separate groups even where they agree.

- **Primary table: per function and API group.** Per target, format, device, function and
  group: grid wrong (exact count), random wrong with a Clopper-Pearson 95% interval (one
  evaluation per point and the draws are independent, so the interval is valid), everyday
  wrong and worst LRE. `results/functions.csv`.
- **Cross-library comparison: shared functions only.** Libraries cover different functions
  (SciPy every family; PyTorch and JAX the normal and chi-square; statsmodels only
  Clopper-Pearson), so a library's rate over all its functions measures its function mix as
  much as its accuracy. The headline compares, per format, the runs that cover at least
  three functions on the functions every one of them covers (computed from the data and
  printed under the table); narrower targets are listed as left out. Its random-set rate is
  the share of wrong evaluations; the API groups at one point share the point's difficulty,
  so the 95% interval is a percentile bootstrap that resamples points (clusters), not a
  binomial interval.
- **Domain failure rate**: the random set is seeded log-uniform draws, heavy in the tails:
  a rate under that measure, not in everyday use.
- **Everyday-range measure**: on the `everyday` set (table v2: conventional degrees of
  freedom up to 1000, |z| and |t| up to 5, levels 0.001 to 0.999), the number certified
  wrong and the worst LRE. `Chi2(50).cdf(50)` is reported by name.
- **Drift** (battery 3): between adjacent releases of a chain, per evaluation: fixes
  (certified wrong to certified correct), regressions (the reverse), changes into and out of
  an error and of undecided, and digit losses and gains (wrong in both, LRE down or up by a
  digit or more).
- **GPU**: for the same release and inputs, evaluations wrong on both devices, on the GPU
  only and on the CPU only, at the main and the tight tier, and the LRE of each device: a
  verdict that differs while both devices lose the same digits is a threshold effect.
- **Batteries 4 to 6**: distribution objects (`objects`, `dists`), noncentral distributions
  and power calculators (`noncentral`, `power`) and autodiff gradients (`grad`), each scored
  like battery 1 and reported per run, function and API group in its own scoreboard section
  (`census.BATTERIES` maps sets to batteries). Values that are not probabilities (log
  probabilities, powers, derivatives, sample sizes) are scored by their value kind in the
  registry (docs/VECTORS.md section 2).
- **StRD** (battery 2): LRE against NIST's certified values and the shortfall below the
  representation ceiling.

Rates describe the declared sets and nothing else.

## 2. Enclosures

Sections 2.1 to 2.5 are certtables' DESIGN (MIT, commit 134b0c9f19a8), unchanged in
substance: the code in `src/statcensus/enclose/` is a port of the same commit, and the
`grid` and `random` binary64 files reproduce all 16,087 non-group-sequential certtables v1
rows with identical bounds (checked 2026-11-13; a sample is in
`tests/data/certtables-v1-sample.csv`). Group-sequential boundaries were not ported.

### 2.1 Inputs are doubles

Every input parameter is the exact binary64 value an implementation receives: `p = 0.975`
means 0.97499999999999997780... The reference is the function at that exact input. This
matters at the last digit: the quantile of the double 0.975 rounds to 1.9599639845400538,
one unit in the last place below the familiar 1.959963984540054. Clopper-Pearson bounds use
`alpha / 2` as a double (halving is exact).

### 2.2 Ball arithmetic gives proofs

Arb (through python-flint 0.8.0, pinned; wheels for Windows, Linux and macOS, CPython
3.11-3.14) represents a real number as a ball `[m +/- r]` and every operation returns a ball
that contains the exact result for every input in the input balls. Its special functions
(`erfc`, `gamma_upper`, `beta_lower` with `regularized=1`, `erf`) carry rigorous error bounds
for their series, asymptotic expansions and transformations. So if the ball for `F(x) - p`
is entirely positive, `F(x) > p` is a theorem about the exact input, not an estimate.

Functions used (all inputs exact):

| family | CDF / SF |
|---|---|
| normal | `erfc(-x/sqrt 2)/2`, `erfc(x/sqrt 2)/2` |
| t | tail `I_{df/(df+x^2)}(df/2, 1/2)/2` for x > 0; the other side by `1 - tail`; exactly 1/2 at x = 0 |
| chi-square | SF `gamma_upper(k/2, x/2, regularized)`; CDF by the series below for x/2 <= k/2 + 1, else `1 - SF` |
| F | `I_{d1 x/(d1 x + d2)}(d1/2, d2/2)` and `I_{d2/(d2 + d1 x)}(d2/2, d1/2)` |
| beta | `I_x(a, b)` and `I_{1-x}(b, a)` |

One gap was found and closed: python-flint 0.8.0's `gamma_lower` returns non-finite or very
wide balls, and takes about a second, for large shape `s` near `z = s` (for example
`s = 5e5`, `z = 0.999 s`). The chi-square lower tail therefore uses the series
`P(s, z) = z^s e^-z / Gamma(s+1) * sum_k z^k / ((s+1)...(s+k))`, summed in ball arithmetic
until the remainder bound `t_N r / (1 - r)` with `r = z/(s+N+1) < 1` is below `2^-(prec+10)`
of the sum; the bound is added to the ball. A test checks `P + Q - 1` contains 0 against
Arb's `gamma_upper`.

A second gap: `beta_lower` can return nan up to the precision limit for an argument very
close to 1 (for example `f.cdf(4666.36; 1.81417, 772.678)`, whose SF is about 2.6e-417; the
ball is finite from 2048 bits). When no precision gives a finite ball, `continuous.value`
falls back to `1 - other tail` at 1024 bits, which is rigorous and accepted only if tight.

Precision: values are computed at 128 bits and recomputed at 256, 512 and 1024 bits until
the relative radius is at most 1e-22 (table v1) or 1e-42 (table v2, stored to 40 digits). A value certainly below `2^-1100` (far under the
smallest subnormal, 2^-1074) is stored as the enclosure `[0, 2^-1100]` with method suffix
`;below-2^-1100`: every binary64 implementation should return 0 or a subnormal there, and
exact digits would cost megabit rationals.

### 2.3 Quantiles: the monotonicity argument

For a strictly increasing `G(x) = CDF(x) - p` (or decreasing `SF(x) - q`), if the ball of
`G(a)` is entirely negative and that of `G(b)` entirely positive, then the unique root lies
in `(a, b)`. `certified_root` (in `enclose/arbutil.py`) works only with exact dyadic points:

1. From a starting point (1 for quantiles; never a SciPy value, so the digits of the
   reference do not depend on an implementation under test) it expands outwards, 4x per step
   and 2^16x after 30 steps, and geometrically towards a domain bound (0 for chi-square, F
   and beta), until both signs are certified.
2. It narrows the bracket by Illinois (secant on ball midpoints) steps, a bisection
   fallback after three same-side steps, and geometric bisection while the bracket spans
   more than a factor of 4. Every new point replaces an end only after its sign is
   certified, so the bracket stays certified at every step.
3. When a point is undecided (the ball contains 0), it is re-evaluated at twice the
   precision while that keeps shrinking the ball; if it stays undecided the point is within
   the resolution of `G`, and the search probes windows around it growing 4x from a quarter
   of the target width, keeping the closest certified points.

The starting point cannot affect soundness, only speed and the exact bracket endpoints.

Target relative width: 1e-20 (table v1) or 1e-42 (table v2), so LRE bounds against a
binary64 value are essentially exact. Bracket points are dyadic with 120 (v1) or 160 (v2)
mantissa bits; the attainable width is about 2^-bits, which is why v2 needed more bits. Exact zeros (`G(x)` an exact zero ball, for example the normal median)
return the point itself. Quantiles outside `[2^-1100, 2^1100]` are not enclosed and are
listed in table v1's `MANIFEST.json` under `not_enclosed`; there `RootOutOfRange` means the
sign of `G` at the limit proves the quantile lies beyond it, so such a point has no finite
binary64 answer (or only 0 or a subnormal) rather than an unknown one. Table v2 turns each
such proof into a row (`[0, 2^-1100]`, `[2^1100, inf]` or `[-inf, -2^1100]`), so the 353
points v1 left unscored, the deep tails where libraries fail, are scored.

### 2.4 Clopper-Pearson

The lower bound for `k` successes in `n` trials solves `P(X >= k | p) = alpha/2`, the beta
quantile `ppf(alpha/2; k, n-k+1)`; the upper bound solves `P(X <= k | p) = alpha/2`, the beta
inverse survival function `isf(alpha/2; k+1, n-k)`. The bounds are exactly 0 for `k = 0`
and 1 for `k = n`. Closed forms checked by tests: for `k = n` the lower bound is
`(alpha/2)^(1/n)`.

### 2.5 Exact rational results

No rounding at all: integer arithmetic in Python and FLINT.

- Binomial tails at the exact double `p = m / 2^e`: `sum_i C(n,i) m^i (2^e - m)^(n-i) / 2^(e n)`.
- Fisher's exact test on a 2x2 table with both margins fixed: `less` = `P(X <= a)`,
  `greater` = `P(X >= a)`, `two-sided` = sum over tables whose probability is at most the
  observed one, compared exactly. (SciPy compares with a relative slack of 1e-7 to catch
  ties lost to rounding; exact comparison needs none, so the two agree unless two tables
  differ in probability by less than 1e-7 relative.)
- Wilcoxon signed-rank: counts of subsets of `{1..n}` by sum; p-values `P(W+ >= w)`,
  `P(W+ <= w)`, two-sided `min(1, 2 min(...))`.
- Mann-Whitney U: coefficients of the Gaussian binomial `[m+n choose m]_q`, built by
  multiplying by `(1 - q^(n+i))` and dividing by `(1 - q^i)` exactly; p-values as above.
- One-sample two-sided Kolmogorov-Smirnov `P(D_n <= d)` at the exact double `d`: Durbin's
  matrix formula (Marsaglia, Tsang and Wang 2003) with an exact `fmpq_mat` power for
  `d < 1/2`; for `d >= 1/2` the two one-sided events are disjoint and
  `P(D_n >= d) = 2 P(D_n^+ >= d)` with the Birnbaum-Tingey sum. Tests check that both formulas
  give the same rational where both apply. Durbin matrices above dimension 121 are refused;
  the grid keeps `n d <= 30` below `d = 1/2` (n up to 100).

Exact rows store outward-rounded 25-digit decimals and the SHA-256 of `numerator/denominator`
(hex) so a recomputation can be checked bit for bit.

### 2.6 New here

- **Binary32.** A binary32 call receives a different number, so binary64 enclosures say
  nothing about it. Binary32 rows are enclosed afresh at the exact binary32 input with the
  same code (`docs/VECTORS.md` section 1, Sets, gives the dropping rule).
- **Normal(loc, scale)** (battery 4): `cdf` is `Phi` of the exact rational `(x - loc)/scale`
  as a ball; `logpdf` is `-z^2/2 - log(scale) - log(2 pi)/2` in ball arithmetic; `ppf` is
  `loc + scale * [lo, hi]` of the standard normal quantile's bracket, exact in rationals.
- **Clopper-Pearson by binomial sums.** `continuous.clopper_pearson_sum` encloses the same
  bounds by a certified sign change of the binomial CDF. `binom_cdf_ball` sums the tail
  away from the mode, starting at its largest term `C(n, i) p^i q^(n-i)` (`arb.bin_uiui`):
  below the mode P(X <= k) downward from `i = k`, otherwise `1 - P(X > k)` upward from
  `i = k + 1`. There the term ratio `r` is below 1 and falls, so after a term `t` the rest is
  at most `t r / (1 - r)`; summation stops when that is below `2^-(prec+10)` of the sum and
  the bound is added to the ball. The search starts from a float guess (bisection on the
  same sums in floating point) with a first step of 1e-9 of it; the guess affects only the
  speed. It is the route `statcensus.stats` and table v2 use: the beta route takes minutes
  for one bound when `n` is large and `k` small (`k = 2`, `n = 10^4`); the sum takes
  milliseconds, and 0.14 s for `k = 50000, n = 100000` (17 to 30 s before 2026-11-13, when
  it summed every term of the shorter side and built `C(n, k)` exactly in Python). A test
  checks that the two routes overlap. Table v1 keeps the beta route, identical to
  certtables v1.

## 3. Sets and the build

The sets, their measures and seeds are in `docs/VECTORS.md` section 1 and
`src/statcensus/sets.py` (per table: v1's definitions are frozen and pinned by their
MANIFEST point hashes). A test samples rows of every committed file and checks them against
mpmath at 60 digits, an independent implementation (`tests/test_oracle.py`). `statcensus build` encloses every point in parallel worker
processes; the parent appends each finished row to `runs/build/<table>/<set>-<format>/rows.csv`
and fsyncs it, skips finished ids on rerun, records a proof that a quantile lies outside the
search range as final (`not_enclosed.jsonl`) and any other failure as retryable
(`errors.jsonl`). The vector file and its manifest entry are written only when every point
has a row or a final entry. On 20 cores table v1 took about 25 minutes and table v2 (49,563
points at 40 digits) about an hour, half of it in a few dozen beta points with large shapes.

Changing a set changes its point hash: publish a new table version. Adding a set does not:
sets are append-only within a table (docs/VECTORS.md, Table versions).

## 4. Scoring

Ported from certtables DESIGN 4 with the lower-format rules, the tight tier and the
range rules added; the specification is `docs/VECTORS.md` section 2. The binary32 tolerance
keeps binary64's number of ulps (about 4,500, so about 3.3 of binary32's 7.2 digits): it
counts gross failures, not ulp-level accuracy, and two devices that both lose about 3.5
digits can land on either side of it. The tight tier (relative 2^(2-p), 2 to 4 ulps) is
reported next to it. LRE bounds use strdcheck's LRE (vendored in `lre.py`):
`LRE_lo` is the LRE against the worst point of the enclosure. References below the smallest
normal number are scored by verdict only and left out of LRE minima. `ulps` is the distance
from the value to the nearer end of the enclosure in units in the last place of the format.

A certified-wrong verdict is a proof about the exact input and the declared tolerance, not
a judgement about whether a maintainer should care. Two known classes are certified wrong
but are conventions rather than defects, and are not filtered yet:

- `ks.cdf` at `d` one rounding above `1/(2n)` (for example `n = 10`, `d = 0.05`): the
  exact double is just above the support edge, the true value is about 1e-166, and returning
  0 is wrong by the rule but harmless.
- Values a few ulps outside the tolerance (LRE 11 to 12): marginal; the census columns
  `lre_min` and `ulps_max` show them.

## 5. Targets and environments

No target library is a dependency of the core. Each Python target environment is a uv
project under `envs/<name>/` with a committed `uv.lock` (statdrift's approach: one project
per release, `exclude-newer` a week back, one thread, `PYTHONHASHSEED=0`). The interface is
language-neutral: an env names a runner (`configs/targets.toml` `[runners]`), a command
template that statcensus fills in and extends with the common arguments; the runner writes
the results file (`docs/VECTORS.md` section 3). The Python runner
(`src/statcensus/targets/runner.py`, `-I`, standard library only) loads an adapter file; the
Julia runner (`src/statcensus/targets/julia/runner.jl`) runs under the official Julia build
pinned by the env (`julia = "1.13.3"`), downloaded once from julialang-s3, checked against
`configs/julia-1.13.3.sha256` (the official checksum file) and kept in the cache outside the
repo (`STATCENSUS_CACHE`, default `~/.cache/statcensus`), with the env's committed
`Manifest.toml` instantiated into a depot there. A watchdog in the parent
(`envs.run_target`) kills a runner that makes no progress for the env's `call_timeout`
(180 s; 60 s for Julia, where a `cquantile(FDist)` call can hang) or that crashes, records
`Timeout` or `Crash:<code>` for the call in flight (the runner writes it to `<out>.pending`
before each call) and restarts after it. Warnings a call emits go to the row's `warnings`.

Adapters (`src/statcensus/targets/adapters/`):

| Adapter | Formats, devices | APIs |
|---|---|---|
| `scipy_` | binary64 CPU (binary32 for StRD only) | `scipy.stats` distribution methods (log methods included), `special.log_ndtr`, the new infrastructure (`stats.Normal`, `stats.Binomial`, `stats.make_distribution` of t, chi2, F, beta, gamma, expon, cauchy, laplace), `binomtest(...).proportion_ci` (given the level itself, table v2), `fisher_exact`, `wilcoxon`, `mannwhitneyu`, `kstwo` |
| `statsmodels_` | binary64 CPU | `proportion_confint(method='beta')`, `binom_test` tails; OLS for StRD |
| `torch_` | all four formats; CPU and CUDA | `distributions.Normal/Chi2`, `special.ndtr/ndtri/gammainc/gammaincc/log_ndtr`; battery 4: `log_prob` of StudentT, Chi2, FisherSnedecor, Beta, Gamma, Binomial, Poisson; `cdf`/`icdf` of Gamma, Exponential, Cauchy, Laplace where defined |
| `jax_` | all four formats; CPU (GPU needs a CUDA jaxlib: Linux only) | every `jax.scipy.stats` method that exists in the release |
| `tfp_` | all four formats; CPU | `Normal`, `StudentT`, `Chi2`, `Beta`, `Binomial`, `Gamma`, `Exponential`, `Cauchy`, `Laplace`, `Poisson` methods (`log_cdf`, `log_survival_function`, `log_prob` included); Clopper-Pearson lower through `Beta.quantile` |
| Julia runner, `distributionsjl` | binary64 CPU | Distributions.jl `cdf`, `ccdf`, `quantile`, `cquantile`, `logpdf`, `logcdf`, `logccdf` of Normal, TDist, Chisq, FDist, Beta, Gamma, Exponential, Cauchy, Laplace, Binomial, Poisson, Hypergeometric (Fisher one-sided), KSDist; Clopper-Pearson through Beta quantiles |

Device requests never fall back: a `cuda` run on a machine without CUDA exits with an error
before the first call.

## 6. Battery 2: NIST StRD

Ported from strdcheck (MIT, commit 9d065b48b206): manifest, fetcher (NIST only, SHA-256
checked), parser and exact rational references. Univariate (mean, sd) and linear regression
(coefficients; statsmodels also standard errors, residual SD and R^2). The StRD files are
not committed; `statcensus strd prepare` fetches them into `.cache/strd`, writes the task
file for the runners and the committed `results/strd/reference.csv` (certified string, cap,
and the representation ceilings: the LRE of the exact statistic of the data rounded to
binary64 and to binary32). Scoring needs only that file. The shortfall is
`max(0, ceiling - LRE)`: digits the library lost beyond what the format forces. StRD measures
numerical stability; no result there is claimed as a bug.

## 7. Battery 3: drift

Chains of releases in `configs/targets.toml` (`[[chains]]`), each sharing a toolchain (Python
and fixed pins, as in statdrift), run on the `grid` and `everyday` binary64 sets. Unlike
statdrift, which measured change, a change is scored against battery 1, per evaluation
(APIs merged where they are aliases in both releases): a **fix** is certified wrong before
and certified correct after, a **regression** the reverse; changes into and out of an error
and into and out of undecided are counted apart, and so are digit losses and gains within
"wrong" (LRE down or up by a digit or more), which a wrong/correct count cannot see. Rows
are in `results/drift-changes.csv`.

**The quick battery** (`statcensus quick`, weekly in CI) runs the newest release of each
library, published at least a week before and locked with `exclude-newer`, against the
pinned release run on the same platform: the committed census runs when they were made on
this platform, otherwise the pinned release is run here first (CI is Linux; the census was
made on Windows). A verdict change whose value moved by at most 16 ulps is listed as
marginal (tolerance-boundary noise) and does not fail the job; a library that fails is one
row of the report, not the end of it.

## 8. GPU

The same release built for CUDA (from the PyTorch index; Windows CUDA wheels are not on
PyPI) runs the same vector files on the GPU, in all four formats. The comparison pairs CPU
and GPU runs of the same release, format and set, per evaluation, by verdict at both tiers
and by LRE: `results/gpu-differences.csv` lists every verdict difference and every LRE gap
of a digit or more. A CPU-versus-GPU differential oracle cannot see an error both devices
share; the certified oracle reports it in the "wrong on both" column. On 2026-11-13 a
binary32 `Normal.cdf(-4)` was called a CUDA-only error; both devices lose about 3.5 digits
(LRE 3.56 and 3.17) and the tolerance falls between them, so it was a threshold effect.

## 9. Battery 4: distribution objects

The `objects` stub (`Normal(loc, scale)` `log_prob`, `cdf` and `icdf` at log-uniform `loc`
and `scale`) is frozen; the `dists` set (`sets.dists_points`) repeats its rows under the
same ids and adds the log-tail census and more families. References are in
`enclose/objects.py`:

- **Log tails** (`logcdf`, `logsf` of norm, t, chi2, f, beta, gamma): the log of battery 1's
  CDF/SF ball, never the `[0, 2^-1100]` shortcut. Arb exponents are unbounded, so a log tail
  is a real number with relative digits even where the probability underflows every format
  (`t.logsf(df=1e6;x=1e5)` is about -4.6e6, the probability about 10^-2000000). When the
  probability is above 1/2 the log is `log1p(-Q)` of the other tail, which keeps relative
  digits near 0. A log value certainly within 2^-1100 of 0 is stored as `[-2^-1100, 0]`
  (method suffix `;within-2^-1100-of-0`): every format rounds it to 0 or a subnormal, and
  its exact endpoints would be megabit rationals. From |x| = 1e6 the normal tail uses the
  asymptotic series of erfc (DLMF 7.12.1) with the remainder bounded by the first omitted
  term (DLMF 7.12(ii)), because Arb's erfc has no finite ball at x = 1e10; a test checks the
  two routes overlap where both work.
- **Log densities**: closed forms in ball arithmetic (`lgamma`, `log1p`), escalating
  precision until the ball is tight, so the `lgamma` difference of `t.logpdf` at df = 1e10
  does not cancel.
- **Gamma(shape, scale)**: the chi-square code at `x / scale`; quantiles are the unit-scale
  root times the scale. Scales of gamma and the exponential are powers of two, so `x / scale`
  is exact and an API that takes the rate `1/scale` (PyTorch, TFP) receives the same number.
- **Exponential, Cauchy, Laplace**: closed forms (`expm1`, `atan` of `-1/z` below 0,
  `log1p`); quantiles in closed form (`-cot(pi p)` for the Cauchy lower half), no root search.
- **Binomial and Poisson log pmfs**: `log C(n, k) + k log p + (n - k) log1p(-p)` at the exact
  double `p`, and `k log mu - mu - lgamma(k + 1)`.

Tests check identities rather than restating the formulas: `exp(logcdf) + exp(logsf) - 1`
contains 0; gamma with scale 2 is chi-square; the exponential is gamma with shape 1; Cauchy
is t with df 1; `cdf(ppf(p))` contains `p`; the binomial log pmf matches the exact rational
pmf; and a seeded sample of every file against mpmath at 60 digits.

## 10. Upstream outcomes

`configs/upstream.toml` lists the reports; `statcensus upstream --refresh` reads each with
`gh api` (read-only) into `results/upstream.json`. Outcome: closed as completed with a merged
PR or closing commit is *fixed*; open with an open cross-referenced PR is *fix proposed*.
The weekly CI job refreshes the snapshot and fails when an outcome changed: the fetch date
is only in `upstream.json` and in the scoreboard's `Snapshot of` line (ignored by the
diff), never in `summary.json`, which holds the outcome rows.

## 11. Prior work

certtables DESIGN 6 covers interval methods (Wang and Kennedy 1994; Baharev, Schichl and Rev
2017), reliability audits (McCullough 1998; Knusel 1998; Almiron, Almeida and Miranda 2009),
maintainers' own mpmath tests, and the libm accuracy tables of Gladman, Innocente, Mather and
Zimmermann. The last is the model: a living cross-library comparison that maintainers act
on, but of libm functions, not distributions, and not ML frameworks. Deep-learning library
fuzzers compare CPU with GPU, which cannot see an error both share. A search on 2026-11-12
found no living, certified, cross-library census of distribution functions.
