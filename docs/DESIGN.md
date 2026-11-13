# statcensus design

What is computed, why the references are proofs, how targets are run and scored, and what
each battery measures. `AGENTS.md` points here before any change to a formula, a set, a
tolerance or an estimand.

## 1. Question and estimands

How many digits of the distribution and special functions that statistical code depends on
are right, in each major library, at each release, in binary64 and binary32, on CPU and GPU;
and does it get fixed?

- **Grid census** (exact counts, no interval): per target, format, device and API, the
  number of evaluations on the declared grid that are certified wrong.
- **Domain failure rate**: on seeded log-uniform draws (`random`), the fraction certified
  wrong with a Clopper-Pearson 95% interval. The measure is heavy in the tails: it is a rate
  under that measure, not in everyday use.
- **Everyday-range measure**: on the `everyday` set (conventional degrees of freedom,
  arguments in the bulk, levels from 1e-10 to 0.999), the number certified wrong and the
  worst LRE. `Chi2(50).cdf(50)` is reported by name.
- **Drift** (battery 3): between adjacent releases of a chain, the evaluations that go from
  certified wrong to certified correct (fixes) and the reverse (regressions).
- **GPU**: for the same release and inputs, evaluations wrong on both devices, on the GPU
  only and on the CPU only.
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
the relative radius is at most 1e-22. A value certainly below `2^-1100` (far under the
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

Target relative width: 1e-20 (quantiles), so LRE bounds against a binary64 value are
essentially exact. Exact zeros (`G(x)` an exact zero ball, for example the normal median)
return the point itself. Quantiles outside `[2^-1100, 2^1100]` are not enclosed and are
listed in `vectors/<table>/MANIFEST.json` under `not_enclosed`; there `RootOutOfRange` means the sign of
`G` at the limit proves the quantile lies beyond it, so such a point has no finite binary64
answer (or only 0 or a subnormal) rather than an unknown one.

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
  bounds by a certified sign change of the binomial CDF, summed in ball arithmetic on the
  shorter side (`min(k + 1, n - k)` terms). It is the route `statcensus.stats` uses: the
  beta route takes minutes for one bound when `n` is large and `k` small (for example
  `k = 2`, `n = 10^4`), the sum milliseconds. A test checks that the two routes overlap. The
  vector files keep the beta route, so they stay identical to certtables v1.

## 3. Sets and the build

The sets, their measures and seeds are in `docs/VECTORS.md` section 1 and
`src/statcensus/sets.py`. `statcensus build` encloses every point in parallel worker
processes; the parent appends each finished row to `runs/build/<table>/<set>-<format>/rows.csv`
and fsyncs it, skips finished ids on rerun, records a proof that a quantile lies outside the
search range as final (`not_enclosed.jsonl`) and any other failure as retryable
(`errors.jsonl`). The vector file and its manifest entry are written only when every point
has a row or a final entry. On 20 cores the whole table takes about 25 minutes, almost all
of it in a few dozen beta and Clopper-Pearson points with large shapes.

Changing a set changes its point hash: publish a new table version.

## 4. Scoring

Ported from certtables DESIGN 4 with the binary32 rule added; the specification is
`docs/VECTORS.md` section 2. LRE bounds use strdcheck's LRE (vendored in `lre.py`):
`LRE_lo` is the LRE against the worst point of the enclosure. References below the smallest
normal number are scored by verdict only and left out of LRE minima. `ulps` is the distance
from the value to the nearer end of the enclosure in units in the last place of the format.

A certified-wrong verdict is a proof about the exact input and the declared tolerance, not
a judgement about whether a maintainer should care. Two known classes are certified wrong
but are conventions rather than defects, and are not filtered (yet: backlog):

- `ks.cdf` at `d` one rounding above `1/(2n)` (for example `n = 10`, `d = 0.05`): the
  exact double is just above the support edge, the true value is about 1e-166, and returning
  0 is wrong by the rule but harmless.
- Values a few ulps outside the tolerance (LRE 11 to 12): marginal; the census columns
  `lre_min` and `ulps_max` show them.

## 5. Targets and environments

No target library is a dependency of the core. Each target environment is a uv project
under `envs/<name>/` with a committed `uv.lock` (statdrift's approach: one project per
release, `exclude-newer` a week back, one thread, `PYTHONHASHSEED=0`). The core starts the
environment's interpreter with `-I` on `src/statcensus/targets/runner.py` and an adapter
file; the runner imports nothing from statcensus and writes the results file
(`docs/VECTORS.md` section 3). A watchdog in the parent (`envs.run_target`) kills a runner
that makes no progress for 180 s or that crashes, records `Timeout` or `Crash:<code>` for
the call in flight (the runner writes it to `<out>.pending` before each call) and restarts
after it.

Adapters (`src/statcensus/targets/adapters/`):

| Adapter | Formats, devices | APIs |
|---|---|---|
| `scipy_` | binary64 CPU (binary32 for StRD only) | `scipy.stats` distribution methods, `binomtest(...).proportion_ci`, `fisher_exact`, `wilcoxon`, `mannwhitneyu`, `kstwo` |
| `statsmodels_` | binary64 CPU | `proportion_confint(method='beta')`, `binom_test` tails; OLS for StRD |
| `torch_` | both formats; CPU and CUDA | `distributions.Normal/Chi2`, `special.ndtr/ndtri/gammainc/gammaincc` |
| `jax_` | both formats; CPU (GPU needs a CUDA jaxlib: Linux only) | every `jax.scipy.stats` method that exists in the release |
| `tfp_` | both formats; CPU | `Normal`, `StudentT`, `Chi2`, `Beta`, `Binomial` methods; Clopper-Pearson lower through `Beta.quantile` |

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
statdrift, which measured change, a change is scored against battery 1: a **fix** is
certified wrong before and certified correct after, a **regression** the reverse. Rows are
in `results/drift-changes.csv`.

## 8. GPU

The same release built for CUDA (from the PyTorch index; Windows CUDA wheels are not on
PyPI) runs the same vector files on the GPU. The comparison pairs CPU and GPU runs of the
same release, format and set. A CPU-versus-GPU differential oracle cannot see an error both
devices share; the certified oracle reports it in the "wrong on both" column.

## 9. Battery 4: distribution objects (stub)

One family so far: `Normal(loc, scale)` `log_prob`, `cdf` and `icdf` through the
frameworks' distribution objects at log-uniform `loc` and `scale`. To extend: add families to
`sets.objects_points` and their enclosures to `enclose._norm_loc_scale`'s neighbours.

## 10. Upstream outcomes

`configs/upstream.toml` lists the reports; `statcensus upstream --refresh` reads each with
`gh api` (read-only) into `results/upstream.json`. Outcome: closed as completed with a merged
PR or closing commit is *fixed*; open with an open cross-referenced PR is *fix proposed*.
The weekly CI job refreshes the snapshot and fails when an outcome changed.

## 11. Prior work

certtables DESIGN 6 covers interval methods (Wang and Kennedy 1994; Baharev, Schichl and Rev
2017), reliability audits (McCullough 1998; Knusel 1998; Almiron, Almeida and Miranda 2009),
maintainers' own mpmath tests, and the libm accuracy tables of Gladman, Innocente, Mather and
Zimmermann. The last is the model: a living cross-library comparison that maintainers act
on, but of libm functions, not distributions, and not ML frameworks. Deep-learning library
fuzzers compare CPU with GPU, which cannot see an error both share. A search on 2026-11-12
found no living, certified, cross-library census of distribution functions.
