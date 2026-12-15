# Milestone 3.2: Noncentral Distributions & Statistical Power Calculators (Battery 5)

Summary of the M3.2 Battery 5 (`noncentral` and `power`) census on table `statcensus-v2`
(`binary64`, CPU). All counts and accuracy figures below come directly from the committed raw
runs and generated summaries under `results/` (`results/scoreboard.md`, `results/census.csv`,
`results/wrong.csv`, `results/summary.json`).

## 1. Reference Enclosures & Append-Only Vector Sets

- **Certified Arb enclosures (`src/statcensus/enclose/noncentral.py`, zero target imports)**:
  - **`ncx2` (`cdf`, `sf`, `ppf`, `isf`)**: Poisson mixture over central chi-square using
    cancellation-free positive recurrences (downward for `P(s - 1, z) = P(s, z) + d_{s-1}`,
    upward for `Q(s + 1, z) = Q(s, z) + d_s`) with rigorous geometric tail bounds on both ends.
  - **`ncbeta` (`cdf`, `sf`) & `ncf` (`cdf`, `sf`, `ppf`, `isf`)**: Poisson mixture over
    regularised incomplete beta `I_y(a + j, b)` (downward) and `I_{1-y}(b, a + j)` (upward),
    evaluating `arb.beta_lower` on the fast side of the median (`y <= (a + 1)/(a + b + 2)`) and
    computing `1 - y = dfd / (dfn * x + dfd)` directly for `ncf` to avoid cancellation.
  - **`nct` (`cdf`, `sf`, `ppf`, `isf`)**: Lenth's AS 243 decomposition for `x > 0` with symmetry
    `F(x; df, nc) = SF(-x; df, -nc)` for `x < 0`. For `nc >= 0` both `CDF` and `SF` are strictly
    positive sums; for `nc < 0` and `x > 0`, the exact bound `SF(x; df, nc) < Phi(nc)` certifies
    `[0, 2^-1100]` whenever `Phi(nc) < 2^-1100` (`|nc| >= 39`), and escalating precision up to
    4096 bits resolves cancellation for `|nc| < 39`.
  - **Quantiles**: `arbutil.certified_root` on the strictly monotone CDF/SF (with `nc <= 1e4`
    declared range and `df <= 100` for large-`|nc|` `nct` quantiles to avoid the slow
    large-shape `beta_lower` corner).
  - **Power calculators (`ttest1`, `ttest2`, `ztest1`, `ztest2`, `anova`, `ftest`, `gof`)**:
    monotone composition of certified noncentral/normal tails evaluated at the exact dyadic
    endpoints of tightened certified critical-value brackets (`t.isf`/`ppf`, `norm.isf`/`ppf`,
    `f.isf`, `chi2.isf`), with `value_kind = "power"` in `schemas/functions.json` (scored with
    the probability floor).
- **Independent verification (`tests/test_enclose.py`, `tests/test_oracle.py`)**:
  - Exact `ncx2` `df = 1` closed form `Phi(sqrt(x) - sqrt(nc)) - Phi(-sqrt(x) - sqrt(nc))`.
  - `nc = 0` exact overlap with central `chi2`, `f`, `t`, `beta` rows (CDF, SF, and quantiles).
  - `CDF + SF - 1` contains `0` across all four noncentral families (including `nc < 0`, `x < 0`).
  - Independent `acb.integral` chi-mixture quadrature cross-check for `nct` on 9 diverse points
    with rigorous lower/upper truncation tail bounds.
  - `es = 0` power contains `alpha` across all 7 calculators, plus the exact
    `anova.power(es, n, k, alpha) == ftest.power(es, k - 1, n - k, ncc=1, alpha)` identity.
  - 60-digit `mpmath` oracle checks across all 21 new functions (`mpmath.nsum` for `ncx2`/`ncf`/
    `ncbeta`, scaled `mpmath.quad` over the chi-mixture for `nct`, and bisected critical values
    for power), plus sampled checks over every committed vector file.
- **Append-only `statcensus-v2` sets (`tests/data/manifest-pins.json`)**:
  All 22 pre-M3 MANIFEST entries remain pinned and untouched. Battery 5 appends two binary64
  files with 0 build errors and 0 `not_enclosed` rows:
  - `noncentral-binary64.csv`: **4,770 rows** (14 functions; grid, deep tails, named repros,
    seeded random draws `20261121:noncentral`).
  - `power-binary64.csv`: **2,858 rows** (7 functions; grid across `alpha` down to `5e-8`,
    negative `es`, `es * sqrt(n) > 37.62`, named repros, seeded random draws `20261121:power`).
  - Total: **7,628 certified 40-digit vector rows**.

## 2. Visual Summary

![Battery 5 noncentral distributions and statistical power calculators](figures/m3-noncentral-power.png)

*Regenerated from `results/` via `uv run --with matplotlib python scripts/make_figures.py`
(300 DPI, Okabe-Ito palette).*

## 3. Battery 5 Census Results (`binary64`, CPU)

Evaluations merge bit-identical API aliases per run (`results/scoreboard.md` Battery 5 section).

### Noncentral Distributions (`noncentral` set)

| Target | Function | API group | Wrong / Scored | Wrong % | Errors | Worst LRE | Primary failure mode |
|---|---|---|---|---|---|---|---|
| SciPy 1.18.1 | `ncx2.cdf` | `special.chndtr` | 0/417 | 0.0% | 0 | 14.3 | — |
| SciPy 1.18.1 | `ncx2.cdf` | `stats.ncx2.cdf` | 0/417 | 0.0% | 0 | 13.7 | — |
| SciPy 1.18.1 | `ncx2.sf` | `stats.ncx2.sf` | 0/418 | 0.0% | 0 | 12.6 | — |
| SciPy 1.18.1 | `ncx2.ppf` | `special.chndtrix` | 0/168 | 0.0% | 0 | 13.5 | — |
| SciPy 1.18.1 | `ncx2.ppf` | `stats.ncx2.ppf` | 0/168 | 0.0% | 0 | 13.5 | — |
| SciPy 1.18.1 | `ncx2.isf` | `stats.ncx2.isf` | 0/169 | 0.0% | 0 | 12.9 | — |
| SciPy 1.18.1 | `ncf.cdf` | `special.ncfdtr = stats.ncf.cdf` | 0/457 | 0.0% | 0 | 12.5 | — |
| SciPy 1.18.1 | `ncf.ppf` | `special.ncfdtri = stats.ncf.ppf` | 0/174 | 0.0% | 0 | 12.9 | — |
| SciPy 1.18.1 | `ncf.sf` | `stats.ncf.sf` | **47/461** | **10.2%** | 0 | **0.0** | All 47 `nc=0` return negative `-f.cdf` (`scipy#26188`) |
| SciPy 1.18.1 | `ncf.isf` | `stats.ncf.isf` | **23/173** | **13.3%** | **1** | **0.0** | Deep upper tail `p <= 1e-10`; 1 `OverflowError` |
| SciPy 1.18.1 | `nct.cdf` | `special.nctdtr = stats.nct.cdf` | **15/571** | **2.6%** | 0 | **0.0** | 5 `NaN` (`scipy#25470`); 10 at `~1e-17` floor |
| SciPy 1.18.1 | `nct.sf` | `stats.nct.sf` | **20/563** | **3.6%** | 0 | **0.0** | `~1e-17` floor (17 rows) + 3 collapses to `0.0` |
| SciPy 1.18.1 | `nct.ppf` | `special.nctdtrit = stats.nct.ppf` | **6/242** | **2.5%** | 0 | **0.0** | Deep lower tail (`p <= 1e-10`, `df >= 100`) |
| SciPy 1.18.1 | `nct.isf` | `stats.nct.isf` | **13/248** | **5.2%** | 0 | **0.0** | Deep upper tail (`p <= 1e-10`) |
| TFP 0.25.0 | `ncx2.cdf` | `NoncentralChi2.cdf` | **85/417** | **20.4%** | 0 | **0.0** | 12 underflows to `0.0`; series truncation at large `nc` |
| TFP 0.25.0 | `ncx2.sf` | `NoncentralChi2.survival_function` | **142/418** | **34.0%** | 0 | **0.0** | 21 collapses to `0.0` (`1 - cdf`, `tfp#2040`) + `cdf` error |
| TFP 0.25.0 | `ncx2.ppf` | `NoncentralChi2.quantile` | **72/168** | **42.9%** | 0 | **0.0** | Deep-tail inaccuracy + slowness (`tfp#1642`) |

*Coverage note: `Distributions.jl` (which routes `NoncentralT`, `NoncentralChisq`, `NoncentralF`,
and `NoncentralBeta` through `StatsFuns` -> `Rmath`) was not run here because no Julia runtime
is installed in this environment. Its Battery 5 rows remain pending for a Julia-equipped run.*

### Statistical Power Calculators (`power` set, statsmodels 0.15.0)

| Function | API group | Wrong / Scored | Wrong % | `NaN` | `0.0` collapse | Worst LRE |
|---|---|---|---|---|---|---|
| `ttest1.power` | `TTestPower.power = tt_solve_power` | **146/472** | **30.9%** | **39** | **9** | **0.0** |
| `ttest2.power` | `TTestIndPower.power = tt_ind_solve_power` | **184/526** | **35.0%** | **47** | **7** | **0.0** |
| `anova.power` | `FTestAnovaPower.power` | **91/330** | **27.6%** | 0 | 0 | **8.6** |
| `ftest.power` | `FTestPower.power = ftest_power` | **68/210** | **32.4%** | 0 | 0 | **8.6** |
| `gof.power` | `GofChisquarePower.power` | 0/480 | 0.0% | 0 | 0 | 14.8 |
| `ztest1.power` | `NormalIndPower.power(ratio=0) = normal_power` | 0/300 | 0.0% | 0 | 0 | 13.2 |
| `ztest2.power` | `NormalIndPower.power = zt_ind_solve_power` | 0/540 | 0.0% | 0 | 0 | 12.7 |
| **Total** | **All 7 statsmodels power calculators** | **489/2,858** | **17.1%** | **86** | **16** | **0.0** |

## 4. Named Repro & Stress Rows (`binary64`)

| Point | Arb reference (prefix) | Target & API | Returned | LRE | Note |
|---|---|---|---|---|---|
| `nct.cdf(df=36927.7263...;nc=22.6575...;x=-1.9600...)` | `4.16560769555e-134` | SciPy `nct.cdf` / `nctdtr` | **`nan`** | **—** | `scipy#25470` |
| `nct.cdf(df=1.0;nc=-37.62;x=150.746)` | `1.00000000000` | SciPy `nct.cdf` / `nctdtr` | **`nan`** | **—** | `scipy#25470` |
| `ncf.sf(dfn=1.0;dfd=7.0;nc=0.0;x=5.591447851220728)` | `5.00000000000e-2` | SciPy `stats.ncf.sf` | **`-0.95`** | **0.00** | `scipy#26188` (`-f.cdf`) |
| `ncf.isf(dfn=1.0;dfd=7.0;nc=1000.0;p=1e-50)` | `4.54461816299e16` | SciPy `stats.ncf.isf` | **`OverflowError`** | **—** | Boost quantile overflow |
| `nct.sf(df=1.0;nc=-40.0;x=20.075)` | `[0, 7.36e-332]` | SciPy `stats.nct.sf` | **`3.956e-17`** | **0.00** | `~1e-17` cancellation floor |
| `ncx2.cdf(df=1000.0;nc=10000.0;x=11000.0)` | `0.501915762400` | SciPy vs. TFP `cdf` | `0.501915762400` vs. **`0.501915754554`** | 14.84 vs. **7.81** | TFP truncation error |
| `ncx2.sf(df=1.0;nc=1000.0;x=1633.61)` | `7.14189898055e-19` | SciPy vs. TFP `sf` | `7.14189898055e-19` vs. **`0.0`** | 14.99 vs. **0.00** | TFP `1 - cdf` collapse |
| `ncx2.ppf(df=1000.0;nc=1000.0;p=1e-50)` | `1036.42612368` | SciPy vs. TFP `quantile` | `1036.42612368` vs. **`1051.30085277`** | 15.00 vs. **1.84** | TFP deep-tail quantile |
| `ttest1.power(es=0.15;n=10000;alpha=0.05;alternative=two-sided)` | `1.00000000000` | statsmodels `TTestPower` | **`nan`** | **—** | `scipy#25470` propagation |
| `ttest1.power(es=0.0;n=100;alpha=5e-08;alternative=two-sided)` | `5.00000000000e-8` | statsmodels `TTestPower` | **`4.99999999591e-8`** | **9.09** | `1 - nctdtr` cancellation |
| `ttest1.power(es=-0.2;n=1000;alpha=0.05;alternative=larger)` | `8.25213466811e-16` | statsmodels `TTestPower` | **`7.77156117238e-16`** | **1.23** | `1 - nctdtr` near `eps` |
| `ttest1.power(es=-0.5;n=100;alpha=5e-08;alternative=larger)` | `7.44510385252e-24` | statsmodels `TTestPower` | **`0.0`** | **0.00** | Total `1 - nctdtr` collapse |
| `anova.power(es=0.0;n=100;k=3;alpha=5e-08)` | `5.00000000000e-8` | statsmodels `FTestAnovaPower` | **`5.00000000292e-8`** | **9.23** | `1 - ncfdtr` cancellation |
| `ftest.power(es=0.0;dfn=2.0;dfd=97.0;ncc=1;alpha=5e-08)` | `5.00000000000e-8` | statsmodels `FTestPower` | **`5.00000000292e-8`** | **9.23** | `1 - ncfdtr` cancellation |
| `gof.power(es=0.0;n=100;bins=5;ddof=1;alpha=5e-08)` | `5.00000000000e-8` | statsmodels `GofChisquarePower` | `4.999999999999993e-8` | 14.88 | Calls `stats.ncx2.sf` directly |

## 5. Key Findings

1. **`scipy#25470` silently poisons everyday `statsmodels` t-test power calculations with `NaN`.**
   Because `statsmodels.stats.power.ttest_power` evaluates both tails for a two-sided test
   (`nct_sf(crit_upp) + nct_cdf(crit_low)`), a `NaN` in the tiny opposite-tail `special.nctdtr`
   call turns the entire two-sided power into `NaN`. Across `power-binary64.csv`, this produces
   **86 `NaN` returns** (39 in `ttest1.power` and 47 in `ttest2.power`), hitting ordinary
   `alpha = 0.05` sample-size regimes such as `TTestPower().power(0.15, 10000, 0.05)` where the
   true power is `1 - 10^-50`.
2. **`1 - special.nctdtr` and `1 - special.ncfdtr` cause 31.8% failure across statsmodels t/F/ANOVA power.**
   `statsmodels` defines `nct_sf = 1 - special.nctdtr(...)` and `ncf_sf = 1 - special.ncfdtr(...)`
   (`statsmodels/stats/power.py`). Whenever upper-tail power is small — genome-wide significance
   levels (`alpha = 5e-8`, even at `es = 0`), small-effect ANOVA/F tests, or one-sided tests with
   opposite-sign effects — subtracting from 1 cancels up to all 15.9 digits: **91/330** wrong in
   `anova.power` (worst LRE 8.6), **68/210** in `ftest.power` (worst LRE 8.6), and **16 total
   collapses to `0.0`** in `ttest1`/`ttest2`. By contrast, `GofChisquarePower` calls
   `scipy.stats.ncx2.sf` directly and achieves **0/480 wrong** (worst LRE 14.8), and
   `ztest1`/`ztest2` achieve **0/840 wrong**.
3. **SciPy 1.18.1 `stats.ncf.sf` returns negative probabilities on every `nc = 0` input (`scipy#26188`).**
   All **47/47** `nc = 0` evaluations of `stats.ncf.sf` return `-f.cdf(...)` in `[-1, 0)` (LRE 0.0),
   whereas `stats.ncf.cdf` (`special.ncfdtr`) and `stats.ncf.ppf` (`special.ncfdtri`) have
   **0/631 wrong**. `stats.ncf.isf` additionally fails on **23/173** deep upper-tail quantiles
   (`p <= 1e-10`) and raises `OverflowError` on `ncf.isf(dfn=1, dfd=7, nc=1000, p=1e-50)`.
4. **SciPy 1.18.1 `nct` exhibits both `NaN`s (`scipy#25470`) and a `~1e-17` tail floor.**
   In addition to 5 `NaN` returns in `nct.cdf`/`special.nctdtr` (including `df = 1, nc = -37.62,
   x = 150.746` where the true CDF is `~1.0`), `nct.cdf` (10 rows) and `nct.sf` (17 rows) stall
   at `~1e-17`–`2e-16` where the true tail probability is `<= 1e-25` or `< 2^-1100`, and
   `nct.ppf`/`nct.isf` fail on 19/490 deep-tail quantiles (`p <= 1e-10`).
5. **Head-to-head on `ncx2`: SciPy 1.18.1 (0/1,757 wrong) vs. TFP 0.25.0 (299/1,003 wrong).**
   SciPy's `ncx2` (both `stats.ncx2` and `special.chndtr`/`chndtrix`) has **0 certified-wrong
   evaluations** across all 1,757 calls (worst LRE 12.6–14.3). On the exact same vectors, TFP
   0.25.0's `NoncentralChi2` fails **20.4%** of `cdf` calls (85/417, 12 underflows to `0.0`,
   truncation errors down to 3.0–7.8 digits at large `nc`), **34.0%** of `survival_function`
   calls (142/418, 21 collapses to `0.0` from `1 - cdf`, extending `tfp#2040`), and **42.9%** of
   `quantile` calls (72/168, off by 68 orders of magnitude at `df = 1, nc = 0, p = 1e-50`), while
   taking up to 9.1 s per single `quantile` call at `nc = 1,000` (`tfp#1642`).
6. **`FTestPower` argument-name reversal (`statsmodels#8651`).**
   `statsmodels.stats.power.FTestPower.power(effect_size, df_num, df_denom, alpha, ncc)` passes
   its second argument (`df_num`) as the *denominator* df and its third (`df_denom`) as the
   *numerator* df, reversing standard `F(dfn, dfd)` notation. `schemas/functions.json` fixes the
   canonical meaning (`dfn` = numerator, `dfd` = denominator), and the statsmodels adapter maps
   arguments explicitly so `FTestPower.power` matches `ftest_power` bit-for-bit.

## 6. Verification Commands

```sh
uv run ruff check . && uv run ruff format --check .
uv run statcensus verify
uv run pytest -q
uv run statcensus report && git diff --exit-code results/
uv run --with matplotlib python scripts/make_figures.py
```
