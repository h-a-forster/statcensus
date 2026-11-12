# certtables on PyTorch, JAX, TensorFlow Probability and Distributions.jl

2026-11-09. Nothing was posted, and the certtables repo was not changed. Data and scripts are in `C:/Users/hisha/projects/proj_ideas/tmp/certtables-libs/`. `data/claims.csv` lists every wrong value with its version, function, exact input, returned value, 25-digit bounds, ulps and class. `data/census.md` has the per-function tables.

## Headlines

| Library | Version | Double precision: wrong, grid and random | Main result |
|---|---|---|---|
| PyTorch | 2.15.0+cpu | 48/710 and 589/2,903 | New: single-precision pi in the double `gammainc` series, 7 digits lost at ordinary inputs such as `Chi2(50).cdf(50)`. `Normal.cdf` and `ndtr` are a known bug. `Normal.icdf` is -inf below p = 1e-16. |
| JAX | 0.12.0.1 | 11/710 and 12/2,979 | The lead holds, and it is modest in double (at least 9.59 digits, df above 4,000). It is severe in the default float32: `chi2.sf(1e6, 1e6)` returns 0.4335, true value 0.4998. Partly known (#41201). |
| TFP | 0.25.0 (TF 2.21.0) | 166/3,370 and 84/5,329 | `survival_function` falls back to `1 - cdf` for Chi2, Gamma and Binomial. `StudentT.quantile` fails in the far tail. Normal and Student t CDF and SF are clean. |
| Distributions.jl | 0.25.134 | 501/5,932 and 629/9,552 | New: `KSDist` cdf is wrong by up to 33% in the body (and by a factor of 3.4 at a value of 1e-40) from a missing power. One line fixes it, and a 2,000,000-sample simulation agrees. Normal, Beta and Binomial are clean. F and t tails are weak. One input hangs. |

Grid counts are exact on a declared population. Random rates are per family under the certtables log-uniform measure, which is heavy in the tails, so they are not rates in everyday use. No point in any run came out undecided.

## Does the certified method apply?

- **The table was checked first.** `certtables verify` passed: 6,481 and 9,722 rows, with all hashes matching.
- **Double precision applies directly.** Enclosures are theorems about the exact binary64 input. Every double call passed that exact double. Double was enabled explicitly: `jax_enable_x64`, `dtype=torch.float64` and `tf.float64` on every tensor. Julia is double by default.
- **Single precision does not apply to the table.** A float32 call receives a different number, so table v1 says nothing about it. Binary32 runs were scored against fresh Arb enclosures at the exact binary32 input (6,532 points in 87 s with certtables' own `enclose` code, no failures). The tolerance is the same number of ulps as the double rule: relative 5.4e-4, with a `FLT_MIN` floor. 3,631 table points have an input that does not survive binary32 (for example p = 1e-300) and were dropped. Distributions.jl was run in double only.
- **The tolerance is the REPORT's.** Relative 1e-12, `DBL_MIN` floor for probabilities. A value with 11.9 good digits counts as wrong, so the classes below separate marginal cases from real defects.
- **The verdict code is the repo's.** Scoring calls `certtables.study.verdict` and `lre_bounds`. No result was compared with another library.
- **Extra check on the cited values.** All 11 enclosures I checked from those cited in the drafts agree with mpmath at 80 digits. That is evidence about the use of Arb, not a proof.
- **Not expressible, so not scored.** Group-sequential, Wilcoxon, Mann-Whitney and two-sided Fisher points have no distribution call in these libraries.

## PyTorch 2.15.0+cpu

**Coverage (of 15,736 expressible table points, double):** `Normal.cdf`, `Normal.icdf`, `Chi2.cdf`, plus `special.ndtr`, `ndtri` and `gammaincc`: 3,613 evaluations. `Chi2.icdf`, `StudentT`, `FisherSnedecor`, `Beta` and `Binomial` raise `NotImplementedError` for `cdf` or `icdf`, and Normal and Chi2 have no survival method, so `gammaincc` stood in for the chi-square SF. F, t and Clopper-Pearson are not covered.

| Precision | Family | Grid wrong | Random wrong (95% CP) |
|---|---|---|---|
| double | normal, all APIs | 17/98 | 566/1,924 = 29.4% (27.4 to 31.5) |
| double | chi-square | 31/612 | 23/979 = 2.35% (1.49 to 3.50) |
| single | normal, all APIs | 9/90 | 104/1,090 = 9.5% (7.9 to 11.4) |
| single | chi-square | 0/612 | 0/979 (0 to 0.38) |

The normal rows pool all APIs. `special.ndtri` is clean in both precisions and its points are in those denominators, so per-API rates are in `data/census.md`.

| Class | Count (double) | Worst or typical case | Status |
|---|---|---|---|
| Single-precision pi in `_igam_helper_asymptotic_series` | 51 | `gammainc(25, 25)` = 0.5266015310735231, certified 0.52660153144365064, 3.3e6 ulp. Largest miss 1.15e7 ulp at `chi2.cdf(df=534.671; x=400.711)` | **Real and new.** No issue found. Still on main. |
| `Normal.icdf` is `erfinv(2p - 1)` | 477 | `icdf(1e-20)` = -inf, certified -9.26234008979840758. `icdf(1e-15)` = -7.94144, certified -7.94134533, 1.1e11 ulp | **Real, no issue found.** `special.ndtri` gets these right. |
| `Normal.cdf` and `ndtr` are `(1 + erf)/2` | 106 | `cdf(-10)` = 0, certified 7.62e-24, 5.2e15 ulp | **Real, known:** #192295 open, PR #189234 open, #192632 open, #201421 closed. `Normal.cdf` is covered by #189234. |
| `gammaincc` outside that series | 3 | LRE 11 to 12 | Marginal, no report warranted. |

- **Refuted alternatives.** The dtype was double, printed by the run. Parameterisation: `Chi2(df).cdf(x)` equals `gammainc(df/2, x/2)` bit for bit at the checked point. Scalar and batched calls agree at the checked points.
- **Root cause of the pi class, proved.** A plain-Python replica of the function using the header's table matches torch to 4e-15 on all 53 points in that branch. With single-precision pi, 51 are wrong. With double pi, none are, and the worst relative error is 7e-15. In float32 `pi<float>` is the right type, which is why the single run is clean.

**Duplicates searched:** `gammainc accuracy`, `igamma precision`, `gammainc asymptotic`, `gammainc inaccurate`, `gammaincc large wrong`, `"pi<float>"`, `Normal icdf erfinv`, `ndtri Normal.icdf`, `Normal.icdf inf small`, `erfinv tail precision`, `ndtr tail`, `Normal cdf tail`, `Normal cdf precision`. #198663 is the same family (trigamma) but a different function. #201187 improved `erfinv` near 1, which cannot help once `2p - 1` has rounded to -1.

**Policy:** `AI_POLICY.md` allows AI help, but AI-generated content must be disclosed and kept under a labelled section or in a code or quote block, with human commentary. It does not accept work from fully autonomous agents. Issues need a human who understands and takes responsibility.

## JAX 0.12.0.1

**Coverage:** `stats.norm.cdf/sf/ppf/isf` and `stats.chi2.cdf/sf`, 3,689 evaluations. `chi2.ppf`, `t.cdf`, `f` and `binom.cdf` do not exist in this release. The certified method cannot test what is not there.

| Precision | Family | Grid wrong | Random wrong (95% CP) |
|---|---|---|---|
| double | normal | 0/98 | 0/2,000 (0 to 0.18) |
| double | chi-square | 11/612 | 12/979 = 1.23% (0.63 to 2.13) |
| single (default) | normal | 0/90 | 0/1,122 (0 to 0.33) |
| single (default) | chi-square | 5/612 | 4/979 = 0.41% (0.11 to 1.04) |

**The lead.** The double run reproduces REPORT exactly: 11/612 and 12/979, with the same values. All 23 have df at least 4,350. The worst is `chi2.sf(1e6, 1e6)` = 0.4998119366737945, certified 0.49981193680339450, 2.3e6 ulp, LRE 9.59. So these are real but moderate in double.

**Default float32 is the serious part.** `chi2.sf(1e6, 1e6)` = 0.43354, `chi2.cdf(1e6, 1e6)` = 0.43386, certified 0.49981 and 0.50019. At that input the two no longer sum to 1. Refuted alternatives: `jit` gives the same values, batching gives the same SF, and the argument order is `(x, df)` as documented. Nothing in the docs states an accuracy for these functions.

**Duplicates:** #41201 (open) reports `gammaincc` at large a, at much larger a than these points. PR #41255 (open) adds a Temme branch in `igammac_impl` only, so by reading its diff `chi2.cdf` at x = a would not change. I did not run that branch. Also searched: `gammainc accuracy`, `gammainc large`, `igamma precision`, `gammaincc wrong`, `chi2 cdf`, `betainc accuracy`, `betainc wrong`. #41678 (open) covers `erfinv` and `betainc`.

**Policy:** `docs/contributing.md`: "do not use AI to speak for you, other than for translation or grammar editing" in discussions, and no autonomous agents opening PRs. Any comment should be rewritten in the owner's own words. The draft is a comment on #41201, not a new issue.

## TensorFlow Probability 0.25.0 (TF 2.21.0)

**Coverage:** Normal, Chi2, StudentT and Beta `cdf`, `survival_function`, `quantile`, and Binomial `cdf`, `survival_function`: 8,706 evaluations, with Clopper-Pearson lower bounds through `Beta.quantile`. There is no F distribution in this package, no `isf`, and `Binomial.quantile` raises `NotImplementedError`. The TFP 0.25.0 release notes say it was tested against TF 2.18. I used the latest published TF, 2.21.0, as asked: it imported and ran, but that pair is outside what TFP tested.

| Precision | Family | Grid wrong | Random wrong (95% CP) |
|---|---|---|---|
| double | normal | 0/74 | 0/1,466 (0 to 0.25) |
| double | t | 14/1,474 | 29/1,459 = 1.99% (1.34 to 2.84) |
| double | chi-square | 67/1,008 | 54/1,441 = 3.75% (2.83 to 4.86) |
| double | binomial | 76/592 | not drawn |
| double | Clopper-Pearson (lower only) | 9/222 | 1/963 = 0.10% (0 to 0.58) |
| single | normal | 0/70 | 0/1,049 (0 to 0.35) |
| single | t | 47/1,392 | 11/1,059 = 1.04% (0.52 to 1.85) |
| single | chi-square | 32/937 | 32/1,034 = 3.09% (2.13 to 4.34) |

| Class | Count (double) | Worst or typical case | Status |
|---|---|---|---|
| `survival_function` is `1 - cdf` | 175 | `Chi2(1.80006)` at 90.5982 = 0, certified 1.35e-20. `Chi2(20)` at 100 = 1.25966e-12, certified 1.25961e-12, 2.5e11 ulp. `Binomial(50, 0.01)` at 25 = 1.1e-16, certified 9.6e-39 | **Real, no issue found.** `tf.math.igammac` already gives the Chi2 and Gamma answers. |
| Far-tail `StudentT.quantile` | 43 | `quantile(1e-200)` at df = 1 is -inf, true value finite. At df = 1.5 it returns -1.1358e133, certified -1.1245e133 | **Real, no issue found.** Only at tiny p. |
| TF `igamma` at large df | 18 | `Chi2(1e6).cdf(1e6)` = 0.49784, certified 0.50019. `Chi2(1e6).quantile(0.5)` = 1000007.64, certified 999999.33 | **Real.** Possibly addressed by tensorflow#116934, closed 2026-10-09, after TF 2.21. Unverified. |
| Beta-based marginal | 14 | LRE 11 to 12 | Marginal, no report warranted. |
| Single only: `StudentT.cdf` and `survival_function` return NaN | 50 | `StudentT(1e5).cdf(1000)` is NaN in float32, 1.0 in float64 | **Real, cause not investigated.** No issue found. |

The default dtype is float32 when Python floats are passed. The double run passes `tf.float64` everywhere and the single run passes `tf.float32`, and nothing mixes them. The docs define `S(x) = 1 - cdf(x)` in the base class and note that specific distributions may do better, so this is a missing override, not a documented approximation.

**Duplicates searched:** `igamma accuracy`, `igammainv`, `Chi2 quantile`, `StudentT quantile`, `survival_function precision`, `survival_function 1 - cdf`, `Gamma survival_function`, `Chi2 survival`, `Binomial survival_function`, `betaincinv`, `betainc accuracy`, `Beta quantile wrong`, `Binomial cdf inaccurate`, `ndtr precision`. #2034 (open) is a Beta median bug, a different defect.

**Policy:** `CONTRIBUTING.md` has no AI section. It asks for an issue before non-trivial PRs. Repo commits are recent (2026-11-07), but the last release is from 2024-11, so a fix may take a long time to reach users.

## Distributions.jl 0.25.134 (StatsFuns 2.2.1, SpecialFunctions 2.9.1, Julia 1.13.3)

**Coverage:** all 15,517 expressible points: Normal, TDist, Chisq, FDist, Beta (Clopper-Pearson), Binomial, Hypergeometric (one-sided Fisher) and KSDist, each with `cdf`, `ccdf`, `quantile` and `cquantile` where they apply. The 508-point KS sweep is extra.

| Family | Grid wrong | Random wrong (95% CP) | Errors |
|---|---|---|---|
| normal | 0/98 | 0/2,000 (0 to 0.18) | |
| Clopper-Pearson | 0/444 | 0/1,859 (0 to 0.20) | |
| binomial | 0/592 | not drawn | |
| Fisher, one-sided | 0/30 | not drawn | |
| chi-square | 3/1,412 | 13/1,912 = 0.68% (0.36 to 1.16) | 21 `DomainError` |
| F | 103/1,186 | 304/1,872 = 16.2% (14.6 to 18.0) | 1 hang |
| t | 388/1,948 | 312/1,909 = 16.3% (14.7 to 18.1) | |
| Kolmogorov-Smirnov | 7/222 (2 are not defects) | not drawn; sweep below | |

| Class | Count | Worst or typical case | Status |
|---|---|---|---|
| `KSDist`: `(2h-1)` without `^m` | 4 grid, 148 sweep | `cdf(KSDist(5), 0.25)` = 0.16755, exact 0.1554. `cdf(KSDist(15), 0.084061515)` = 0.000586, exact 0.000440 (33%) | **Real and new as a root cause.** #254 (2014) shows a symptom. |
| t quantile through `fdistinvccdf` | 577 | `cquantile(TDist(0.5), 1e-7)` = Inf, certified 1.03e13. `quantile(TDist(1e8), 0.975)` = 1.95996400726, certified 1.95996400826 | **Real, known in part:** StatsFuns #229 (open PR), #165 (open). |
| F quantile: `x/(1-x)` after `beta_inc_inv` | 271 | `cquantile(FDist(1, 1), 1e-100)` = Inf, certified 4.05e199. `quantile(FDist(0.5, 0.5), 0.999)` = 8.46239e10, certified 8.46235e10 | **Real, no issue found.** |
| F tail: beta argument near 1 | 136 | `ccdf(FDist(1e4, 10), 1e8)` = 2.6093796e-39, certified 2.6093785e-39, LRE 6.4 | **Real, no issue found.** |
| t tail: `inv(1 + nu/x^2)` near 1 | 123 | `cdf(TDist(1), -1e10)` = 0, certified 3.18e-11 | **Real, known in passing:** noted in StatsFuns #229, out of its scope. |
| Chi-square (SpecialFunctions) | 16 + 21 errors | `quantile(Chisq(1423.14), 9.8361e-193)` = 551.66, certified 365.67. `cquantile(Chisq(0.5), 1e-100)` throws `DomainError`. `cdf(Chisq(1000), 100)` = 0, certified 5.36e-30 | **Real.** Earlier `DomainError` reports (#385, #390, #403) are closed. Not filed as new here. |
| `cquantile(FDist(55.1294, 8834.02), 1.14424e-289)` hangs | 1 | No result after 180 s run alone, killed | **Real.** Earlier hang fixes (#396, #399) are closed. |
| KS, `d` one rounding above 1/(2n) | 2 | `cdf(KSDist(10), 0.05)` = 0, exact 1.0e-16 | **Not a defect:** the exact-double convention from REPORT. |
| KS, Miller branch | 1 | `ccdf(KSDist(100), 0.2)`, LRE 11.08 | Marginal. The source calls it an approximation. |

**KS proof.** The repro is `scripts/repro/ks_repro.jl`. A sweep of 254 `cdf` points on the Durbin branch was scored against exact rationals. As shipped, 74 of the 135 with h > 1/2 are wrong and 42 of all 254 are off by more than 0.1%. With `(2h-1)^m`, none are wrong and the worst relative error is 1.7e-15. A simulation independent of Julia and Arb agrees with the exact value and rejects KSDist by 42 and 47 standard errors. `# "univariate/continuous/ksdist"` is commented out in `test/runtests.jl`, which fits this surviving. The 2014 discrepancy in #254 (n = 5, x = 0.2256) reproduces today as 0.09712.

**t and F causes tested.** Passing the complement explicitly to `beta_inc`, and using the `(x, 1-x)` pair from `beta_inc_inv`:

- CDF and SF: all 259 wrong points become correct.
- F quantiles: 194 of 271 become correct.
- t quantiles: 391 of 577 become correct.

The rest stick near 1e77 or 1e154 inside `beta_inc_inv`, a second cause in SpecialFunctions, not probed further.

**Duplicates searched:** Distributions: `KSDist`, `Kolmogorov cdf wrong`, `ksdist durbin`, `cdf_durbin`, `Durbin`, `ksdist cdf incorrect`, `TDist quantile`, `FDist quantile`, `cquantile Inf`, `TDist cdf large`. StatsFuns: `tdist`, `fdist`, `accuracy`, `Inf quantile tail`. SpecialFunctions: `gamma_inc_inv`, `beta_inc_inv`, `gamma_inc accuracy`, `gamma_inc lower tail zero`, `DomainError gamma_inc_inv log negative`, `beta_inc_inv hang`, `beta_inc_inv infinite loop`. HypothesisTests: `ExactOneSampleKSTest`, `KSDist`, plus an org-wide `Kolmogorov exact wrong p-value`. #987 "KSDist is broken" is about a missing `pdf`, not this.

**Policy:** Distributions.jl has no contributing file or AI policy of its own. The Julia language repo's `CONTRIBUTING.md`, which does not bind JuliaStats but is the community's norm, asks for disclosure of substantive AI contributions, including in issues, and that a person opens the PR.

## Beta, outside table v1

The table has no general beta rows, but `continuous.value` and `quantile` enclose them with the same Arb route, so I added 1,596 seeded points. 1,419 were enclosed and 25 proved out of range. I stopped the rest: 55 with both shapes at or above 5,000 were skipped as too slow (some take over 2 minutes each), and about 97 were unfinished when I stopped the last worker. Those have no score. This is an extension, not part of table v1, so these counts are not in the tables above.

| Library | Functions | Grid wrong | Random wrong (95% CP) | Reading |
|---|---|---|---|---|
| JAX | `beta.cdf`, `beta.sf` | 4/220 | 90/532 = 16.9% (13.8 to 20.4) | Worst `beta.sf(2.97479e-5, 0.818217, 46024.4)` = 0.19279370507607618, certified 0.19279370503007287, 1.7e6 ulp, LRE 9.6. Same family as open #41678. |
| TFP | `Beta.cdf`, `survival_function`, `quantile` | 49/306 | 246/760 = 32.4% (29.1 to 35.8) | `Beta.quantile` fails 173 times, and the survival function 64 (the same `1 - cdf` fallback: `Beta(50,200)` at 0.5 is 1.1e-16, certified 3.93e-23). 58 `Beta.cdf` values are mostly LRE 10 to 12. |
| Distributions.jl | `Beta` all four | 2/393 | 13/1,026 = 1.27% (0.68 to 2.16) | Only `quantile` and `cquantile` at tiny p, sticking near 1e-154: `quantile(Beta(0.5, 0.5), 1e-100)` = 5.09e-155, certified 2.47e-200. This is the second cause in the t and F quantiles. |

`Beta.quantile` in TFP at p = 0.5: 5 of 11 grid medians are wrong, for example `Beta(1, 3).quantile(0.5)` = 0.27053 against a closed form of 0.20630. That is open tfp#2034. New to that report are its failures at tiny p: `Beta(59824, 5.20667).quantile(1.0354e-55)` is NaN, and `Beta(3988.55, 0.214992).quantile(1.11027e-46)` = 0.00195, certified 0.97506. PyTorch has no beta `cdf`, so it is not in this table.

## Reports drafted

All are in `C:/Users/hisha/projects/proj_ideas/tmp/upstream-queue/`, one per library as asked, each the strongest report for that library:

- `ct-distributionsjl-ksdist-durbin.md`
- `ct-torch-igamma-single-precision-pi.md`
- `ct-jax-gammainc-large-a.md` (a comment on #41201)
- `ct-tfp-chi2-survival-function.md`

Rows for `manifest.tsv`, not added:

```
ct-distributionsjl-ksdist-durbin.md	JuliaStats/Distributions.jl	issue	certtables
ct-torch-igamma-single-precision-pi.md	pytorch/pytorch	issue	certtables
ct-jax-gammainc-large-a.md	jax-ml/jax	comment:41201	certtables
ct-tfp-chi2-survival-function.md	tensorflow/probability	issue	certtables
```

Real findings without a draft, because the brief was one per library: torch `Normal.icdf`; Distributions.jl F quantile and F tail (both StatsFuns), the `cquantile(FDist)` hang and the chi-square and tiny-p beta failures (all SpecialFunctions); TFP `StudentT.quantile` and `Beta.quantile` at tiny p, and float32 `StudentT.cdf` NaN.

The drafts say the values are Arb enclosures but do not disclose AI help. PyTorch and the Julia community ask for disclosure, and JAX asks that AI not speak for you, so that part is the owner's when posting.

## Disk and time

Peak disk was 8.1 GB, under the 10 GB limit: uv cache 4.0, TFP venv 1.7, Julia 1.1 plus 0.28 zip and 0.14 depot, torch 0.6, JAX 0.4, reference venv 0.03. I deleted the uv cache mid-run, then all venvs, Julia, the depot and the zip at the end. The wall clock was about an hour, 05:18 to 06:17. The stated TFP estimate of 8 minutes held at about 3. Julia's first run took longer than expected because of precompilation and the hang. Julia's zip SHA-256 matched both the published `julia-1.13.3.sha256` and `versions.json`.

Exact versions are kept: `torch/requirements.lock`, `jax/requirements.lock`, `tfp/requirements.lock`, `ref/requirements.lock`, `distributionsjl/proj/Manifest.toml`. Rerunning needs those environments rebuilt.

## Limits

- One Windows x86-64 machine, CPU builds, no GPU. Values on other platforms were not run.
- All calls are scalar. Scalar and batched were compared only at the repro points, not over the whole grid.
- The t and F root-cause tests use local copies of the formulas, not patched packages. No library's own tests or repo scripts were run.
- Default-precision results depend on the exact input rounding, so the binary32 grid is not the same set of inputs as the double grid.
