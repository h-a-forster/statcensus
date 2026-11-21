# statcensus.stats

One module for statistical helpers that several related projects had each copied: `holm`,
`bh`, `wilson`, `clopper_pearson`, `sign_flip_test`, `cluster_bootstrap`. Standard library
only, plus python-flint for the certified Clopper-Pearson bounds. Projects that copied them
adopt it at their next results-changing release; frozen studies keep their copies.

## Contracts, written once

| Situation | Behaviour |
|---|---|
| NaN p-value (`holm`, `bh`) | stays NaN in the output and **stays in the family**: `m` counts every hypothesis and a NaN ranks as if it were 1 (dropping it would shrink `m`: anti-conservative) |
| p-value outside [0, 1], or not a real number (`'0.5'`, `True`) | `ValueError` |
| empty list (`holm`, `bh`) | `[]` |
| proportion with n = 0 (`wilson`, `clopper_pearson`) | `(0.0, 1.0)`: no data rules nothing out (Clopper-Pearson's definition, `k = 0` and `k = n` at once) |
| test or estimate with n = 0 (`sign_flip_test`, `cluster_bootstrap`) | NaN |
| NaN or infinity in data (`sign_flip_test`, `cluster_bootstrap`) | `ValueError`: missing data is the caller's decision; an infinite difference makes the test meaningless |
| `n_resamples < 1` | `ValueError` |
| all differences zero (`sign_flip_test`) | 1.0 |
| one cluster (`cluster_bootstrap`) | `(estimate, nan, nan)`: no between-cluster variability |
| `k > n`, non-integer counts, `alpha` outside (0, 1) | `ValueError` |

## Accuracy

- `clopper_pearson`: certified. Each bound is an Arb enclosure (binomial-sum route, docs/DESIGN.md
  2.6; about 0.1 s for `k = 50000, n = 100000`, milliseconds for small `n`) rounded
  **outward** to a double, so the returned interval always contains the exact
  one and each end is within one ulp of it. Tested against the certified `cp` rows of the
  vectors and against statsmodels `proportion_confint(method='beta')`.
- `wilson`: closed form with `z` from the certified normal quantile; matches statsmodels to
  1e-12 relative.
- `holm`, `bh`: match statsmodels `multipletests` to 1e-14 relative (without NaN; with NaN,
  statsmodels has no contract).
- `sign_flip_test`: statistic the sum of nonzero differences; exact over all 2^n patterns up
  to 16 nonzero differences (matches SciPy's exact `permutation_test`), otherwise seeded
  Monte Carlo with the `(1 + hits) / (1 + B)` p-value, which is never anti-conservative.
  Sums equal to the observed one up to 1e-12 relative count as ties.
- `cluster_bootstrap`: resamples whole clusters with replacement (seeded), percentile
  interval with linear interpolation (numpy's default quantile).
