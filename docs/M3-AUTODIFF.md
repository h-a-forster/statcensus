# Milestone 3.3: Autodiff Gradient Census (Battery 6)

Summary of the M3.3 Battery 6 (`grad`) autodiff census on table `statcensus-v2` across
PyTorch 2.15.0 (CPU and RTX 4070 SUPER CUDA 13.2), JAX 0.12.0.1 (CPU), and TensorFlow
Probability 0.25.0 (TF 2.21.0, CPU), in both `binary64` and `binary32`, covering both reverse
mode (`grad:`) and forward mode (`jvp:`) through strictly public APIs (private kernels such as
`torch._standard_gamma_grad` are excluded per design). All counts and accuracy numbers below
come directly from the committed raw runs and generated summaries under `results/`
(`results/scoreboard.md`, `results/census.csv`, `results/wrong.csv`, `results/gpu.csv`).

## 1. Reference Enclosures & Append-Only Vector Sets

- **Certified Arb derivative enclosures (`src/statcensus/enclose/autodiff.py`, zero target imports)**:
  - **Value kind**: all 12 derivative functions are registered in `schemas/functions.json` with
    `value = "derivative"` (scored on relative tolerance with no probability floor; enclosures
    containing `0` — including exact `[0, 0]` stationary points — are scored on absolute error).
  - **Closed forms**:
    - `norm.dlogpdf(loc, scale, x; wrt)` (`x`, `loc`, `scale`): exact rationals (`Fraction`),
      yielding exact `[0, 0]` at stationary points (`x = loc` or `|x - loc| = scale`).
    - `norm.dcdf(x; wrt=x)`, `norm.dsf(x; wrt=x)`: `±phi(x)` in Arb (`[0, 2^-1100]` /
      `[-2^-1100, 0]` certified for `|x| >= 40`).
    - `norm.dlogcdf(x; wrt=x)`: `phi(x) / Phi(x)` via `erfc` for `-10^4 < x < 40`, and for
      `x <= -10^4` via the alternating asymptotic Mills-ratio series `u / S(u)` (`u = -x`,
      exact DLMF 7.12(ii) remainder bound) where `exp(-x^2/2) / sqrt(2 pi)` cancels
      identically — enclosing `x = -2^30` and `x = -2^35` to 40+ certified digits without
      exponential underflow or overflow.
    - `norm.dppf(p; wrt=p)`: `1 / phi(Phi^-1(p))` evaluated in Arb ball arithmetic over a
      tightened certified quantile bracket (`rel_width <= 1e-48`, `point_bits >= 192`).
    - `t.dlogpdf(df, loc, scale, x; wrt)`: exact rationals for `x` and `scale`; escalating-
      precision `arb.digamma` (up to 4096 bits) for `df` (resolving the ~20-digit `digamma`
      cancellation at `df = 1e8` and `1e10`).
    - `gamma.dlogpdf(shape, scale, x; wrt)`: exact rationals for `x` and `scale`; `log(x/scale) -
      arb.digamma(shape)` for `shape`.
    - `chi2.dcdf`, `chi2.dsf`, `gamma.dcdf`, `beta.dcdf` w.r.t. `x`: closed-form PDF balls.
  - **Parameter jets (`flint.arb_series`, length 2, with rigorous tail bounds)**:
    - `chi2.dcdf`/`chi2.dsf` (`wrt=df`), `gamma.dcdf` (`wrt=shape`): power-series jet
      `P(s + eps, z) = pref(s + eps) * sum_{k>=0} t_k(s + eps)` with explicit geometric tail
      bounds `R_0 <= t_N r / (1 - r)` and `|R_1| <= |t_N'| r / (1 - r) + t_N r / ((1 - r)^2
      (s + N + 1))` added to both jet coefficients, plus a certified upper-tail bound
      `0 < -dP/ds <= (log z - psi(s)) Q(s, z) + (s / z) Q(s + 1, z)` for `z >= s`.
    - `beta.dcdf` (`wrt=a`, `wrt=b`): symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)` selects the
      convergent side `x <= (a + 1)/(a + b + 2)`, evaluating the length-2 `arb_series`
      hypergeometric jet with exact `b = 1` / `a = 1` closed forms (`x^a log x`,
      `-(1 - x)^b log(1 - x)`) and rigorous tail bounds on both jet coefficients.
    - `gamma.dsample(shape, x; wrt=shape)`: implicit reparameterisation derivative
      `dx / d(shape) = -dP(shape, x)/d(shape) / p(x; shape)` with the density prefactor
      cancelled algebraically.
- **Independent verification (`tests/test_enclose.py`, `tests/test_oracle.py`)**:
  - `arb_series.gamma_lower` / `arb_series.beta_lower` `z`-jets overlap the PDF balls across
    `chi2`, `gamma`, and `beta`.
  - Parameter jets overlap the independent complex Cauchy-integral `acb.integral` derivative on
    8 points spanning `chi2.dcdf`, `chi2.dsf`, `gamma.dcdf`, and `beta.dcdf` (both `a` and `b`,
    both sides of symmetry).
  - Exact identities (`dcdf + dsf = 0`, `gamma(df/2, 2) = 2 * chi2(df)`, `gamma.dsample * pdf +
    dP/dshape = 0`, asymptotic Mills overlap, exact `[0, 0]` stationary points).
  - 60-digit `mpmath.diff` oracle checks across all 12 derivative functions and every `wrt`
    argument (including `norm.dlogcdf(-2^30)`, `t.dlogpdf(df=1e8;wrt=df)`, and
    `chi2.dcdf(df=1e4;x=1e4;wrt=df)`), plus sampled checks across every committed vector file.
- **Append-only `statcensus-v2` sets (`tests/data/manifest-pins.json`)**:
  All 22 pre-M3 MANIFEST entries remain pinned and untouched. Battery 6 appends two files with
  0 build errors and 0 `not_enclosed` rows:
  - `grad-binary64.csv`: **1,368 certified 40-digit rows** (12 functions; deterministic grid,
    named stress rows, seeded random draws `20261121:grad`).
  - `grad-binary32.csv`: **1,368 certified 40-digit rows** (rounded binary32 inputs, re-enclosed
    afresh).

## 2. Visual Summary

![Battery 6 autodiff gradient census across PyTorch, JAX, and TFP](figures/m3-autodiff-gradients.png)

*Regenerated from `results/` via `uv run --with matplotlib python scripts/make_figures.py`
(300 DPI, Okabe-Ito palette).*

## 3. Battery 6 Census Summary (`grad` set)

Evaluations merge bit-identical API aliases per run (`results/scoreboard.md` Battery 6 section).
Errors (missing backward/JVP kernels) and dtype mismatches (silent `float32 -> float64`
promotion) are excluded from the scored denominator and reported in their own columns.

| Target | Version | Format | Device | Wrong / Scored | Wrong % | Kernel Errors | Dtype Mismatches |
|---|---|---|---|---|---|---|---|
| PyTorch | 2.15.0 | `binary64` | CPU | **121 / 1,612** | **7.5%** | **540** | 0 |
| PyTorch | 2.15.0+cu132 | `binary64` | CUDA (RTX 4070 SUPER) | **121 / 1,576** | **7.7%** | **540** | 0 |
| PyTorch | 2.15.0 | `binary32` | CPU | **82 / 1,300** | **6.3%** | **540** | **312** |
| PyTorch | 2.15.0+cu132 | `binary32` | CUDA (RTX 4070 SUPER) | **82 / 1,264** | **6.5%** | **540** | **312** |
| JAX | 0.12.0.1 | `binary64` | CPU | **135 / 1,892** | **7.1%** | **142** | 0 |
| JAX | 0.12.0.1 | `binary32` | CPU | **136 / 1,892** | **7.2%** | **142** | 0 |
| TFP | 0.25.0 (TF 2.21.0) | `binary64` | CPU | **312 / 2,767** | **11.3%** | **142** | 0 |
| TFP | 0.25.0 (TF 2.21.0) | `binary32` | CPU | **277 / 2,767** | **10.0%** | **142** | 0 |

*Note: PyTorch CUDA has 36 fewer merged scored evaluations than CPU in both formats solely because
`grad:distributions.Normal.cdf` and `jvp:distributions.Normal.cdf` (in f64) or `Normal.cdf` and
`special.ndtr` (in f32) are bit-identical on CUDA and merge into one alias group, whereas CPU
differs by 1 ulp on at least one point.*

## 4. Named Stress Rows (`binary64`)

| Point | Arb reference (prefix) | PyTorch 2.15.0 (CPU & CUDA) | JAX 0.12.0.1 | TFP 0.25.0 |
|---|---|---|---|---|
| `norm.dlogcdf(x=-2^30;wrt=x)` | `1.07374182400e9` | **`1.551e55`** (LRE 0.0, `pytorch#205654`) | **`1.0`** (LRE 0.0, off by `10^9x`) | `1.073741824e9` (**15.0**) |
| `norm.dlogcdf(x=-2^35;wrt=x)` | `3.43597383680e10` | **`inf`** (`pytorch#205654`) | **`1.0`** (LRE 0.0, off by `3e10x`) | `3.4359738368e10` (**15.0**) |
| `norm.dppf(p=1e-30;wrt=p)` | `8.65802778334e28` | `Normal.icdf`: **`inf`**; `ndtri`: **13.6** | `8.65802778334e28` (**15.0**) | `8.65802778334e28` (**13.6**) |
| `t.dlogpdf(df=1e8;x=0;wrt=df)` | `2.50000000000e-17` | `grad`: **`4.14e-16`**, `jvp`: **`0.0`** (0.0) | `grad`: **`2.19e-15`**, `jvp`: **`1.78e-15`** (0.0) | `grad`/`jvp`: **`4.14e-16`** (0.0) |
| `t.dlogpdf(df=1e10;x=1;wrt=df)` | `5.00000000000e-21` | `grad`: **`8.92e-16`**, `jvp`: **`1.78e-15`** (0.0) | `grad`/`jvp`: **`1.78e-15`** (0.0) | `grad`/`jvp`: **`8.92e-16`** (0.0) |
| `gamma.dlogpdf(shape=1;scale=1;x=0.01;wrt=shape)` | `-4.02795452109` | `-4.02795452109` (**15.0**) | `-4.02795452109` (**15.0**) | **`+0.57721566`** (LRE 0.0, wrong sign!) |
| `chi2.dcdf(df=1e4;x=1e4;wrt=df)` | `-2.82099493424e-3` | **`NotImplementedError`** (`pytorch#80025`) | **`-2.82099493427e-3`** (LRE **11.0**) | **`-2.82099493417e-3`** (LRE **10.6**) |
| `gamma.dcdf(shape=5000;scale=1;x=5000;wrt=shape)` | `-5.64198986848e-3` | **`NotImplementedError`** (`pytorch#80025`) | **`-5.64198986854e-3`** (LRE **11.0**) | **`-5.64198986835e-3`** (LRE **10.6**) |
| `beta.dcdf(a=1;b=3;x=0.3;wrt=a)` | `-3.60510132442e-1` | *(no public API)* | **`ValueError`** (`jax#38610`) | `grad`: **`-0.4488`** (0.0), `jvp`: **`0.0`** |
| `beta.dcdf(a=2;b=5;x=0.3;wrt=a)` | `-2.52415781268e-1` | *(no public API)* | **`ValueError`** (`jax#38610`) | `grad`: **`-0.2523`** (3.3), `jvp`: **`0.0`** |
| `gamma.dsample(shape=500;x=25;wrt=shape)` | `1.57710815065e-1` | *(private kernel excluded)* | **`0.14984`** (LRE **1.3**, `jax#27349`) | *(no public API)* |
| `gamma.dlogpdf(shape=2.5;scale=0.25;x=0.625;wrt=scale)` | `0` (exact) | `0.0` (**15.0**) | `grad`: **`-8.88e-16`**, `jvp`: **`0.0`** | `0.0` (**15.0**) |

## 5. Key Findings

1. **Deep lower-tail `norm.dlogcdf` fails catastrophically in both PyTorch and JAX, while TFP holds 15 digits in `binary64` (with an `f32` reverse/forward split).**
   - **PyTorch 2.15.0** reproduces `pytorch#205654` on both CPU and CUDA and in both `grad:` and
     `jvp:`: `special.log_ndtr` backward loses digits progressively from `x = -159` (11.4 digits)
     to `-1e6` (4.0 digits), explodes to **`1.551e55`** at `x = -2^30`, and overflows to **`inf`**
     at `x = -2^35` (**18/44** wrong in f64 and f32).
   - **JAX 0.12.0.1** (`scipy.special.log_ndtr` = `scipy.stats.norm.logcdf`) exhibits a parallel
     decay starting at `x = -20` (8.4 digits), hitting `6.566e7` at `x = -1e8`, and silently
     returning **`1.0`** at both `x = -2^30` and `x = -2^35` (**20/44** wrong in f64, **17/44**
     in f32).
   - **TFP 0.25.0** (`Normal.log_cdf`) uses an asymptotic tail branch and gets `x = -2^30` and
     `x = -2^35` exact to **15.0 digits** in `binary64` (only 2/44 wrong near the branch boundary
     at `x = -20`, LRE 10.1, and `-30`, LRE 11.9). In `binary32`, however, reverse mode succeeds
     at `-2^30` and hits `NaN` at `-2^35` (1/44 wrong), whereas forward mode
     (`ForwardAccumulator`) returns **`NaN`** starting at `x = -1e8` (3/44 wrong).
2. **TFP `Gamma.log_prob` drops `log(x)` from its `shape` derivative at `shape = 1.0`.**
   At `concentration = 1.0` (the exponential distribution), TFP's `Gamma.log_prob` computes
   `tf.math.xlogy(concentration - 1., x)` whose gradient drops the `log(x)` term when the first
   argument is `0`. All 8 grid rows at `shape = 1.0` (both `grad:` and `jvp:`, both `binary64`
   and `binary32`) return `-digamma(1) - log(scale)` independent of `x` — producing **0.0 digits
   and the wrong sign** whenever `x < scale` (e.g., `+0.5772` instead of `-4.0280` at `x = 0.01,
   scale = 1.0`).
3. **TFP `Beta.cdf` vs. `tf.math.betainc` shows a stark reverse-vs-forward failure.**
   - `grad:tf.math.betainc` has no registered gradient w.r.t. `a` or `b` (**142/142** `None`
     errors).
   - `jvp:Beta.cdf` and `jvp:tf.math.betainc` (`tf.autodiff.ForwardAccumulator`) **silently
     return `0.0`** for every `a`/`b` derivative instead of raising or returning `None` (**140/213**
     wrong in f64, **118/213** in f32; only 2 f64 points with true derivative `< 2^-1100` pass).
   - `grad:Beta.cdf` overrides `tf.math.betainc` with a custom VJP that is still wrong on
     **26/213** f64 evaluations, losing up to all digits (e.g., `-0.4488` vs. `-0.3605` at
     `a = 1, b = 3, x = 0.3`, LRE 0.0; `-0.375` vs. `-0.3466` at `a = 1, b = 1, x = 0.5`,
     LRE 1.1; `-0.2523` vs. `-0.2524` at `a = 2, b = 5, x = 0.3`, LRE 3.3).
4. **Missing backward and forward kernels across libraries.**
   - **PyTorch 2.15.0 (CPU & CUDA)**: `gammainc`/`gammaincc`/`Chi2.cdf`/`Gamma.cdf` raise
     `NotImplementedError` for reverse mode w.r.t. `df`/`shape` (`pytorch#80025`, 180 error
     evaluations/run) AND for forward AD (`torch.func.jvp`) even w.r.t. `x` (360 error
     evaluations/run; **540 total kernel errors** per run).
   - **JAX 0.12.0.1**: `betainc`/`beta.cdf` raises `ValueError` w.r.t. `a` and `b` in both modes
     (`jax#38610`/`#15487`, **142 errors** per format), while supporting both `grad:` and `jvp:`
     for `gammainc`/`gammaincc` w.r.t. shape (down to 11.0 digits at `df = 1e4`).
5. **PyTorch `torch.func.jvp` silently promotes `float32` tangents to `float64` on distribution objects.**
   On both CPU and RTX 4070 SUPER CUDA in `binary32`, `torch.func.jvp` through
   `distributions.Normal.log_prob` (108 calls), `Normal.cdf` (36), `Normal.icdf` (28), and
   `StudentT.log_prob` w.r.t. `df` and `scale` (168 of 252; `wrt=x` stays `float32`) silently
   returns `torch.float64` tangents (**340 raw calls**, **312 merged dtype-mismatch rows** per
   device), whereas `torch.autograd.grad` and `torch.special.*` preserve `float32`.
6. **Student-t `t.dlogpdf` w.r.t. `df` cancels across all three libraries and diverges between reverse and forward AD.**
   Because every library differentiates `lgamma((df+1)/2) - lgamma(df/2) - 0.5*log(df)` directly
   without an asymptotic expansion, `digamma` subtraction loses all 16 digits by `df = 1e8`
   (wrong on 39–51 of 252 rows per mode/library). Different parenthesisation of reverse vs.
   forward rules causes `grad:` and `jvp:` to return completely different wrong numbers at
   `df = 1e8, x = 0` (PyTorch: `4.14e-16` vs. `0.0`; JAX: `2.19e-15` vs. `1.78e-15`).
7. **Other library-specific defects**:
   - **PyTorch `Normal.icdf` vs. `special.ndtri`**: `Normal.icdf` backward/JVP fails **10/28**
     in f64 and **11/28** in f32 (returning `inf`/`nan` in the tails), whereas `special.ndtri`
     achieves **0/28 wrong** in both formats.
   - **JAX `lax.random_gamma_grad`** (`jax#27349`): wrong on **1/57** in f64 (`shape=500, x=25`,
     LRE **1.3**) and **4/57** in f32 (worst LRE **0.0**).
   - **JAX stationary-point rounding noise**: at `gamma.dlogpdf(wrt=scale)` where `x = shape *
     scale` (exact derivative `0`), `jvp:` returns exact `0.0` (0/234 wrong in f64) while `grad:`
     returns `~1e-16` (12/234 wrong in f64, 15/234 in f32).
8. **PyTorch CPU vs. RTX 4070 SUPER CUDA parity (`results/gpu.csv`)**:
   Across 2,152 common evaluations per format, CPU and CUDA have **0 verdict flips**
   (`wrong_gpu_only = 0`, `wrong_cpu_only = 0`) in both `binary64` and `binary32`. PyTorch's
   CPU-only `gammainc` defect (`pytorch#204127`) does not cause CPU-only wrong gradients because
   `gammainc` backward w.r.t. `x` evaluates the PDF directly and backward w.r.t. `a` is
   unimplemented on both devices. Twenty-six evaluations differ by `>= 1` digit of LRE (22 in
   `binary32`, max gap 1.9 digits; 4 in `binary64`, max gap 1.2 digits at `norm.dlogcdf(-20)`
   where CUDA reaches 14.7 vs. CPU 13.5).

## 6. Verification Commands

```sh
uv run ruff check . && uv run ruff format --check .
uv run statcensus verify
uv run pytest -q
uv run statcensus report && git diff --exit-code results/
uv run --with matplotlib python scripts/make_figures.py
```
