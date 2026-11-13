# Repros

Minimal reproductions and root-cause scripts behind upstream reports, kept as they were run.
They are evidence, not part of the census: the census reruns the same checks through
`statcensus run`. Scripts that read study files expect the study's working layout (a
`data/` folder of runner output); regenerate those with the census (`results/raw/`,
`results/wrong.csv`) or with the vector files.

## 2026-11-09-four-libraries

The one-day study of PyTorch 2.15.0, JAX 0.12.0.1, TFP 0.25.0 (TF 2.21.0) and Distributions.jl
0.25.134 against certtables v1 (summary in `docs/origin.md`, write-up in
`docs/studies/2026-11-09-four-libraries.md`).

| Script | What |
|---|---|
| `torch_repro.py` | `Chi2(50).cdf(50)`, `gammainc(25, 25)`, `Normal.cdf(-10)`, `Normal.icdf(1e-20)` in double (pytorch#204127) |
| `torch_igam_pi.py` | Plain-Python replica of `_igam_helper_asymptotic_series` with single and double pi; args: PyTorch's `aten/src/ATen/native/Math.h` (fetch it from GitHub at the release tag) and a scored CSV |
| `jax_repro.py` | `chi2.sf/cdf(1e6, 1e6)` in float32 and float64; arg `x64` or `x32` |
| `jax_dup_isolate.py` | Splits jax#42458's error into the prefactor and the series/continued fraction, to answer whether it duplicates #41201 |
| `tfp_repro.py` | `survival_function` falling back to `1 - cdf` (tfp#2040) |
| `ks_repro.jl`, `ks_compare.py`, `ks_mc.py`, `make_ks_sweep.py` | `KSDist` Durbin branch: shipped versus the one-line fix, exact rationals and a Monte Carlo check (Distributions.jl#2111, fixed) |
| `julia_repro.jl`, `julia_hang.jl`, `julia_fix_test.jl`, `julia_fix_score.py` | Distributions.jl t and F quantile and tail causes, the `cquantile(FDist)` hang |
| `mp_check.py` | mpmath at 80 digits on the cited enclosures; arg: a certtables `data/` folder |

## Seen again by the census on 2026-11-13 (not reported)

Each one-liner runs in the matching `envs/<name>/.venv`. None of these is a new defect class.

```python
# torch 2.15.0, default float32: Normal.icdf is erfinv(2p - 1), and 2p - 1 rounds to -1.
# The same defect the 2026-11-09 study listed (docs/origin.md, "Real findings ... without a
# report"), and the subject of a 2020 PyTorch forum thread ("Adding a numerically stable
# inverse CDF of standard Gaussian", discuss.pytorch.org/t/106542). No GitHub issue was found.
import torch
torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(1e-8))      # -inf; true -5.612
torch.special.ndtri(torch.tensor(1e-8))                             # -5.6120, fine

# torch 2.15.0+cu132 vs CPU, float32: Normal.cdf(-4). NOT a CUDA-only bug. Both devices lose
# about 3.5 of float32's 7.2 digits (true 3.1671242e-05; CPU 3.1679869e-05, LRE 3.56; CUDA
# 3.1650066e-05, LRE 3.17). The binary32 tolerance (5.4e-4 relative, about 3.3 digits) falls
# between the two, so the verdicts differ. The scoreboard now compares the devices by LRE.
c = lambda v: torch.tensor(v, device="cuda")
torch.distributions.Normal(c(0.0), c(1.0)).cdf(c(-4.0))

# torch 2.15.0+cu132 vs CPU, float64: the single-precision pi of pytorch#204127 is CPU only
x = torch.tensor(25.0, dtype=torch.float64)
torch.special.gammainc(x, x)                 # CPU 0.5266015310735231 (3.3e6 ulp off)
torch.special.gammainc(x.cuda(), x.cuda())   # CUDA 0.5266015314440308 (true 0.52660153144365064)

# TFP 0.25.0, float64: Normal.log_prob keeps only 11 digits when |loc|/scale is large
import tensorflow_probability as tfp, tensorflow as tf
tfp.distributions.Normal(tf.constant(-818.516, tf.float64), tf.constant(0.0012984, tf.float64)
                         ).log_prob(tf.constant(-818.517, tf.float64))   # 5.431096407772342
# true 5.4310964078226245 (LRE 11.0: marginal under the 1e-12 rule)
```
