# Upstream queue

Built 2026-11-12 from every unfiled upstream draft across the portfolio, each re-checked that day against current upstream source and trackers (read only: `gh api` and raw files, nothing run). Posted 2026-11-12: 2 as scipy#26692, 3 as litellm#51445, 4 as a comment on spotify/confidence#110, 5 as Monte-Neo#125. Item 1 (JAX) waits for your own words.

Five to file, about 63 minutes in all. One planned comment is merged into another. Fourteen drafts are dropped. Records of what is already posted: [posted.txt](../history/release-queue/posted.txt) (22 posts, 2026-11-06 to 11-09).

## To file, in order

Ranked by value to the upstream project and to the portfolio's credibility, then by strength of evidence.

| # | Target | Kind | Where | Min | Evidence | Text |
|---|---|---|---|---|---|---|
| 1 | jax-ml/jax | reply, owed since 11-09 | comment on [#42458](https://github.com/jax-ml/jax/issues/42458) | 15 | strong: error split into prefactor and continued fraction, on 0.12.0.1; code unchanged on main | [01-jax-42458-reply.md](01-jax-42458-reply.md) |
| 2 | scipy/scipy | new issue | [Bug_report form](https://github.com/scipy/scipy/issues/new?template=Bug_report.yml) | 20 | strong: 551 of 778 certified points wrong, cause read in source, fix sketch tested on the same points | [02-scipy-f-isf.md](02-scipy-f-isf.md) |
| 3 | BerriAI/litellm | new public bug | [bug_report form](https://github.com/BerriAI/litellm/issues/new?template=bug_report.yml) | 10 | medium-strong: real reservation code ran at function level, but not on a live proxy | [03-litellm-responses-reservation.md](03-litellm-responses-reservation.md) |
| 4 | spotify/confidence | comment | comment on [#110](https://github.com/spotify/confidence/issues/110) | 10 | strong: deterministic repro plus a 400k-path simulation; maintainers silent on issues since 2025-04 | [04-spotify-confidence-110-overrun.md](04-spotify-confidence-110-overrun.md) |
| 5 | NeoZorK/Monte-Neo | new issue (false accusation) | [false_accusation form](https://github.com/NeoZorK/Monte-Neo/issues/new?template=false_accusation.yml) | 8 | medium: recorded lint results on 0.54.0 plus a source read on main; minimal snippet not run | [05-monte-neo-cross-sectional-axis.md](05-monte-neo-cross-sectional-axis.md) |

Before you start:

- **JAX (1) and SciPy (2) need your own words.** Both projects' AI policies say not to let AI speak for you in issues or discussions. Tables, code and version output can go in as they are. The prose must be yours. Your 11-10 note parked JAX until "the maintainer decides first". But jakevdp's "Possible duplicate: #41201" is a question to you, and without an answer the likely outcome is that #42458 gets closed as a duplicate.
- **3, 4 and 5 can be pasted** after a read. Each ends with the AI-disclosure line used in the 22 earlier posts.
- **LiteLLM (3):** the 11-10 parking reason (a video for every security report) was dropped between 11-08 and 11-12, and their reservation bugs are handled in public. The file explains this and gives the private route if you prefer it.

## Merged

| Draft | Into | Why |
|---|---|---|
| JAX PR #41255 comment on its `sf` regressions (for-you-jax.md) | 1 | Same reviewer, same evidence. Mentioning #41255 in the reply links it on the PR's timeline. |

## Dropped (recorded in [backlog.md](../backlog.md) under Decided, 2026-11-12)

| Draft | Reason |
|---|---|
| certtables `scipy-t-quantile.md` (comment on scipy#25968) | The two extra modes weren't tested on Boost develop, which maintainers asked for on 10-27 after big incomplete-beta changes. Rerun the census after SciPy's Boost bump (already in certtables' backlog). |
| certtables `scipy-f-ppf.md` | Covered by scipy#26531, where a maintainer found the Boost inverse fixed on develop. The draft itself says no separate issue is needed. |
| certtables `spotify-confidence-bounds.md` | Real but harmless (about 5e-6 in tail probability). Dropped in the 11-09 recheck as well. |
| sharpecheck `scipy-nct-cdf.md` (comment on scipy#25470) | Already done by someone else: a 2026-11-10 comment links boostorg/math#1524 and #1529, and a maintainer replied that the next Boost update fixes it. |
| conformcheck `puncc-aps-raps-set-size-capped.md` / queue `09-puncc-97-comment.md` | The maintainer folded #97 into v1.0 on 11-04, and the v1 branch already caps set size. puncc#100 and #101 have no reply. |
| peekaudit `spotify-confidence-significance-single-unit-binary-arm.md` | Degenerate input, close to the open #118, and spotify hasn't replied to #118 or #119. |
| `gw-litellm-realtime-budget.md` | Code reading only, never run. LiteLLM's policy text calls out unreproduced AI reports. Still true on main (no budget check in `realtime_streaming.py`). Revive only after a live run. |
| `gw-newapi-realtime-disabled-token.md` | Code reading only, never run. Still true on main (`PreWssConsumeQuota` doesn't check token status). Revive only after a live run. |
| `lk-leakguard-zscore-local-series.md`, `lk-overfit-gauntlet-la07-expanding-rolling.md`, `lk-lookahead-lint-negative-pct-change-diff.md` | Already dropped by you on 2026-11-09 (0-star repos, [skipped.txt](../history/release-queue/skipped.txt)). Confirmed here. |
| leakseed `positive-roll-wraparound.md` | nofuturedata keeps positive `np.roll` clean on purpose (README:537-540). The leak is small (median abs Sharpe 0.08, the same as clean twins). |
| leakseed `literal-flags-through-a-local.md` | Its targets are the three dropped 0-star tools. |
| leakseed `hand-rolled-parameter-selection.md` | No tool claims this form, so it would be a large feature request with no sign of demand. |

## Listed as unfiled in the 11-12 review but already posted

conformcheck F9, F1, F12, F10 (MAPIE#1020, MAPIE#1021, puncc#100, puncc#101); tailcheck esreg G2'' (esreg#17, fixed in 0.6.3) and the esback unit dependence (esreg#21); peekaudit's IndexError, gbstats packaging and gbstats rare events (spotify#118, growthbook#7642, #7649); certtables' torch, JAX, TFP and Distributions.jl drafts (pytorch#204127, jax#42458, tfp#2040, Distributions.jl#2111, closed).

## Watch, nothing owed

- pytorch#204127: someone else offered on 11-10 to write the PR. Review it when it appears if you like.
- MAPIE#1020: someone else opened PR #1022.
- esreg#21: the owner said on 11-09 he'll look at it.
- Monte-Neo#124: the owner plans the Polars rules for a future release.

## Stop rule ([ideas.md:7](../ideas.md))

Before today, 6 repos held unfiled drafts: certtables, peekaudit, conformcheck, sharpecheck, leakseed and proj_ideas. No repo has an unpublished version pending ([queue.txt](../history/release-queue/queue.txt) is empty). After the drops, 4 still hold verified unfiled drafts: certtables (1, 2), peekaudit (4), leakseed (5) and proj_ideas (3, from the gateway audit). 4 is more than 3, so the rule still applies until you file at least one of 3, 4 or 5, or both 1 and 2. Filing the whole queue brings it to 0.
