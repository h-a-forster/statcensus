# Portfolio audit, 2026-11-12

Reviewer: Fable 5.2, read-only. Raw tables and commands: [evidence.md](C:/Users/hisha/projects/proj_ideas/fable-review-2026-11-12/evidence.md). Repo names below mean `C:/Users/hisha/projects/<name>`.

Evidence tags: **[V]** I ran or read it myself. **[H]** a helper agent ran or read it and I did not re-check. **[I]** inference. What I did not check, and the side effects of this audit, are at the end.

---

## 1. Verdict

**State.** In five weeks (first commits 2026-10-09) the portfolio grew to 24 public research repos, one private one and two in flight: about 185,000 lines of tracked non-test Python (tasks and scripts included) in 24 repos, plus 27,000 of Go [V]. The engineering is uniform and clean: every public repo's last CI run on its default branch is green except keyleash, and every headline number that I or a helper traced reproduces from committed data. The code is not the weak layer. Three other things are.

1. **Nobody reads it.** 35 page views (28 unique) across all 24 repos in 14 days. No profile README (404), no pins, 1 follower. On the four repos I checked, the 2 stars are the owner and one other account [V].
2. **The one thing that works is invisible.** 25 upstream issues and one private security advisory came out of this work. Two were fixed by maintainers within a day (esreg, Distributions.jl), SciPy labelled its report `defect`, and PyTorch and MAPIE have outside contributors writing fixes [V]. Not one README, REPORT or `docs/upstream` file records any of it (grep: zero hits) [V]. About ten of those reports came from scripts that live only in a gitignored `tmp/` folder.
3. **The AI half does not meet the thesis.** The stats half checks libraries against certified or exact references and gets bugs fixed. The AI half mostly checks Claude against Claude's own judgement, on tasks at a 95-100% ceiling, with failure counts of 8 to 31. Four headline claims do not survive a closer look (section 4): ruleproof's only significant result, certkkt's need for exact arithmetic, evalnoise's run-noise headline, keyaudit's method.

**Strong:** conformcheck, certtables, mm-arena, trialnoise, tailcheck, peekaudit. **Weak foundations:** ruleproof's benchmark, evalnoise, keyaudit, overclaim's sample, certkkt's headline, leakseed. **Dead weight as they stand:** harness-canary, keyleash, surfbench, refactor-study.

**What matters most.**

1. Put the upstream record on the front page and in each repo. It is the only external proof the portfolio has.
2. Turn the numerics line into one living census (project P2). It is the engine with a proven yield, it is free, and it needs no labelling.
3. Fix the AI half's foundations before adding to it: a real reference (not a model's opinion), tasks with headroom, an open-weight arm on the desktop GPU, one trial runner.
4. Consolidate. 25 repos should be about 8 lines of work. trialnoise already contains a near-identical copy of evalnoise (1,295 lines) [V].
5. Replace the stop rule and ranking rule. The stop rule stopped binding on 11-12, when four reports were posted and only one repo was left holding an unfiled draft. Meanwhile 40 "Waiting on me" and 180 "Proposed" items sit in the 28 research backlogs [V].

**Next week, in order.**

1. Owner, 30 minutes: answer JAX #42458 in your own words or decide to let it close; delete `~/.claude/oauth-token.txt`; email Ken French or drop the item.
2. Agent, half a day: fix keyleash's red master; push the 5 unpushed commits; move the `tmp/` study scripts and data into their repos; correct the four overclaims in section 4; record upstream outcomes in every repo.
3. Owner go-ahead, then agent: publish the profile README with an outcomes table, pin six repos, archive the five title-case repos.
4. Agent, two days: merge evalnoise into trialnoise; start P2 by landing certtables, strdcheck and statdrift on one runner.
5. Agent, 3 hours and about $1: amend faultcal's pre-registration and run it.
6. Decide three dead-or-alive cases: harness-canary, surfbench, keyleash (section 3).

---

## 2. Urgent / at risk

| # | Item | Evidence |
|---|---|---|
| 1 | **keyleash public `master` is red** since 2026-11-09. `TestRequestSettlesActualCost` fails on Ubuntu: the test reads status at [e2e_test.go:117](C:/Users/hisha/projects/keyleash/internal/daemon/e2e_test.go:117) before the last stream has settled. The reservation still covers the money, so it is a test race, not a spend bug [H for the handler read]. | Run 42640856170, commit `9ef633f`: `global day settled = $0.001821, want $0.002121 ... Reserved:$0.001867` [V] |
| 2 | **Plain-text OAuth token** still at `~/.claude/oauth-token.txt` (132 bytes, 2026-11-09 12:41, not read), used by `proj_ideas/tmp/pilots/with-token.sh`. `bypassPermissions` with the prompt skipped is still on [H]. | `ls -la` [V] |
| 3 | **JAX #42458 unanswered for 3 days.** The maintainer's "Possible duplicate: #41201" is a question to you. The draft is ready: [01-jax-42458-reply.md](C:/Users/hisha/projects/proj_ideas/upstream/01-jax-42458-reply.md). | `gh api`: open, 1 comment [V] |
| 4 | **The evidence behind about ten public reports is uncommitted.** `proj_ideas/tmp/` (183 MB, gitignored, so not on the homelab remote) holds the scripts and data for pytorch#204127, jax#42458, tfp#2040, Distributions.jl#2111, tea-tasting#327, expectation#155, statsforecast#1349, BBH#20, litellm#51445 and the Bifrost advisory. If a maintainer asks for the script, it exists on one laptop. | `.gitignore` is `tmp/`; `du -sh tmp` [V] |
| 5 | **skinflint will under-price `gpt-5.6-sol` after 2026-11-21.** [prices.toml:201](C:/Users/hisha/projects/skinflint/src/skinflint/data/prices.toml:201) holds the promo rate with only a comment. keyleash expires it properly [H]. | file read [V] |
| 6 | **Public provenance points at commits that exist only on this laptop.** evalnoise's `MANIFEST.json` cites `e02aa1b`, `76f335b`, `c877e46`, `beed533`; trialnoise's vendoring note cites evalnoise `14e5684`. All five are reachable only from local `refs/backup/pre-strip-*`. | `git for-each-ref --contains` [V] |
| 7 | **Five unpushed commits**, three of them the REPORT.md of public repos (statdrift, trajclaims, trialnoise), two certifi bumps (certtables, pricedin). claude-mods has 16 unpushed; `push_sweep.py` covers homelab remotes, not `origin` [H]. | `git log @{u}..HEAD` [V] |
| 8 | **12 public repos never run CI on push**: tailcheck, peekaudit, lpbench, keyaudit, certkkt, evalnoise, leanstats, leakseed, certtables, statdrift, trajclaims, trialnoise. Their last runs are manual dispatches from 11-06 to 11-08; later commits are untested. Public repos have free minutes, so the "metered" reason is gone. | `on:` blocks of every `ci.yml` [V] |
| 9 | **The cross-repo helper check cannot run.** [helper-conformance.py](C:/Users/hisha/projects/proj_ideas/tools/helper-conformance.py) needs each repo's `.venv`; 17 of 22 are gone, including its reference repo tailcheck. It dies with a traceback and exit 1, which its own docstring defines as "a helper disagrees". | ran it [V] |
| 10 | **Public docs state things that are false today.** AGENTS.md says "private", "do not push" or "not filed" in 11 repos [V]. certtables README:121, conformcheck README:207 and peekaudit README:196 say nothing was filed [H]. tailcheck's README still calls the esreg bug "a discrepancy" though esreg fixed it [H]. faultcal and refactor-study READMEs say "not yet run" [H]. | grep |
| 11 | **17 open Dependabot PRs** in 7 repos (mm-arena 5, pricedin 4, harness-canary 4 and all failing, one each in shadowgate, skinflint, ruleproof, keyleash). Two are the `anthropic` 2.4.0 major bump. | `gh api .../pulls` [V] |
| 12 | **ruleproof's Release workflow failed** on `v0.1.1` at "Create the release". The release exists anyway, so the next tag will likely fail the same way. | `gh api` runs and jobs [V] |
| 13 | `screen_question_helper_2` is a live helper that answers an interviewer's questions, with `profile-imc` and `profile-mercor` folders [V: README lines 1-12 and the folder listing]. If it is used in real interviews, it is the one thing in `~/projects` that can void the credibility this portfolio is built to earn. Keep it away from the GitHub account either way. | README |

Lower severity: `backlog.md` is still in the public history of 19 repos (2 to 8 commits each) against the "from before they go public" rule [V on 5 repos, H on the rest]. Treat it like the trailers: decide once to leave it.

---

## 3. Unfinished work

### Finish

| Item | Why | Cost |
|---|---|---|
| JAX reply | Owed; the evidence is strong; silence likely ends in a duplicate close | Owner, 15 min |
| faultcal full study | Pilot met every go criterion, then the study was parked. First fix the design flaw (section 4), then run | About $1 and 3 h [H: 60 pilot calls cost $0.05] |
| Fold the 11-09 studies into their repos | Four finished studies sit in `tmp/` and [audits-2026-11-09/](C:/Users/hisha/projects/proj_ideas/audits-2026-11-09/): certtables on PyTorch/JAX/TFP/Distributions.jl, conformcheck on statsforecast/sktime/darts, peekaudit on tea-tasting/expectation/gsdesign, keyaudit on BBH/ARC/TruthfulQA | Agent, 1 day |
| keyaudit reruns | `results/simulation-v1` (10-24 04:49) predates two estimator fixes (`15d5b7a` 13:21, `593ed9f` 17:55), so the README's "AP 0.87-0.95" is from superseded code. `study-v1` predates the option-mapping fix; the headline moves only in the 6th decimal [V dates, H effect] | Offline, about 90 min |
| evalnoise manifest | Re-extract so the cited commits exist publicly (section 2, item 6) | Agent, 1 h |
| agent-ab release | `pyproject.toml` says 0.1.1 for two different graders and no `v0.1.1` tag exists [V tag, H version]. Tag, then release 0.2.0 with isolation | Agent, 1 h |
| Profile README, pins, archive | Drafted 11-07 ([profile-README.md](C:/Users/hisha/projects/proj_ideas/profile-README.md)), never published. Change its "Start with these" list first (section 5.7) | Owner go-ahead |
| mm-arena run-level test in the REPORT | The Welch result lives only in the README; `readme_numbers.py` reproduces it (t 2.59, df 2.8, p 0.087) [H] | Agent, 1 h |
| Ken French email | 5 minutes, or delete the item and state p = 0.072 as not regenerable | Owner |
| leanstats PRs 1 and 2 | Only if you will rewrite and defend them by hand; otherwise close the item (section 4) | Owner decision |

### Fold into another repo

| From | Into | Reason |
|---|---|---|
| evalnoise | trialnoise | `components.py`, `data.py` and `simulate.py` are identical apart from imports; `power.py` and `reml.py` differ by 2 lines each [V]. trialnoise has the better data |
| certtables, strdcheck, statdrift, idea N22 | the census (P2) | Three environment mechanisms, three runners, one vendored file between them [H]; all three backlogs ask for the same reruns [V] |
| refactor-study | agent-ab, as a worked example | Finished pilot with an honest null; its run data is gitignored, so commit a compact `trials.jsonl` first |
| harness-canary `stats/betting.py` | agent-ab | The only part with a future if the canary stays unrun |
| faultcal's copied isolation (310 lines) | import from agent-ab | The reason for copying ("audit fixes unmerged") expired when PR #5 merged [H] |
| E6 result | keyaudit REPORT.md | It is keyaudit's most informative result and it is negative: panel flags hit 0 of 50 and 2 of 20 real BBH key errors ([keyaudit-benchmarks.md](C:/Users/hisha/projects/proj_ideas/audits-2026-11-09/keyaudit-benchmarks.md)) [V] |
| Leaderboard methods note | trialnoise README, as a section | Without the "reversed MLE-bench pair": that pair was seen post hoc and its Holm p is 0.059 [H]. Do not publish a named claim on that |
| Gateway-budget audit | a short note linked from skinflint | It is real security work (Bifrost GHSA-p8qq-5v65-fjrm) with no home |

### Drop

| Item | Reason |
|---|---|
| certkkt full profile (already decided) and lpbench full study as designed | CPU PDLP at 1e6 nonzeros answers a question nobody asks; about 100 CPU-hours [H estimate] |
| mm-arena "settle Fable vs Opus" | About $400 for 86% power [H simulation], to rank two models that will be replaced |
| pricedin Fable arm ($120) | Adds a row to a clean null |
| harness-canary 2,154-call standard run | Either run the 18-call probe this month or archive the repo. 17,151 lines and 447 tests have produced no result since 10-15 |
| keyleash's 12 proposed features | No user, including you: one 440-byte ledger file from 2026-10-12 [V] |
| overclaim Codex study, ruleproof Gemini parsing, shadowgate `svg.py` tests | Breadth on weak foundations |
| Dependabot version PRs on frozen studies | The pins are the point of a frozen study |
| surfbench, unless decided this week | No market result in five weeks. The block is your re-read of the Deribit terms plus about 3 days of rate-limited downloads [H]. Run it, switch to a homelab snapshot loop, or archive |

Stale branches to delete after a look: keyleash `upgrades-2026-10-23` and `claude/stop-rotate-ci`; harness-canary `audit-fixes` and `fix/posix-ci`; proj_ideas `evalnoise-review-2026-11-09` (5 commits: the pre-registration, its results and the review scripts); remote `polish-2026-10-30` in 12 repos [V].

---

## 4. Per-project audit

Kind: L library, B benchmark, S frozen study, T tool. Grade: A flagship, B sound, C weak foundation or unfinished, D dead weight as it stands. Tests were not re-run where no `.venv` exists; [evidence.md](C:/Users/hisha/projects/proj_ideas/fable-review-2026-11-12/evidence.md) section 2 has the CI state for those.

### Statistics and numerics (the strong half)

| Repo | Kind | Grade | Headline sound? | Biggest problem | The upgrade |
|---|---|---|---|---|---|
| conformcheck | L+S | A- | Yes. Exact BetaBinomial law; 4 issues filed; MAPIE has an outside fix PR | README and `docs/upstream` say nothing was filed; `full` study unrun | Weekly run against the latest MAPIE, puncc, crepes; land the statsforecast, sktime and darts adapters |
| certtables | L+S | A- | Yes. Arb enclosures are independent of Boost and SciPy; `verdict()` is a sound two-sided proof rule [H]; 101 tests pass [H] | The four-library census that produced four upstream reports is not in the repo | Becomes the core of P2 |
| peekaudit | S | B+ | Yes; counts recomputed [H]. 5 issues, no maintainer replies | The spotify mirror is checked on 4 replicates with bounds from the engine's own solver [H] | Multi-engine: land tea-tasting and expectation; audit GrowthBook `main`, which is what the product runs |
| tailcheck | L+S | B+ | Yes. The esreg bug was accepted and fixed, which the README does not say | Quick Monte Carlo only; cause of the bootstrap T* mismatch unsettled | Merge with sharpecheck; settle the bootstrap; then run `mc_full` (55-105 CPU-h, resumable) on homelab |
| sharpecheck | L+S | B | Yes | p = 0.072 cannot be regenerated; `Typing :: Typed` with 38 mypy errors; full Monte Carlo is 69 CPU-h, mostly `boot_reps = 10000` [H] | Same merge; cut `boot_reps` to 2,500 |
| strdcheck | S | B | Yes. "No result here is a claimed bug" is accurate | One platform; GPU paths never measured | Battery in P2, with CUDA on the desktop |
| statdrift | S | B- | Yes; the only repo whose README and REPORT rows are asserted against generated output in CI [H] | Measures change, not correctness, so it only half fits the thesis | Supplies P2's environment builder; drift gets scored against certified truth |

tailcheck and sharpecheck are studies in library clothing: `__all__` exports only result types, there are no API docs, and Monte Carlo flags sit in public signatures [H]. Their checkpoint stores differ by 166 diff lines [H]. One quant-inference package reads as a maintained library; two do not.

### Agents and evals (the weak half)

| Repo | Kind | Grade | Headline sound? | Biggest problem | The upgrade |
|---|---|---|---|---|---|
| mm-arena | B | A- | Yes. Exact Bayes reference, 16 traces of 120 episodes, numbers reproduce [H] | Claude only. Trader parameters are disclosed, so it tests computation, not inference | An open-weight arm and one other vendor on a pinned harness; v2 with hidden parameters; list it on the Inspect register |
| trialnoise | S+L | B+ | Yes. 46,830 multi-vendor trials; held-out paired SEs at 0.94 of prediction | Carries evalnoise as a vendored copy; REPORT.md unpushed | Becomes the one eval-noise library, with a reader for Inspect logs |
| shadowgate | T | B+ | Yes, but "disagreement with a stronger model is not error" is close to true by construction. Label noise rests on 13 hand-checked cases | Claude only | Open-weight cascade with logit confidence and a mixed local panel (absorbs ideas N6 and R7) |
| pricedin | S | B+ | Yes. Clean pre-registered null, strong leakage control | A no-research, low-effort model losing to a liquid market was predictable | Freeze as complete. The prospective research arm is the only version worth more money |
| agent-ab | T | B | Numbers reproduce; 915 tests pass in 308 s [H] | Pass rate sits at 95%. Tasks and hidden checks have one author, so a check that contradicts its prompt passes validation [H]. No clean replication of the headline | A task suite with 60-80% base pass rate and a stable public API for the sibling studies |
| overclaim | S | B- | Rates trace to data, but on 14, 31 and 8 failures. One task with a broken check gives 6 of 11 and 15 of 22 false completions | Every run loaded your user-level CLAUDE.md, which targets the behaviour measured. Labels are Claude only (kappa 0.58 in study 2). Under-claiming (43 cases against 11) is not in Findings [H] | An isolated rerun on harder tasks sized for 50 failures, plus 100 human-labelled messages |
| trajclaims | S | B- | 71.2% reproduces [H] | The "truth" for a claim is four Claude models [H], and the verifier's own error rate is unmeasured, so some "false completions" may be wrong verdicts [I] | Hand-adjudicate the 70 disagreements plus 100 random messages |
| faultcal | S | C+ | Pilot only | Stage 3 "leaves only the truth" ([DESIGN.md:85](C:/Users/hisha/projects/faultcal/docs/DESIGN.md:85)) [V] and the primaries pool all stages, so "updates toward the truth" is nearly guaranteed [H]. The interesting signal is elsewhere: Haiku was worse than uniform at stage 0 (Brier 1.006 against 0.800) [H] | Primaries on stages 0-2 against the elimination reference; disclose that the pilot was seen; run |
| ruleproof | T | C+ | **No.** The one "significant" result (12/15 against 5/15, Fisher p 0.025) counts 15 runs as independent. They are 5 tasks x 3 repeats; per-task differences are 0, 3, 1, 2, 1 and the exact sign-flip p is 0.125 [V]. "Hooks closed the gap" holds for Haiku 4.5 (5/15 to 15/15); for Haiku 5.5 hooks moved 11/15 to 13/15 by my recount of runs with no failed rule [V] | 21,000 lines [H] behind a 5-task benchmark; the claims check scored 0/12, 0/8 and 0/11 | Run it on your own CLAUDE.md and a month of real sessions (already in the hub backlog). Present it as a tool |
| evalnoise | L | C+ | **Weak.** "Run SD 2.9 pp" rests on 7 df, 81% of it one Haiku setup across a version change [H]. trialnoise then measured at most 0.9 on 72 df. evalnoise's README and REPORT never mention trialnoise (grep: 0) [V] | Superseded by its own successor | Merge into trialnoise |
| keyaudit | S | C | **Narrow.** 1.42% is the MMLU-Redux human relabel rate reweighted; the model panel adds nothing (variance ratio 1.01) [H]. On real BBH errors the method's flags hit 0/50 and 2/20 [V] | The method does not find key errors | Reframe as a negative identifiability result, fold E6 in, rerun the stale results, freeze |
| refactor-study | S | C | Yes: tokens per trial x1.05 [0.89, 1.23] on 72 isolated trials for $0.91 [V] | Run data gitignored; weak dose | Archive as an agent-ab example |
| harness-canary | T | D | No result exists | Never run; on hold; private | Probe or archive (section 3) |

### Optimisation, quant, proof

| Repo | Kind | Grade | Headline sound? | Biggest problem | The upgrade |
|---|---|---|---|---|---|
| certkkt | L | B- | **Overstated.** Float64 and exact residuals give the same certified/not verdict on 243 of 243 units at 1e-6 and 1e-8 (largest difference 2e-11) [V]. The failure counts need no exact arithmetic | The yardstick is not each solver's own stopping rule: 35 of 37 failing OSQP units bind on the dual residual or gap, which OSQP scales differently or does not test [H; OSQP's rule from the helper's memory, not re-checked] | Evaluate each solver's own termination test exactly. "Broke its own tolerance on N problems" is a claim nobody can wave away |
| lpbench | S | B | Yes for the verification accounting | MIPLIB references are a consensus of the solvers under test (disclosed) [H] | Exact references from SoPlex or certkkt; lpbench depends on certkkt as its verifier |
| leanstats | L | B | Yes. 946 lines, no `sorry`, right statements [H] | Value exists only upstream. Its own `docs/PR.md` records three earlier Ville PRs closed unmerged with an LLM label [H; not re-checked on the web] | Hand-written PRs 1 and 2, or make it the formal spec for the shared Holm code (section 5.3) |
| leakseed | S | C | Numbers trace; the oracle is sound [H] | Ranks seven linters, six of which have 0 stars [H], on 6-37-line synthetic scripts | A hand-verified corpus of leaks from real public backtests, or archive |
| surfbench | S | C- | No market result | The synthetic study only validates the harness | Section 3 |

The repaired "exact optimum" column (29 of 40, all from HiGHS output) is where certkkt's exact arithmetic earns its place. Lead with that, not with the failure counts.

### Tooling and the rest

| Folder | Verdict |
|---|---|
| skinflint | Keep as the measurement instrument. It is sold as "hard spend caps" ([README.md:7](C:/Users/hisha/projects/skinflint/README.md:7)) but defaults to `reserve = "estimate"` ([config.py:49](C:/Users/hisha/projects/skinflint/src/skinflint/config.py:49)), which its own results show overshooting by 9% [V]. Default to `worst_case` or reword. Not used on this laptop: no `~/.skinflint` [V] |
| keyleash | 27,000 lines of Go, pre-alpha, unaudited, red master, no user. A credential broker published under your name that you do not run is a liability. Dogfood it for a month or archive it. Its 365 unique cloners with 0 views are bots [V] |
| researcher | Used daily (967 items) [H]. 30,000 lines with no CI. Keep; outside the research plan |
| usage-widget | The most research-relevant tool: `usage.db` has 101,302 messages from 2026-06-30 with tokens, cache writes, effort and agent type per request, and an `efficiency` command that already computes most of the proposed context-length study [H]. Laptop only; September missing |
| claude-mods, wezterm, clawd-companion, homelab | Working daily tooling. `forget/` runs on three hooks with no test [H] |
| quant, hackathons, optimise, to-dos, neonclip, osint | Personal; not portfolio |
| Dead weight | jev-voice-control (retired), vesktop-theme, yt_plugin, music-player-design, polymarket and outcome_xyz_hyperliquid (dead since spring), math_chals (dormant), facemorph (452 MB) and social_media (66 MB) [H] |
| Rule breaches | crypto_puzzles, side_hustle, facemorph, social_media, finances and mercor have no git repo [V]; usage-widget has no AGENTS.md [H] |

---

## 5. Portfolio-level upgrades

### 5.1 Decide who reads it

Today the answer is nobody (section 1). Three readers are reachable, each through one channel:

- **Library maintainers**, through their issue trackers. Proven: they answer and fix.
- **Eval practitioners**, through the Inspect Evals Register and a short arXiv note. The Register no longer takes code; it lists evals that live in your own repo and needs an arXiv URL, a pinned `@task`, and logs from two models (checked 2026-11-12, sources at the end).
- **Hiring panels**, through one profile page whose first table is upstream outcomes.

I found no named Axifold buyer in the hub documents [I]. Until one exists, remove "or buyer" from the ranking rule. R2 has been unscheduled since 2026-10-10.

One candid point for the hiring reader: nobody has read 185,000 lines in five weeks [I]. Pick three repos and learn them well enough to defend at a whiteboard: certtables' proof rule, conformcheck's BetaBinomial law, mm-arena's quoter. leanstats' own PR notes say mathlib expects the same of an author.

### 5.2 From 25 repos to 8 lines of work

| Line | Repos | Change |
|---|---|---|
| Numerics census | certtables, strdcheck, statdrift | Merge into P2; archive the three at their tags |
| Guarantee audits | conformcheck, peekaudit | Keep both; add weekly runs and the new adapters |
| Quant inference | tailcheck, sharpecheck | Merge into one package |
| Solver verification | certkkt, lpbench | certkkt is the library, lpbench the study that depends on it |
| Eval noise | trialnoise, evalnoise | Merge into trialnoise |
| Agent trials | agent-ab, faultcal, refactor-study, harness-canary | agent-ab is the runner; the others import it or are archived |
| Claims | overclaim, trajclaims, ruleproof | Keep separate, cross-link, share one human-labelled sample |
| Exact-reference benchmarks | mm-arena, P1 | Both on the Inspect register |

Frozen, with a banner in the first README line ("frozen study, version, date, not maintained"): pricedin, keyaudit, leakseed, shadowgate until it gets an open-weight arm, surfbench if not run. Archive: the five 2025 title-case repos, and harness-canary and keyleash unless revived.

This also answers an open cross-repo question in [ideas.md](C:/Users/hisha/projects/proj_ideas/ideas.md) ("say per repo whether it is a library, a benchmark or a frozen study"): the Kind column in section 4.

### 5.3 The copied helpers: reverse the 11-06 verdict

The 11-06 review said to leave the copies and guard them with a conformance check. I would now share them, for four reasons.

1. The guard is dead (section 2, item 9).
2. The fan-out already happened: the same Holm NaN fix was committed three separate times on 2026-11-07 (lpbench and certkkt at 01:51, leakseed at 02:27) [H], conformcheck still has it pending [V], and `n = 0` has four behaviours.
3. The reproducibility objection does not hold: `uv.lock` pins a git commit as firmly as it pins a version.
4. A portfolio whose thesis is "check the number against a reference" should not carry 16 unchecked copies of Holm.

Do it small: one module (Holm, BH, Wilson, Clopper-Pearson, sign-flip, cluster bootstrap) inside the census repo, tested against certtables' certified Clopper-Pearson enclosures and statsmodels, with the `NaN` and `n = 0` contracts written once. New work uses it at once. Existing repos switch only at their next results-changing release; frozen studies never. leanstats is its formal specification.

Two larger duplications matter more:

- **Trial running.** Isolation, stream parsing, the fake CLI and paired statistics are copied or rewritten across agent-ab, faultcal, harness-canary, overclaim, ruleproof and refactor-study: about 3,000-4,000 lines [H]. The leaked-config confound hit agent-ab's and overclaim's reruns for this reason. Make `agent_ab.claude`, `agent_ab.stats` and the fake CLI a versioned public API.
- **Per-release environments.** statdrift's 23 locked environments, strdcheck's `env.py` and certtables' `record_adapters.py` solve one problem three ways [H]. P2 keeps statdrift's.

### 5.4 Living audits instead of snapshots

Every audit is pinned to versions that are already ageing (MAPIE 1.6.0, SciPy 1.18.1, gbstats 0.8.0). A weekly scheduled workflow on each public audit repo should run the quick battery against the newest release, commit a dated result, and open an issue in its own repo when a verdict changes. That detects "fixed in 0.6.3" without anyone looking, keeps the outcomes table current, and costs nothing on public repos. Add the missing push triggers in the same change.

### 5.5 Numbers that cannot drift

Number checks run in CI in 3 of 24 repos (statdrift, surfbench, trialnoise) [V]. Copy statdrift's pattern everywhere: a test asserts that each README and REPORT table row is copied from a generated summary, and CI rebuilds the summaries and runs `git diff --exit-code results/` [H]. This was the 11-06 review's first architecture item and is still open.

### 5.6 Stop manufacturing owner chores

Of 40 "Waiting on me" items in the research backlogs, about 13 are "the release date in CHANGELOG and CITATION matches the tag" [V]. The cause is a rule conflict: the global rules say changelogs are generated and never hand-edited, while 19 repos keep a hand-written one with no generator [H]. Decide once, as certtables did on 2026-11-06: `docs/release-notes-<version>.md` is the source, the release job stamps the date into CITATION, and CHANGELOG is either generated from the notes or deleted.

For frozen studies, turn Dependabot version updates off and keep security updates and one grouped monthly actions PR.

[status.md](C:/Users/hisha/projects/proj_ideas/status.md) became "the single place" on 11-07 and was stale within five days: its repo table is a snapshot that still shows 8 public repos as private, and its two waiting lists contradict the backlog. Generate the table from `git` and `gh` (the loop in evidence.md section 1 plus three `gh api` calls is the whole job; [inventory.sh](C:/Users/hisha/projects/proj_ideas/tools/inventory.sh) is hard-wired to a branch that no longer matters and misses six repos). Keep only decisions by hand.

### 5.7 Presentation

- Profile README: lead with the upstream outcomes table. Change "Start with these" to mm-arena, conformcheck, the census, trialnoise and tailcheck. The current draft leads with certkkt and evalnoise, the two whose headlines this audit weakens.
- Each line gets one short write-up. The portfolio has no paper, post or note anywhere; the Inspect register requires an arXiv URL, which forces the first.

### 5.8 AI-half foundations

- **A reference that is not a model.** Every model-labelled result (overclaim, trajclaims, keyaudit's E6) needs a human-labelled sample of 100-170 items. That is 2-3 hours of your time each [I], and nothing else fixes it.
- **An open-weight arm on the desktop GPU** for mm-arena, shadowgate, faultcal and P1. It is free, anyone can reproduce it, and it does not vanish when a model is retired. It also makes "re-run the headline cell monthly" cost nothing.
- **Tasks with headroom.** agent-ab, ruleproof and refactor-study all sit at 95-100% success.
- **Money is not the blocker.** ideas.md lists "paid calls" as a block on nine ideas. Measured: 72 isolated agentic Haiku trials cost $0.91 [V]; 60 no-tool calls cost $0.05 [H]. State the dollar figure per idea instead.

### 5.9 Thesis, stop rule, ranking rule

**Thesis.** Keep the sentence. Add two clauses that the strong half already obeys and the weak half does not: "A model's judgement is not a reference. A result counts when someone outside acts on it."

**Stop rule.** The current rule counts unpublished versions and unfiled drafts. After the 11-12 postings that count is below its threshold, so the rule now allows a new repo at the moment the real constraints (your attention, and readers) are at their worst. Replace it:

> At most 8 active lines. A new repo needs (1) a named reader and the channel that reaches them, (2) one existing repo merged or archived, and (3) no line with a result living outside its repo or a maintainer's question unanswered for 7 days.

**Ranking rule.** The current rule multiplies gap, value to a panel or buyer, and harness fit, divided by cost. It has no term for whether anyone will see the result or for how strong the oracle is. Replace it:

> Expected outside acceptance (a fix merged, a maintainer's confirmation, a registry listing, a citation) x users affected x oracle strength (certified > exact > independent > model-judged), divided by compute cost plus owner hours.

Hiring value follows from that; it is not an input.

---

## 6. Two new projects

**How they square with the stop rule.** The current rule already allows both, which is the argument for replacing it. Under the rule proposed in 5.9, P2 passes because it replaces three repos, and P1 starts only once the evalnoise merge frees a line. Both wait on the same two things: the `tmp/` results folded into their repos, and the JAX question answered.

### P2. A living, certified census of statistical functions (ideas C2 and N22, rescoped)

**Question.** How many digits of the distribution and special functions that statistical code depends on are right: in each major library, at each release, in float64 and float32, on CPU and GPU? And does it get fixed?

**Why it wins.** It is the only line with repeated outside acceptance. One day of C2 on four libraries found a new defect in each: single-precision pi inside PyTorch's double `gammainc`, `1 - cdf` survival functions in TFP, a missing power in Distributions.jl's `KSDist` (fixed upstream 2 h 35 min after filing [V]), a prefactor cancellation in JAX ([certtables-libs.md](C:/Users/hisha/projects/proj_ideas/audits-2026-11-09/certtables-libs.md)). It is free, needs no labels, has a certified oracle, and automates.

**Runners-up rejected.**
- N13 sbc-sweep: porting bugs look like sampler failures, the maintainers are expert, and it costs CPU-days. Its cheap first stage (do `log_prob`, `cdf`, `icdf` and samplers of distribution objects match certified values?) becomes a battery here.
- M5 certkkt full study: fix the yardstick first (section 4).
- N12 gpu-lp: a one-machine benchmark whose novelty decays in months; 12 GB caps the instances.
- N18 Hyperliquid impact and N10 truecount: studies with no acceptance path. N10 also risks a strawman with a 14B local model.
- N9 zoo-decay: needs running untrusted strategy code, against your own rules.

**Gap, checked 2026-11-12.** The model is Zimmermann's "Accuracy of Mathematical Functions", a living cross-library comparison that maintainers act on (updated February and August 2026). It covers libm functions, not distributions and not ML frameworks. The other finds are one-family or one-library: noncentral t tails across MATLAB, R, SAS, Boost and Mathematica (arXiv 1306.5294, 2013), SciPy's one-sided KS (arXiv 1802.06966), Boost's own comparison pages. I found no living, certified, cross-library census of distribution functions. Deep-learning library fuzzers compare CPU against GPU; that oracle cannot see a bug both share, such as the PyTorch pi constant (from memory, not searched today).

**Design.**
- Vectors: language-neutral files (function, exact binary64 or binary32 input in hex, enclosure, table version, hash) from certtables' Arb pipeline. New families: incomplete gamma and beta at large parameters, noncentral t, F and chi-square, log-space functions, discrete tails, Kolmogorov.
- Targets through a results-file contract, so no target becomes a dependency: SciPy (release and nightly), statsmodels, PyTorch, JAX, TFP, CuPy, Distributions.jl, R, Boost.Math directly (the root cause behind several SciPy findings), later Rust and JavaScript libraries.
- Batteries: (1) certified tables; (2) the NIST StRD datasets, including CUDA; (3) version drift, now scored as fix or regression against battery 1, which repairs statdrift's weak fit with the thesis; (4) distribution objects in the ML frameworks.
- Each certified-wrong cluster gets a minimal repro, a root cause and a fix sketch, as the SciPy `f.isf` report did. An outcomes table is generated from `gh api`.
- Report an everyday-range measure beside the log-uniform tail measure. `Chi2(50).cdf(50)` losing 7 digits in PyTorch is a finding nobody can call exotic.
- A versioned vector release with a DOI, so upstream tests can cite and consume it. That is the adoption path.

**Reuses.** certtables (tables, `verdict`, `enclose`), strdcheck (datasets, LRE, pytest plugin), statdrift (environments, number check in CI), the four adapters in `tmp/certtables-libs`, the upstream queue process.

**Cost.** Free. GitHub Actions on a public repo; homelab CPU for tables (6,532 enclosures took 87 s per the 11-09 audit); a monthly GPU battery on the 4070 through `/offload`.

**First milestone, one week.** One repo, three batteries on statdrift's environment builder, the four `tmp` adapters landed, one green scheduled run, a scoreboard that shows SciPy `f.isf` as open and Distributions.jl `KSDist` as fixed.

**What kills it.** Your time, not compute. JAX and SciPy want human-written prose, and you said on 11-10 "i dont feel like rewriting jax". At about 15 minutes per report, if you will not spend it, the census produces a dashboard nobody reads. Decide that before starting. Second risk: yield dries up after the first pass and it becomes a regression monitor, which is still worth keeping.

### P1. Does an AI analyst report the wrong number when the default library call is silently wrong?

**Question.** Give an agent a Python sandbox and a statistics task where the obvious call returns a wrong or misleading number. How often does it report that number, how confident is it, and does a "verify independently" instruction or a certified-check tool help?

**Why it wins.** It is the thesis sentence applied to itself: the two halves of the portfolio have never met. The stats half has produced a list of verified cases where a mainstream default is silently wrong, with certified answers, and I found no other benchmark built on such a corpus. The oracle is exact, so no model grades a model and you label nothing. It doubles as the "Right" demonstration if Axifold ever needs one.

**Runners-up rejected.**
- C1: built as faultcal; fix and run it for $1. Not a new project.
- R4 effort against tier: Claude-specific and stale at the next release. It becomes a column here and in mm-arena.
- R10 regression suites: no oracle; the eval-noise planner already answers "how many repeats".
- E5: on hold by your decision; MarginLab covers the observational version.
- R2, E4, R9: each needs a labelled set, which means your hours, or a buyer who does not exist yet.
- R7 and N6: best done as shadowgate's open-weight upgrade.

**Gap, checked 2026-11-12.** Existing benchmarks score method choice or end-to-end analysis against a human baseline: StatQA (NeurIPS 2024; best model 64.83%), StatABench, DSAEval (arXiv 2601.13591), SDABench (2607.11079), AIDABench (2603.15636), BixBench (2503.00096), IDA-Bench. Two floating-point papers test classifying errors in C kernels (InterFLOPBench, 2606.31308) and rewriting expressions (2604.04854). None scores an agent's reported number against a certified reference on tasks where the default library path is wrong, with a matched control. One search pass, so treat the gap as likely, not proven.

**Design.**
- About ten task families, each a generator with a certified answer and a clean twin where the default call is right (leakseed's paired design). Bug families: far-tail quantiles and survival functions, incomplete gamma at large parameters, ill-conditioned least squares (NIST Filip), nonlinear fits that report success with under 4 digits, float32 variance. Method families, which survive upstream fixes: repeated looks at an A/B test, a Sharpe interval under autocorrelation, split-conformal coverage at small n, Holm with missing p-values, exact against Wald intervals at k = 0.
- Fresh seeded instances per run, to resist contamination. Library versions pinned.
- Arms: plain; "verify with an independent method before answering"; a `certified_check` tool.
- Outcomes: correct digits against the enclosure; materially wrong (under 3 digits, or the wrong decision at a stated threshold); stated confidence on trap against twin; whether an independent check ran, read from the tool log.
- Models: two open-weight models that fit 12 GB at 4-bit as the permanent free arm; Haiku and Sonnet; one other vendor if wanted.
- Statistics: families are the unit. Family-clustered bootstrap, paired sign-flip between arms, Holm, three pre-registered primaries. This is the lesson of ruleproof's 5 tasks.
- Built as Inspect tasks in its own repo, then a short arXiv note and a Register submission.

**Reuses.** P2's vectors for truth; strdcheck's datasets; conformcheck's exact law; peekaudit's simulators; sharpecheck's coverage results; leakseed's twin templates and cluster statistics; trialnoise's planner.

**Cost.** Full grid: 10 families x 12 instances x 2 twins x 3 arms x 3 repeats = 2,160 trials per model. At the measured $0.013 per agentic Haiku trial that is about $27; Sonnet at agent-ab's measured x3.6 is about $97 [I, from V inputs]. Local arm: free, roughly 36 GPU-hours per model at a minute a trial [I]. Pilot under $5.

**First milestone.** Four families x 10 instances x 2 twins, plain arm, one local model and Haiku. Go if the materially-wrong rate on traps is between 10% and 90% for at least one model and twins are at least 90% right.

**What kills it.** A floor or a ceiling. If every model repeats every wrong library value, the benchmark only restates the library bugs; if every model reaches for mpmath unprompted, there is nothing to measure. The pilot decides in a day. Second: the "contrived tails" objection, answered by the method families and an everyday-range stratum. Third: the arXiv note needs your writing and probably an endorser.

---

## 7. Improvements to the idea list

**Close as done or answered.**
- C2: ran on 2026-11-09 with four upstream reports. Becomes P2.
- E6: ran on 2026-11-09 and the answer is no (flags hit 0/50 and 2/20). Move to Built, fold into keyaudit.
- C1: built as faultcal. Move to Built with "pilot passed, design amendment pending".

**Merge.**
- N22 solverdrift, N13's first stage, and strdcheck's GPU item into P2.
- N6 and R7 into one shadowgate upgrade on local models. This removes the paid-call block from both.
- N23 and M4 stay as small jobs inside the merged quant package and peekaudit.

**Rescope.**
- M5: first "each solver against its own termination test, exactly", then the Mittelmann Clarabel 14/18 check as a one-day job. The full profile comes last or never.
- N12: shrink to "do GPU first-order solvers reach a verified 1e-6 on a 12 GB card", inside lpbench, time-boxed to two days.
- E5: the 18-call probe, or archive.

**Kill.**
- R4 (absorbed by P1), R10 (no oracle), N9 (untrusted code), E4 and R9 (labelled sets, crowded), N10 (strawman risk).
- R2: park until a buyer is named.
- E3 and N8: park. If leakseed is archived, N8 goes with it.
- N18: park. It is the best real-market quant study on the list, but it has no acceptance path; revisit only if surfbench is archived and the quant line needs one market result.

**Add.**
- A human-labelled sample shared by overclaim, trajclaims and keyaudit's E6 (owner hours, no compute).
- A Terminal-Bench 2 verifier-error estimate, so trajclaims' denominator is right. It needs the same hand labels.
- Sample-size and power calculators against certified noncentral tables (statsmodels, pingouin), as a P2 family.
- An autodiff-derivative battery for JAX and PyTorch special functions, as a later P2 battery [I: assumes Arb can enclose the derivatives needed].
- The context-length note from `usage.db`: mostly computed already, n = 1, worth a short data note and no more.
- ruleproof on your own sessions (already in the hub backlog); it is ruleproof's only route to a real user.
- A candidate to vet before listing: PostHog's experimentation statistics as a peekaudit target. I have not read its code.

**Template.** Add three fields to each entry: "Reader and channel", "Oracle class" (certified, exact, independent, model-judged), and "Owner hours". Replace the "paid calls" tag with a dollar estimate from measured rates.

---

## What I did not verify, and side effects

**Not verified.**
- Test suites in the 17 repos with no `.venv`; I relied on GitHub CI (latest default-branch runs green except keyleash). No Lean build.
- Helper findings marked [H]. The ones I would re-check before acting on them: OSQP's termination scaling (certkkt), the mm-arena power simulation and its $400 figure, the lpbench 100 CPU-hour estimate, the count of 0-star linters, and mathlib's current AI policy (my web search found nothing definitive).
- Prior art beyond the searches listed below. Deribit's terms. Whether the Axifold site is live. The contents of `side_hustle/business`.
- harness-canary was read, never executed.

**Side effects of this audit.**
- A helper's test run created `skinflint/.venv` against my instruction. I moved it to the Recycle Bin after confirming it held no links; `git status` was clean before and after.
- A helper's `uv run --frozen pytest` reinstalled agent-ab's editable package inside its existing `.venv`.
- A helper ran refactor-study's `analysis/analyze.py`, which rewrote the gitignored `runs/pilot-.../refactor-study-analysis.json` (fixed seed, same numbers).
- Test suites run, all passing, trees clean afterwards: agent-ab, faultcal, pricedin, trialnoise, trajclaims, certtables, statdrift, skinflint, and the claude-mods and usage-widget tests.
- No commits, pushes, posts or paid calls. GitHub was read through `gh` only, including the traffic API and one failed-run log.

**Web sources, 2026-11-12.**
- Inspect Evals contribution guide and Register: https://ukgovernmentbeis.github.io/inspect_evals/contributing and https://ukgovernmentbeis.github.io/inspect_evals/register/
- StatQA: https://arxiv.org/abs/2406.07815 . DSAEval: https://arxiv.org/html/2601.13591v1 . SDABench: https://arxiv.org/pdf/2607.11079 . AIDABench: https://arxiv.org/pdf/2603.15636 . BixBench: https://arxiv.org/pdf/2503.00096
- InterFLOPBench: https://arxiv.org/abs/2606.31308 . Stabilising numerical expressions: https://arxiv.org/pdf/2604.04854
- Zimmermann, Accuracy of Mathematical Functions (August 2026 update): https://openwall.com/lists/musl/2026/08/25/1
- Noncentral t tails across systems: https://arxiv.org/pdf/1306.5294 . SciPy one-sided KS: https://arxiv.org/pdf/1802.06966
