# GRIN Graded-Response Models for the Response-Mode Ladder — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and train GRIN's graded-response models for the first two rungs of the stimulus/dimension ladder, wire them into the live blob task so early stopping can run, and deliver the four stage-0 simulation results that gate the programme.

**Architecture:** Two new sibling design modules beside `grt_model.py`/`grt_model_3x3.py` — never an n-D generalisation. Each rung gets **two** amortised nets: a *joint* net on the full identification table, and a *marginal* net on the single-dimension table that blocked collection produces. Both modes are then estimated by nets of the same family, so divergence between response modes is not confounded with divergence between estimators. One flat script per stage-0 question. The released 2x2 contract is untouched.

**Tech Stack:** NumPy/SciPy (exact likelihood), plain PyTorch (`NPEModel` already accepts `in_dim`/`param_dim`), pytest, stdlib `http.server` for the fit endpoint.

**Spec:** `~/projects/melanoma-identification/grt3/DESIGN.md` (decisions of 2026-11-03) plus the ladder and blocked micro-structure settled in conversation 2026-11-03 (recorded below). Supersedes `~/.agents/handoffs/HANDOFF-grin-stage0-sims.md`, which Task 12 deletes.

**Repos:** `~/projects/grin` (primary), `~/projects/melanoma-identification` (the `/fit` endpoint only). Commit this plan to `grin/docs/plans/2026-11-03-graded-response-models.md` in Task 1.

---

## Context

The 2x2 melanoma study produced a collapse signature: on incongruent trials one dimension is carried and the other falls to exactly chance, 64% of responses are congruent labels, and the uncontrolled third feature has ~8x the effect of the feature actually being judged. That says the effective dimensionality of the identification space is below the nominal one. Testing it needs a design where a rank-1 / rank-2 / rank-3 comparison exists, which the saturated 2x2 cannot provide.

The programme that follows is a ladder of six runs on controlled blob stimuli, then the same ladder on skin lesions. Each rung is a pair: the same stimuli judged **jointly** (all features within a trial) and **blocked** (one feature per mini-block, stimuli repeated in a fresh random order with a new feature prompted). Checkpoints fall after each pair.

| Run | Design | Response mode | GRIN module | This plan |
|---|---|---|---|---|
| 1 | 2 features × 2 levels | joint | `grt_model_2x2_graded.py` | Phase A |
| 2 | 2 features × 2 levels | blocked | same module, marginal map | Phase A |
| 3 | 3 features × 2 levels | joint | `grt_model_2x2x2.py` | Phase B |
| 4 | 3 features × 2 levels | blocked | same module, marginal map | Phase B |
| 5–6 | 3 features × 3 levels | both | — | **out of scope** |

**Naming.** File names use the repo's existing factor-product convention (one factor per feature), so three features at two levels is `2x2x2`. Murray's conversational shorthand is features × levels, so his "3x2" is this plan's `2x2x2`. Note the live collision: the existing `src/grt_model_3x3.py` is **two** features at three levels and is unrelated to the ladder's top rung.

Runs 5–6 (three features × three levels, 27 stimuli) are excluded by decision 2026-11-03. They sit behind two checkpoints, and their prior needs a different mean-region convention: with three stimulus levels the middle level should land *between* the two criteria, which makes "about the same" veridical for the first time. That convention is better set from the criteria actually recovered in runs 1–4 than guessed now.

The work is sequenced so data collection is not blocked on simulation. Rung-1 models and the live fit endpoint land first (Tasks 1–5), which is everything runs 1 and 2 need. The stage-0 sims (Tasks 6–8) and the whole of rung 2 (Tasks 9–11) then proceed while that collection happens.

---

## Global Constraints

**Environment — verified, not assumed.**
- `~/projects/grin/.venv` **does not exist on this machine.** `.envrc` is `use uv`, which creates it on first direnv entry. First step of Task 1 materialises it; every later command runs through it.
- **No CUDA GPU.** Intel UHD 620 integrated graphics, 8 cores, 15 GB RAM (~7 GB free). All training is CPU-only; do not add device-selection code or assume `.cuda()`.
- Scripts need `PYTHONPATH=.` from the repo root (`import src` fails otherwise).
- Measured on this machine: `src.grt_model.bvn_cdf` runs at **0.16–0.23 M evaluations/s** single-threaded (48-node Gauss-Legendre). All corpus budgets below derive from that number. Corpus generation, not training, is the bottleneck — chunk it over the 8 cores with `multiprocessing`.
- Background anything over ~30 s with `nohup python -u > logfile` (never `timeout … | tail`, which discards a killed job's output and still exits 0).

**Conventions.**
- Sibling-per-design: new modules beside existing ones, no shared driver, no generalisation. Honest duplication is preferred to abstraction. **No string-mode dispatchers** — a separate fit module per (design, mode) pair, not one function switching on a `mode=` string.
- Released files are read-only: `src/grt_model.py`, `src/data/generator.py`, `src/models/network.py`, `src/models/heads.py`, `scripts/train.py`, `src/api.py`, `results/models/npe_model.*`.
- Variable-N training is mandatory (the in-session stopping rule depends on it): log-uniform base trial count over `trial_range=(5, 500)` with `imbalance=0.35` per-stimulus attrition — the `src/data/generator.py:40-42` defaults. Do **not** adopt `src/config.py:37`'s `(1, 1000)`; that discrepancy is an open WORK.md item, stay out of it. N reaches the net as `log10(trials)`.
- Prior conventions carried over: `z_max=3.0`, `r_max=0.9`, `bound_range=(0.75, 3.0)`.
- Identification: decisional separability throughout, unit variances, lower criterion per dimension fixed at 0, upper criterion a positive estimated spacing (the `grt_model_3x3.py` convention).
- Mean-region convention for both rungs: L-level means below the lower criterion, H-level above the upper, so "about the same" is never the designed truth. Document it in each module docstring as a revisitable prior choice, in the manner of `grt_model.py:22-27`.
- Results to `results/stage0/`; checkpoints to `results/models/` with a provenance manifest mirroring `scripts/train.py:72-76`.
- `git add` by explicit path — never `git add -A`; another session may be editing the same live-state files.
- Progress in `grin/WORK.md` (`analysis` stream, task "graded-response models + stage-0 sims") mirrored by one line in `melanoma-identification/WORK.md`. No second progress file.

**Blocked-mode micro-structure (settled 2026-11-03).**
- Alternating mini-blocks of ~20 trials, one feature per mini-block, cycling through features. A **feature-complete cycle** is 2 mini-blocks at rung 1 (40 trials) and 3 at rung 2 (60 trials); a fit happens at the end of each cycle, never mid-cycle.
- Stitched blocked data is the product of its marginals by construction, so ρ is forced to 0 whatever the truth. Blocked-mode inference and stopping therefore key on the **means model only**: per-stimulus means per dimension, criteria, perceptual separability per dimension, and (rung 2) rank of the mean matrix. Correlation and the PI/RHO1 distinction are joint-only.
- Everything is reported in **two currencies**: responses per dimension (the information unit, in which the modes are matched) and total trials (the time unit, in which blocked costs 2–3x). Never report one alone.

**Stopping rule (as specced, parameters to be fixed by Task 7).**
- Floor: no check before 25 responses/stimulus per dimension. Checks every 20 responses/dimension thereafter — which in joint mode is every 20 trials and in blocked mode every feature-complete cycle, so the checks are information-matched by construction.
- Commit: identical modal class on two consecutive checks, both at modal probability ≥ τ, then +40 confirmation responses/dimension, then re-check. Hard ceiling 150 responses/stimulus per dimension.
- Class set differs by mode: joint = corr(PI/RHO1/free) × PS per dimension; blocked = PS per dimension. Rung 2 adds rank to both.

---

## Review Focus

1. **Zero- and tiny-count rows at the 25/stimulus floor.** Featurisation divides counts by trials and takes `log10(trials)`; a stimulus not yet sampled must produce finite features or a documented precondition the fit endpoint enforces. Tested in Task 2, enforced in Task 5.
2. **Trivariate CDF accuracy in the tails.** Nested quadrature degrades at |ρ| → 0.9 with large |h|; wrong box probabilities silently corrupt the whole rung-2 corpus with no symptom. Tested against `scipy` in Task 9.
3. **Criterion spacing at the transform boundary.** `log(b)` must round-trip finitely across b ∈ [0.1, 5], and no network output may decode to b ≤ 0. Tested in Task 2.
4. **Stopping-rule boundary oscillation.** A posterior hovering near τ must not commit on one lucky check. Adversarial near-boundary sessions in Task 7.
5. **Rank-label ambiguity.** A "rank-2" draw whose second singular value is near zero is effectively rank-1; left unguarded it poisons both the corpus labels and the wrong-class accounting that the 5% criterion rests on. Singular-value margin enforced in the prior and tested in Task 9.

---

# Phase A — rung 1 (2 features × 2 levels). Unblocks runs 1 and 2.

### Task 1: Rung-1 design module

**Files:**
- Create: `src/grt_model_2x2_graded.py`, `docs/plans/2026-11-03-graded-response-models.md` (this plan)
- Test: `tests/test_grt_model_2x2_graded.py`

**Interfaces (produces):**
- Constants: `N_STIMULI=4`, `N_RESPONSES=9`, `N_PARAMS=14`, `DATA_DF=32`, `STIMULUS_ORDER` (mdsdt order: A1B1, A1B2, A2B1, A2B2), `RESPONSE_ORDER` (`a{i}b{j}`, i,j ∈ 1..3, stimulus-major), `PARAM_NAMES = [mux_0..3, muy_0..3, rho_0..3, bound_x, bound_y]`, `A_LEVEL`, `B_LEVEL`, `MODEL_SPECS` (the 12-class vocabulary copied verbatim from `grt_model.py:55-68`).
- `forward_probabilities(mu_x, mu_y, rho, bound_x, bound_y) -> (..., 4, 9)`. Adapt `grt_model_3x3._cdf_grid` (`src/grt_model_3x3.py:68-81`): cut points `{0, b}` per dimension give a 4×4 CDF grid per stimulus; double-difference, clip to [0,1], renormalise. Reuses `bvn_cdf` from `src.grt_model`.
- `forward_probabilities_marginal(mu, bound) -> (..., n_stim, 3)` — the single-dimension ordinal-probit map `[Φ(-mu), Φ(b-mu) - Φ(-mu), 1 - Φ(b-mu)]`. This is what blocked collection yields; it lives in the same module because it is the same design and the same parameters.
- `sample_prior(model_name, n, rng, z_max=3.0, r_max=0.9, bound_range=(0.75, 3.0)) -> (mu_x, mu_y, rho, bx, by)`. L-level mean `-U(0.05, z_max)`, H-level `b + U(0.05, z_max)`; PS ties means across the other dimension's level; ρ per the class's correlation structure as in `grt_model.py:176-182`.
- `sample_prior_marginal(ps, n, rng, ...) -> (mu, bound)` — 4 means + 1 spacing, `ps=True` tying means across the unjudged dimension's level.
- `pack` / `unpack` (14-vector, criteria last), `n_free_params`, `validate` — mirroring `grt_model_3x3.validate`.

- [ ] **Step 1: Materialise the environment and confirm it.**

```bash
cd ~/projects/grin && direnv allow && direnv exec . python -c "import torch, numpy, scipy; print(torch.__version__, torch.cuda.is_available())"
```
Expected: a torch version and `False`. If direnv does not build it: `uv venv --seed && uv pip install -r requirements.txt`. Record the torch version in the Task 1 commit message.

- [ ] **Step 2: Write the failing tests** in `tests/test_grt_model_2x2_graded.py`:
  - `test_probabilities_sum_to_one` — prior draws from all 12 classes; `forward_probabilities(...).sum(-1)` ≈ 1, atol 1e-10.
  - `test_matches_monte_carlo` — 3 hand-picked parameter sets including ρ=0.85 and means sitting near a criterion; 400k bivariate-normal samples binned by the criteria agree within 3e-3.
  - `test_binary_reduction` — with `b=1e-8` and means from a `grt_model.sample_prior` draw, summing the 9 graded cells into 4 corner cells reproduces `grt_model.forward_probabilities` within 1e-6.
  - `test_marginal_map_is_the_marginal` — summing `forward_probabilities` over the b-response index equals `forward_probabilities_marginal(mu_x, bound_x)`, atol 1e-10. (This is the identity the whole mode comparison rests on; it is tested, not assumed.)
  - `test_prior_respects_class` — for each of the 12 classes `validate(*sample_prior(cls, 200, rng), cls)` passes, and a PI draw fails `validate(..., "rho1_ps_ds")` where it should.
  - `test_bvn_tail_accuracy` — box probabilities at |ρ|=0.9 and |h| up to 3 against `scipy.stats.multivariate_normal.cdf` by inclusion-exclusion, atol 1e-5.
- [ ] **Step 3:** `PYTHONPATH=. direnv exec . pytest tests/test_grt_model_2x2_graded.py -v` — FAIL, module missing.
- [ ] **Step 4:** Implement the module. Docstring states the identified coordinates, the criterion convention, DS, unit variances, and the mean-region convention as a revisitable prior choice.
- [ ] **Step 5:** Tests pass.
- [ ] **Step 6: Commit** — plan, module, tests: `feat: 2x2 graded-response GRT sibling module`.

### Task 2: Generator, featurisation, head transforms

**Files:**
- Create: `src/data/generator_2x2_graded.py`, `src/models/heads_2x2_graded.py`
- Test: `tests/test_generator_2x2_graded.py`

**Interfaces (produces):**
- `featurize_joint(counts, trials) -> (N, 40)` — 36 row proportions + 4 `log10(trials)`. Zero-trial rows yield zero proportions and `log10(1)`, matching the `clamp(min=1)` guard at `network.py:10`; state the precondition in the docstring.
- `featurize_marginal(counts, trials) -> (N, 16)` — 12 row proportions + 4 `log10(trials)`.
- `make_joint_dataset(n_per_class, rng, trial_range=(5,500), imbalance=0.35) -> dict` with `X (N,36)` counts, `X_trials (N,4)`, `Y (N,14)` packed params, construct labels `y_corr`, `y_sepA`, `y_sepB`, and `model_name (N,)`. Balanced stack over the 12 classes as `generator.py:112-123`; the log-uniform base-N plus attrition sampler copied from `generator.py:70-79` (honest duplication, per the convention).
- `make_marginal_dataset(n_per_ps, rng, ...) -> dict` with `X (N,12)`, `X_trials (N,4)`, `Y (N,5)`, `y_ps`. One corpus serves both dimensions — the marginal table has the same shape whichever feature was judged.
- `heads_2x2_graded.joint_to_train_space` / `joint_from_train_space` — means pass-through, `atanh(rho)`, `log(bound)`, mirroring `src/models/heads_3x3.py:9-20` including its clamps.
- `heads_2x2_graded.marginal_to_train_space` / `marginal_from_train_space` — 4 means pass-through, `log(bound)`.

- [ ] **Step 1: Failing tests:** counts sum to the sampled per-stimulus trials; trials inside `trial_range` with attrition factors in [0.65, 1]; construct labels agree with the drawing class's `MODEL_SPECS`; both featurisers finite on a dataset containing a forced zero-trial row; both transforms round-trip to 1e-8 for b ∈ {0.1, 0.75, 3.0, 5.0} and |ρ| = 0.89; the marginal corpus' empirical response proportions match `forward_probabilities_marginal` at large N within Monte-Carlo error.
- [ ] **Step 2:** Run — FAIL. **Step 3:** Implement. **Step 4:** Pass.
- [ ] **Step 5: Commit:** `feat: graded 2x2 generator, featurisers, head transforms`.

### Task 3: Exact-likelihood MLE reference

**Files:**
- Create: `src/inference/mle_2x2_graded.py`
- Test: `tests/test_mle_2x2_graded.py`

**Interfaces (produces):**
- `fit_joint(counts (4,9)) -> dict(params (14,), nll, converged)` — exact multinomial NLL minimised in train space via `scipy.optimize.minimize`, 5 random starts, best kept.
- `fit_marginal(counts (4,3)) -> dict(params (5,), nll, converged)` — same shape of routine on the ordinal-probit map.

This exists so the amortised nets are checked against an independent exact estimator rather than only against themselves.

- [ ] **Step 1: Failing test:** on 20 prior draws at 5000 trials/stimulus, `fit_joint` recovers truth with mean MAE < 0.08, bound MAE < 0.08, ρ MAE < 0.05; `fit_marginal` likewise on marginal data. Plus `test_nll_matches_hand_computation` on one 4×9 table against a multinomial log-pmf computed directly from `forward_probabilities`.
- [ ] **Step 2:** Run — FAIL. **Step 3:** Implement. **Step 4:** Pass.
- [ ] **Step 5: Commit:** `feat: exact-likelihood MLE reference for the graded 2x2 model`.

### Task 4: Training pipeline, prior-predictive audit, both rung-1 nets

**Files:**
- Create: `scripts/generate_data_2x2_graded.py`, `scripts/train_2x2_graded_joint.py`, `scripts/train_2x2_graded_marginal.py`, `scripts/prior_predictive_2x2_graded.py`

**Interfaces:** Consumes Tasks 1–2. Reuses `NPEModel` (`src/models/network.py:36`) with `in_dim=40, param_dim=14, comparison=True` for the joint net and `in_dim=16, param_dim=5` plus a single 2-way PS head for the marginal net, and `joint_loss` from `src/models/losses.py`. Argparse-driven like `scripts/train_3x3.py:25-33`, **not** config-import like `scripts/train.py` — `src/config.py` has no per-design namespace and must not grow one.

Produces: `results/models/npe_2x2_graded_joint.pt`, `results/models/npe_2x2_graded_marginal.pt`, each with a provenance manifest; `results/stage0/prior_predictive_2x2_graded.{json,png}`.

**Budget (from the measured 0.16 M bvn/s):** 16 bvn per joint draw, so a 240k-draw corpus (20k × 12 classes) costs ~25 s. No chunking needed at this rung.

- [ ] **Step 1:** `scripts/generate_data_2x2_graded.py` — argparse `--n-per-class --seed --trial-range LO HI --imbalance --target {joint,marginal} --out`; writes an npz tagged `design="2x2_graded"`. (`--target` selects which corpus function to call and is the one place a flag is cheaper than a duplicate script, since the sampler and CLI are shared verbatim.)
- [ ] **Step 2:** The two train scripts — argparse `--data --epochs --batch --lr --hidden --w-cls --out`; NPE NLL plus construct cross-entropies (joint: corr 3-way, sepA 2, sepB 2; marginal: ps 2); save-on-improvement with manifest; history CSV beside the checkpoint.
- [ ] **Step 3: Smoke run** both nets — 500 draws/class, 2 epochs. Expected: train and val loss both decrease, checkpoint and manifest on disk. Record the commands and the loss numbers in the commit message.
- [ ] **Step 4:** `scripts/prior_predictive_2x2_graded.py` — the distribution of the middle-category ("about the same") response rate per class and stimulus over 10k prior draws. **Acceptance:** the K-rate distribution spans roughly 5–60% with mass near the 25–35% marginal-error target the staircase aims at. A prior that cannot produce plausible K-rates fails the audit and is fixed before training, per DESIGN.md's instruction to watch the K-rate.
- [ ] **Step 5: Full training, backgrounded** — `--n-per-class 20000` for the joint net, matched draw count for the marginal net, default trial range. Verify from the history CSV that validation loss plateaued; if it did not, raise epochs before proceeding rather than accepting the checkpoint.
- [ ] **Step 6: Commit:** `feat: graded 2x2 training pipeline, prior-predictive audit, trained nets`.

### Task 5: Live fit endpoint — wires the stopping loop

**Files:**
- Create: `src/inference/fit_2x2_graded_joint.py`, `src/inference/fit_2x2_graded_blocked.py`, `docs/fit_endpoint.md`
- Modify: `~/projects/melanoma-identification/grt3/blob_server.py`
- Test: `tests/test_fit_2x2_graded.py`

**Interfaces (produces):**
- `fit_2x2_graded_joint.fit_session(counts, trials, tau=None, floor=25, ceiling=150) -> dict` with keys `params` (posterior mean), `sd`, `class_probs` (corr × sepA × sepB), `modal_class`, `responses_per_dim`, `trials_total`, `would_stop` (bool), `stop_reason` (`"floor"` / `"unstable"` / `"stable"` / `"confirming"` / `"ceiling"`), `history_token` (the opaque record of previous checks the caller echoes back, so the server holds no session state).
- `fit_2x2_graded_blocked.fit_session(counts_per_dim, trials_per_dim, ...) -> dict` — same keys, `class_probs` over PS per dimension only, and an explicit `"rho": null` with a one-line note that blocked data forces it. Rejects a call mid-cycle (a dimension short of the others) with a clear error rather than fitting an unbalanced cycle.
- Two modules, not one with a `mode=` argument, per the no-dispatcher convention.
- `blob_server.py` gains `POST /fit`: JSON in, JSON out, `Access-Control-Allow-Origin: *` as its `/blob` handler already sets (`blob_server.py:46`), importing whichever fit module the payload's `design` and `mode` fields name via an explicit two-branch `if`.

**Two facts the executor needs.** `blob_server.py` currently runs under system python, which has numpy, scipy and PIL but **no torch**. It must therefore be launched from grin's venv with grin importable: `PYTHONPATH=~/projects/grin direnv exec ~/projects/grin python blob_server.py` from `grt3/`. Document that line at the top of `blob_server.py` beside the existing run instruction, because the old command will now fail with a bare `ModuleNotFoundError`. Second: `would_stop` **defaults to report-only** at this task. The rule does not go live until Task 7 picks τ; until then the endpoint logs what it would have done and the task page collects to the ceiling. This makes run 1 a real-world calibration check on the rule rather than its first unsupervised application.

- [ ] **Step 1: Failing tests:** `fit_session` on a synthetic table generated from known parameters returns a posterior mean within 3 posterior SDs of truth at 150/stimulus; returns `stop_reason="floor"` and `would_stop=False` below 25/stimulus; is finite on a table with one unsampled stimulus; the blocked fitter raises on a mid-cycle payload; both fitters agree with `mle_2x2_graded` to within posterior SD on one high-N table.
- [ ] **Step 2:** Run — FAIL. **Step 3:** Implement both fit modules and `docs/fit_endpoint.md` (request and response schema, one worked example payload for each mode, and the launch line above).
- [ ] **Step 4:** Add `POST /fit` to `blob_server.py`.
- [ ] **Step 5: End-to-end smoke test.** Start the server from grin's venv; POST a synthetic joint payload and a synthetic blocked payload with `curl`; confirm both return a well-formed decision object. Paste both responses into the commit message — this is the evidence the loop works, and nothing else substitutes for it.
- [ ] **Step 6: Commit** in both repos, by explicit path: `feat: live GRIN fit endpoint for the blob task (report-only stopping)`.

**Out of scope here:** the task page's `?dims=2` and `?mode=blocked` variants, and the mini-block scheduler in `blob_task.html`. Murray is building the task content; this task delivers the endpoint and the schema it expects.

### Task 6: Rung-1 recovery evaluation — deliverable 1

**Files:** Create `scripts/stage0_recovery_2x2_graded.py`. Output `results/stage0/recovery_2x2_graded.{json,png}`.

- [ ] **Step 1:** Held-out evaluation of both nets, binned by responses/stimulus ∈ {25–50, 50–100, 100–150, 150–300}: mean/criterion/ρ MAE, 90% interval coverage, construct-head accuracies. Plus net-versus-MLE agreement on 200 high-N draws for each net.
- [ ] **Step 2: Acceptance:** coverage90 for means ∈ [85, 95]; net-vs-MLE estimate correlation > 0.95 at high N; joint-net construct accuracy at 150/stimulus within 5 points of the released 2x2 baseline at matched trials (`results/validation/sweeps/trials.json`). A shortfall is diagnosed (capacity, corpus size, epochs) and fixed before Task 7; if it survives diagnosis, stop and report.
- [ ] **Step 3: Commit:** `feat: rung-1 recovery evaluation`.

### Task 7: Stopping-rule evaluation, both modes — deliverable 4

**Files:** Create `scripts/stage0_stopping_2x2_graded.py`. Output `results/stage0/stopping_2x2_graded.{json,png}`.

**Design.** Simulate sessions streaming balanced-random stimuli from known parameters. Joint mode checks every 20 trials from the 25/stimulus floor; blocked mode checks at each feature-complete cycle (40 trials, 20 responses/dimension) from the same floor in responses/dimension. Commit on identical modal class across two consecutive checks with both modal probabilities ≥ τ, then +40 responses/dimension of confirmation, then re-check; ceiling 150/stimulus. At least 2000 sessions spread over all 12 classes per mode.

- [ ] **Step 1:** Implement. Report per mode: the trials-saved distribution against the fixed ceiling **in both currencies**, and the wrong-class commitment rate against the generating class.
- [ ] **Step 2: τ selection.** Start τ = 0.75; while wrong-class > 5%, raise τ by 0.05 to a maximum of 0.95. Record every τ tried with its wrong-class rate and savings, not just the winner. If 0.95 still exceeds 5%, the rule as specced is inadequate — stop and report, do not invent a different rule.
- [ ] **Step 3: Adversarial boundary check.** 200 sessions with generating parameters on a class boundary (|ρ| = 0.1, PI versus RHO1). Confirm the two-consecutive-check requirement prevents single-check commitment; report the oscillation rate.
- [ ] **Step 4:** Flip `tau` in both Task 5 fit modules from report-only to the selected value, and note the change in `docs/fit_endpoint.md`.
- [ ] **Step 5: Commit:** `feat: stopping-rule evaluation and tau selection (rung 1)`.

### Task 8: Joint versus blocked diagnostic power — deliverable 3

**Files:** Create `scripts/stage0_joint_vs_blocked_2x2.py`. Output `results/stage0/joint_vs_blocked_2x2.{json,png}`.

**Design — the decisions the implementer cannot make alone.**
- Generating class `ds` (free correlations, PS unconstrained). Both modes simulated from identical parameters, equated on responses per dimension.
- Three estimator arms, so mode effects are separable from estimator effects: **(a)** joint data → joint net; **(b)** blocked data → marginal net; **(c)** joint data → marginal net applied to its marginals. Arm (c) is the control: (a) vs (c) is pure estimator, (b) vs (c) is pure mode.
- Statistic: per-stimulus mean differences between arms standardised by combined posterior SD; session-level divergence is the maximum |z| over the 8 cell means (4 stimuli × 2 dimensions).
- Null arm: identical parameters in both modes, 1000 sessions × N ∈ {50, 100, 150} responses/stimulus. The critical value is the **empirical 95th percentile** of that arm — calibrated, not assumed.
- Alternative arm: shift the joint-mode generating means on one dimension by δ ∈ {0.1, 0.2, 0.3, 0.5, 0.75}; power at the calibrated critical value per δ × N.

- [ ] **Step 1:** Implement, linear: simulate → fit three arms → calibrate → power → write json and power curves.
- [ ] **Step 2: Verify:** the null arm's false-alarm rate is ≈5% by construction (report it as a check on the calibration code); power is monotone in δ and in N.
- [ ] **Step 3:** Record the minimum δ detectable at 80% power for each N. **That number is deliverable 3's answer** — it is what tells Murray whether runs 1 and 2 can distinguish the modes at session-feasible N.
- [ ] **Step 4: Commit:** `feat: joint-versus-blocked diagnostic power study (rung 1)`.

---

# Phase B — rung 2 (3 features × 2 levels). Runs concurrently with collection.

### Task 9: Rung-2 design module with trivariate CDF and rank-structured prior

**Files:** Create `src/grt_model_2x2x2.py`. Test `tests/test_grt_model_2x2x2.py`.

**Interfaces (produces):**
- `tvn_cdf(h1, h2, h3, r12, r13, r23)` — vectorised, reusing `bvn_cdf`. Conditioning on the first coordinate:

```
P(Z<h) = ∫_{-8}^{h1} φ(z) · Φ₂((h2 − r12·z)/s2, (h3 − r13·z)/s3 ; ρ₂₃|₁) dz
  s_j = sqrt(1 − r1j²),   ρ₂₃|₁ = (r23 − r12·r13) / (s2·s3)
```
  48-node Gauss-Legendre on the outer integral. Costs ~48 `bvn_cdf` evaluations per call.
- Layout: 8 stimuli {L,H}³ with feature A slowest and C fastest; 27 responses; `N_PARAMS=51` as `[mu_x(8), mu_y(8), mu_z(8), rho_xy(8), rho_xz(8), rho_yz(8), bound_x, bound_y, bound_z]`; `DATA_DF=208` — matching DESIGN.md's 208 df against ~54 parameters.
- `forward_probabilities(...) -> (..., 8, 27)` — 4×4×4 CDF grid per stimulus, triple difference, clip, renormalise. `forward_probabilities_marginal(mu, bound) -> (..., 8, 3)`.
- `MODEL_SPECS`: corr ∈ {pi, rho1, free} × PS_A × PS_B × PS_C = 24 classes.
- `sample_mean_structure(rank, n, rng, ...) -> (M (n,8,3), B (n,3,3))` — `M = 1·c' + X̃B` with `X̃` the ±1 design matrix and `c_d = b_d/2`; `B` built rank-r as a sum of r outer products with positive diagonal (own-feature effects positive) and a singular-value margin `σ_r ≥ 0.3·σ_1`, resampling otherwise. The margin is what keeps the rank labels meaningful (Review Focus 5).
- `sample_prior(model_name, n, rng, rank=None, ...)` — with `rank` given, means come from `sample_mean_structure` subject to the class's PS constraints; correlation triples are rejection-sampled to a positive-definite 3×3 correlation matrix.
- `score_rank(mean_matrix_draws) -> dict(probs, modal_rank)` — rank scored from posterior draws of the 8×3 mean matrix by the singular-value margin, **identically in both response modes**. Rank is therefore common currency: the joint net gets no privileged rank head, which is what keeps the mode comparison unconfounded.

- [ ] **Step 1: Failing tests:** `test_tvn_vs_scipy` (grid including r = ±0.85 and |h| ≤ 3, atol 1e-5 against `scipy.stats.multivariate_normal.cdf`); `test_probabilities_sum_to_one`; `test_matches_monte_carlo` (400k trivariate samples, 3 parameter sets, atol 3e-3); `test_marginal_map_is_the_marginal` (summing the joint over two response indices equals the marginal map); `test_rank_labels` (`np.linalg.matrix_rank` of sampled B equals its label on 5000 draws, none ambiguous); `test_pd_correlations` (every sampled triple gives a PD matrix); `test_prior_respects_class`.
- [ ] **Step 2:** Run — FAIL. **Step 3:** Implement. **Step 4:** Pass.
- [ ] **Step 5: Throughput check.** Time 1M `tvn_cdf` calls. Expected from the measured bvn rate: ~400 bvn-equivalents per stimulus, ~3200 per draw, so a 240k-draw corpus is ~80 min single-threaded and ~12 min chunked over 8 cores. If the measurement is more than 2x worse than that, stop and report before generating a corpus — do not substitute an approximation for the exact CDF without asking.
- [ ] **Step 6: Commit:** `feat: 2x2x2 graded GRT module with trivariate CDF and rank-structured prior`.

### Task 10: Rung-2 generator, MLE, and both nets

**Files:** Create `src/data/generator_2x2x2.py`, `src/models/heads_2x2x2.py`, `src/inference/mle_2x2x2.py`, `scripts/generate_data_2x2x2.py`, `scripts/train_2x2x2_joint.py`, `scripts/train_2x2x2_marginal.py`. Test `tests/test_generator_2x2x2.py`.

Mirrors Tasks 2–4 at three features. `featurize_joint -> (N, 224)` (216 proportions + 8 log-trials); `featurize_marginal -> (N, 32)`. Joint net `NPEModel(in_dim=224, param_dim=51, comparison=True)` with heads corr(3) and sepA/sepB/sepC(2 each); marginal net `in_dim=32, param_dim=9` with one PS head. Corpus balanced over the 24 classes and over the three rank classes within each.

**The one new mechanism:** corpus generation must be chunked with `multiprocessing` over 8 workers, each with its own seeded `default_rng`, results concatenated in deterministic worker order so the corpus is reproducible from the seed. At 240k draws expect ~12 min wall-clock; background it.

- [ ] **Step 1:** Generator, heads, MLE and failing tests (the Task 2 and 3 assertions at three features, plus rank-class balance in the corpus and reproducibility: the same seed and worker count yields a byte-identical npz). **Step 2:** Implement. **Step 3:** Pass.
- [ ] **Step 4:** Corpus generation and full training of both nets, backgrounded; confirm the validation plateau from the history CSVs.
- [ ] **Step 5: Commit:** `feat: 2x2x2 generator, MLE reference, and trained joint and marginal nets`.

### Task 11: Rank recoverability, rung-2 stopping, rung-2 fit endpoint

**Files:** Create `scripts/stage0_rank_recovery.py`, `scripts/stage0_stopping_2x2x2.py`, `scripts/stage0_joint_vs_blocked_2x2x2.py`, `src/inference/fit_2x2x2_joint.py`, `src/inference/fit_2x2x2_blocked.py`. Modify `blob_server.py` (two more branches) and `docs/fit_endpoint.md`. Outputs `results/stage0/rank_recovery_2x2x2.{json,png}`, `stopping_2x2x2.json`, `joint_vs_blocked_2x2x2.json`.

- [ ] **Step 1: Rank recoverability — deliverable 2, and the programme gate.** Held-out evaluation at responses/stimulus ∈ {25–50, 50–100, 100–150}, scoring rank by `score_rank` in both modes: rank confusion matrix and accuracy per band, plus mean-recovery MAE and coverage90. **This is a read-out I report, not a pass/fail I decide** — DESIGN.md's criterion is that if rank is not recoverable at 150/stimulus the design dies in simulation, and that call is Murray's.
- [ ] **Step 2:** Rerun Task 7's harness at rung 2 with rank added to the class set in both modes. Report the wrong-class and wrong-rank commitment rates at the τ Task 7 selected; if either exceeds 5%, tighten τ by the same ladder and report the rung-2 value separately.
- [ ] **Step 3:** Rerun Task 8's three-arm power study at rung 2, adding rank agreement between modes to the reported statistics.
- [ ] **Step 4:** The two rung-2 fit modules and their `blob_server.py` branches; repeat Task 5's end-to-end curl smoke test and paste the responses into the commit message.
- [ ] **Step 5: Commit:** `feat: rung-2 rank recoverability, stopping, mode comparison, and fit endpoint`.

---

### Task 12: Summary and close-out

**Files:** Create `results/stage0/STAGE0_SUMMARY.md`. Modify `grin/WORK.md` and `melanoma-identification/WORK.md`. Delete `~/.agents/handoffs/HANDOFF-grin-stage0-sims.md`.

- [ ] **Step 1:** One page, built from the result jsons: the four deliverables, each with its number and figure and a one-line verdict. Numbers, not adjectives. Include the rung-2 rank table prominently — it is the gate Murray acts on.
- [ ] **Step 2:** Rewrite `grin/WORK.md`'s `## Now` (3–6 lines) and add the completed tasks under the `analysis` stream; mirror one line in `melanoma-identification/WORK.md`. Check `~/.agents/handoffs/` for other stale packets while deleting this one.
- [ ] **Step 3: Commit** in both repos, by explicit path: `feat: stage-0 summary; retire the grin-stage0 handoff`.

---

## Verification (end to end)

```bash
cd ~/projects/grin
PYTHONPATH=. direnv exec . pytest tests/test_grt_model_2x2_graded.py tests/test_generator_2x2_graded.py \
  tests/test_mle_2x2_graded.py tests/test_fit_2x2_graded.py tests/test_grt_model_2x2x2.py \
  tests/test_generator_2x2x2.py -v
git diff --stat   # must show NO change to the read-only file list
```

- Four checkpoints exist with provenance manifests: rung-1 and rung-2 × joint and marginal.
- `results/stage0/` holds `prior_predictive_2x2_graded.json`, `recovery_2x2_graded.json`, `stopping_2x2_graded.json`, `joint_vs_blocked_2x2.json`, `rank_recovery_2x2x2.json`, `stopping_2x2x2.json`, `joint_vs_blocked_2x2x2.json`, `STAGE0_SUMMARY.md`, with figures.
- The four deliverable numbers are on the page: recovery metrics with coverage in band at both rungs; the rank confusion matrix at ≤150/stimulus; the minimum detectable mean divergence at 80% power per N and mode; the selected τ with trials saved in both currencies and wrong-class ≤ 5%.
- The live loop is proven by a captured request/response pair for all four (design, mode) combinations, not by inspection.

## Exclusions

- Runs 5–6 (three features × three levels) entirely — module, training and sims. Separate plan after the runs 3/4 checkpoint.
- The task-page variants (`?dims=2`, `?mode=blocked`) and the mini-block scheduler in `blob_task.html` — Murray's side.
- Skin-lesion arm of the ladder, including the non-overlapping image-set manifest regeneration.
- Psychometric-function level placement. The staircase stays the swappable placeholder at `blob_task.html:176`; asking Joe Glavan is an open comms item, and it only becomes near-essential at the excluded three-level rung.
- `src/api.py`, ONNX export, the R and Python packages, the web pages, and any n-D refactor of an existing module.

## Decision points that come back to Murray

- **The rank read-out (Task 11, Step 1)** — the proceed-or-kill call on the programme.
- Task 6 or 10 acceptance shortfalls that survive diagnosis.
- Task 9's throughput check landing more than 2x worse than budget, if the fix would mean anything other than exact CDF evaluation.
- Wrong-class rate still above 5% at τ = 0.95 — the rule as specced would be inadequate.
- The prior-predictive K-rate audit failing in a way that implicates the design rather than the prior.

## Launch instruction

> Make executing `~/projects/grin/docs/plans/2026-11-03-graded-response-models.md` a goal. Continue through its milestones until the verification section's checks pass, within its scope and permission boundaries; background the long runs; return to me only at the named decision points.
