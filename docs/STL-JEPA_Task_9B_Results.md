# STL-JEPA · Task 9B · Fine-tuning the predictor with margin and robustness losses

Results of Task 9B on branch `stl-jepa/core`, commit `f7e2005`. Every number below is read from `results/stl_recovery/task9b_predictor_finetune.json`. The test split was never opened.

## Answer

**Margin and robustness losses make the rollouts easier for the recorded-latent heads to read. There is no evidence that they make the rollouts carry more information about whether the car recovers.**

- Against JEPA-only fine-tuning, every auxiliary condition lowers robustness error under heads it was never trained against, by 0.19 to 0.24.
- Heads fitted fresh on each predictor's own rollouts rank trials no better after auxiliary training than after JEPA-only training. Every difference is within ±0.012.
- The primary comparison, margin + robustness against margin, shows no change in ranking: within-mode AUROC +0.004 [−0.013, +0.023]. Robustness error falls a little: −0.034 [−0.062, −0.007].
- The within-mode AUROC gains over JEPA-only (+0.03 to +0.08 under the independent heads) are not established. Every interval crosses zero widely.
- Rollouts stay contracted. Separation between same-mode trials at step 30 is 11 to 12 for every predictor, against 22.4 for recorded latents.

## The question and the design

Task 9A showed that the Task 4 world model's rollouts lose the differences between trials: they contract. A head that reads them also barely uses the actions. Task 9B asks whether fine-tuning the dynamics with STL-derived losses fixes this.

- **What learns.** Only the predictor `pred` and the action embedding `act_embed`. The encoder, the EMA teacher, the constraint head and the readout stay frozen. Every run checks this with weight hashes, and every run passed.
- **Loss terms, all L1:**
  - JEPA: rollout against the teacher's embedding of the real future.
  - Margin: per-step margin read from the rollout against the capped true margin.
  - Robustness: the reach-and-hold score of the read margins against the true score (D = 22, L = 8). Only the deciding step gets a gradient.
- **Targets.** Training uses capped targets (`readout.target_clip`). Evaluation uses the uncapped physical margin `2 − |e_y|`. A score of 0 counts as satisfied.
- **Data.** The 922 train exit trials (99 tracks). Val has 172 trials on 21 tracks: 48 normal, 57 recovery, 67 failure.
- **Training head.** The Task 8 seed-42 margin head fitted on recorded latents with σ = 0.3, loaded with a hash check.
- **Conditions.** JEPA only; + margin; + robustness; + both. The unmodified Task 4 predictor is a fifth, frozen reference.

## Choices made on train only

### Inner split

The Task 8 heads were fitted on all train tracks, so they can't score choices made on train without leaking. Train was split by track, stratified by run, into `inner_fit` (26 tracks per run, 78 in all, 719 trials) and `inner_holdout` (7 per run, 21 in all, 203 trials). The split is saved in `task9b_inner_split.json`. An inner readout fitted on inner_fit only, using the same recipe as the Task 8 head, served as both the loss head and the scoring head for every choice.

### Gradient scales

Gradient norms at the Task 4 weights, averaged over 10 inner_fit batches of 64 trials:

| Term | Gradient norm | Ratio to JEPA |
|---|---|---|
| JEPA | 0.543 | 1 |
| Margin | 1.609 | 2.96 |
| Robustness | 2.378 | 4.38 |

### Learning rate: 3e-5, chosen against the rule set in advance

The first smoke run used Task 4's rate of 3e-4. JEPA-only training then *raised* its own training loss, from 0.543 to 0.704. Task 4 ended its cosine schedule at a learning rate of 0, so restarting at the peak rate with fresh Adam moments knocks the predictor out of its minimum. The rate was therefore chosen with JEPA-only runs on the inner split: 5 seeds, 2,000 updates.

| Rate | Holdout latent error at 1,000 updates | At 2,000 updates (budget) |
|---|---|---|
| 3e-4 | 0.684 ± 0.194 | 0.581 ± 0.046 |
| 1e-4 | 0.567 ± 0.088 | **0.522** ± 0.005 |
| 3e-5 | 0.532 ± 0.006 | 0.524 ± 0.002 |
| 1e-5 | 0.532 ± 0.004 | 0.530 ± 0.003 |

The Task 4 baseline is 0.544. The rule set in advance (lowest error at the budget) picks 1e-4. **3e-5 was chosen instead, after seeing the results.** At 1e-4 one seed jumped to 0.723 at 1,000 updates, and the mean at that point was worse than Task 4. 3e-5 never did worse than Task 4 at any snapshot, and it ends only 0.002 behind, less than 1e-4's own spread across seeds.

### Loss weights

Each auxiliary weight was tried alone from {0.1, 1, 10}, with JEPA weight 1, at 3e-5 and 2,000 updates, for 5 seeds. The criterion was mean within-mode AUROC on inner_holdout, with ties going to the smaller weight.

| Setting | Within-mode AUROC | Robustness MAE | Holdout latent error |
|---|---|---|---|
| JEPA only | 0.515 | 1.653 | 0.524 |
| margin 0.1 / 1 / **10** | 0.617 / 0.610 / **0.636** | 1.533 / 1.509 / 1.482 | 0.530 / 0.547 / 0.599 |
| robustness 0.1 / **1** / 10 | 0.575 / **0.658** / 0.648 | 1.438 / 1.395 / 1.410 | 0.529 / 0.537 / 0.580 |

**Chosen: margin λ = 10, robustness λ = 1.** The margin pick sits at the edge of its grid. Its curve is flat across a 100× range, and λ = 10 costs 10% in latent error over Task 4. The grid was not widened, and no tie tolerance was added after the fact. "+both" reuses the pair unchanged, so it carries 11 times the auxiliary weight of JEPA against 10 for "+margin". These holdout numbers are not results: the scoring head is the training head, and each pick is the best of three noisy candidates.

## Comparison

Four conditions × 5 seeds (42, 1, 2, 3, 4) were trained on all 922 train trials. Every run used the same batch order for a given seed, rate 3e-5 and 2,000 updates. The final states are in `checkpoints/stl_recovery/task9b_predictors/`, written so they can never be overwritten.

### Gradient contributions

Each weighted term's share of the summed gradient, on 10 fixed train batches through the training head. The shares sum to 1. Values are at the Task 4 weights → at the final weights (mean over seeds):

| Condition | JEPA | Margin | Robustness |
|---|---|---|---|
| margin | 0.013 → 0.011 | 0.987 → 0.989 | — |
| robustness | 0.108 → −0.001 | — | 0.892 → 1.001 |
| both | 0.013 → 0.003 | 0.901 → 0.822 | 0.086 → 0.175 |

The auxiliary terms set almost the whole update direction. In "+both", margin dominates and robustness is a minority signal of 9–18%. The JEPA gradient norm grows from 0.45 to about 0.57 under margin and "+both", and falls to 0.37 under JEPA alone. These are shares of the raw gradient. Adam then rescales each coordinate.

### Readers on val

- **Independent heads (primary).** The Task 8 recorded-fitted margin heads, seeds 1–4. Never trained against.
- **Training head.** Task 8 recorded seed 42, the loss head. Reported, but optimistic.
- **Fresh head.** Fitted on each predictor's own train rollouts, with the recipe of Task 8's rollout-fitted cell. Applied to the Task 4 predictor, it reproduces Task 8's seed-42 rollout-fitted head bit for bit.

Levels on val, mean over seeds, with 95% track intervals:

| Predictor | Within-mode AUROC, independent heads | Within-mode AUROC, fresh head | MAE, independent heads | Latent error (mean / step 30) |
|---|---|---|---|---|
| Task 4 | 0.530 [0.381, 0.674] | 0.586 [0.502, 0.667] | 2.029 | 0.520 / 0.688 |
| jepa | 0.549 [0.397, 0.693] | 0.628 [0.565, 0.694] | 1.922 | 0.503 / 0.667 |
| margin | 0.627 [0.557, 0.694] | 0.616 [0.536, 0.693] | 1.728 | 0.561 / 0.740 |
| robustness | 0.581 [0.519, 0.643] | 0.617 [0.545, 0.687] | 1.678 | 0.529 / 0.705 |
| both | 0.632 [0.558, 0.704] | 0.626 [0.539, 0.707] | 1.694 | 0.557 / 0.748 |

Paired differences use the same 2,000 track resamples, stratified by run. Seeds and readers are averaged inside each resample, so an interval reflects track variation with these five seeds held fixed. \* means the interval excludes 0.

| Comparison | Within-mode AUROC, independent heads | Within-mode AUROC, fresh head | MAE, independent heads | MAE, fresh head |
|---|---|---|---|---|
| **both − margin (primary)** | +0.004 [−0.013, +0.023] | +0.010 [−0.014, +0.034] | −0.034 [−0.062, −0.007] \* | −0.015 [−0.027, −0.005] \* |
| robustness − margin | −0.047 [−0.096, +0.010] | +0.001 [−0.018, +0.022] | −0.050 [−0.129, +0.039] | +0.028 [−0.015, +0.084] |
| margin − jepa | +0.078 [−0.073, +0.238] | −0.012 [−0.046, +0.024] | −0.194 [−0.310, −0.091] \* | −0.100 [−0.169, −0.037] \* |
| robustness − jepa | +0.032 [−0.094, +0.159] | −0.011 [−0.044, +0.024] | −0.244 [−0.353, −0.126] \* | −0.072 [−0.106, −0.038] \* |
| both − jepa | +0.083 [−0.070, +0.243] | −0.002 [−0.041, +0.032] | −0.228 [−0.341, −0.120] \* | −0.116 [−0.188, −0.049] \* |
| jepa − task4 | +0.019 [−0.006, +0.040] | +0.042 [−0.001, +0.091] | −0.107 [−0.154, −0.064] \* | +0.002 [−0.009, +0.015] |

On the training head, robustness reaches 0.616 against 0.581 on the independent heads. Margin shows no such gap. This points to some specialization to the head robustness was trained against.

### Action controls

These are Task 9A's controls: 20 within-mode action swaps (the same permutations as 9A) and the start latent repeated over the horizon. Each is compared with the original actions.

| Predictor | Swap effect on within-mode AUROC, independent heads | Swap effect, fresh head | Swapped rollout's distance to its own rollout, step 10 |
|---|---|---|---|
| Task 4 | −0.040 [−0.090, +0.009] | −0.088 [−0.176, +0.006] | 5.6 |
| jepa | −0.040 [−0.096, +0.019] | −0.128 [−0.191, −0.065] \* | 6.2 |
| margin | −0.104 [−0.175, −0.038] \* | −0.104 [−0.171, −0.041] \* | 7.2 |
| robustness | −0.065 [−0.109, −0.023] \* | −0.125 [−0.186, −0.066] \* | 7.3 |
| both | −0.112 [−0.184, −0.048] \* | −0.114 [−0.185, −0.048] \* | 7.3 |

- **Swapping actions hurts the ranking of every fine-tuned predictor** under at least one kind of reader. So the ranking they produce depends on the actions actually taken.
- **No condition depends on actions reliably more than JEPA-only.** margin − jepa is −0.064 [−0.170, +0.030] under the independent heads and +0.023 [−0.007, +0.051] under the fresh head. Both − margin is −0.008 [−0.021, +0.004].
- **The auxiliary predictors respond more to actions in latent space.** With margin weighted, a swapped rollout ends at step 30 nearer the donor's rollout (7.4) than its own trial's (about 9).
- **Rollouts haven't been shown to beat the start latent alone.** Repeated start − original under the independent heads is −0.073 [−0.154, +0.002] for margin and −0.078 [−0.170, +0.013] for both.

## What this does and does not show

- **It shows** that STL-derived losses move rollouts to where heads fitted on recorded latents read them correctly. Robustness error falls under heads that were never trained against, and the fall holds up under track resampling.
- **It does not show** that the losses put more outcome information into the rollouts. Fresh heads, which test decodability and not alignment, find no gain over JEPA-only fine-tuning.
- **The fresh heads used one fixed recipe.** Every fresh head used Task 8's rollout-fitted recipe:
  - the same 512→128→1 network
  - input noise σ = 0.3, then layer norm
  - 200 epochs at learning rate 0.001, batches of 512, seed 42
  - targets capped at 6.67

  None of these settings was varied. A head with more capacity, less noise or longer training might decode information this recipe misses. The null result therefore means no gain this recipe can detect, not that no information is there.
- **It does not show** that reach-and-hold structure adds ranking information beyond per-step margins. In "+both" the robustness term is a minority of the gradient. In the fairer single-term pair, robustness − margin, the ranking difference is not significant: −0.047 [−0.096, +0.010].
- **Seeds are treated as fixed.** The intervals do not claim that a new training seed would behave the same way.
- **Only both − margin was set as primary in advance.** The other comparisons, reader groups and metrics are uncorrected for multiple testing.
- **Two choices were made after seeing data,** both on train only: the 3e-5 rate, and keeping margin λ at its grid edge.

## Verification

- 103 tests pass (`PYTHONPATH=src python -m pytest -q tests`).
- The unmodified Task 4 predictor reproduces, exactly:
  - all 10 of Task 8's rollout-evaluated val cells
  - Task 9A's val action-control results, including the latent distances
  - Task 9A's within-mode AUROC interval for Task 4
- Refactored code reproduces its saved outputs exactly, including the gradient scales, the inner readout weights and 9A's interval.
- Every saved predictor state, fresh head and score cache is checked against its hash before use.

## Open issues

- **Older evaluation code in `trainers/`.** `src/trainers/transfer_eval.py` and `src/trainers/invariance_eval.py` predate Task 9B and should move to `src/evaluate/`.
- **The inner readout file isn't protected.** `measure_gradient_scales` saves it with an ordinary write, so rerunning that block replaces the file. The weights would come out identical, but rerunning should still be avoided.
- **Task 8's saved AUROCs are float64.** They differ from today's float32 path after the 7th decimal.

## How to reproduce

Run from the project root with `PYTHONPATH=src python src/main.py`, setting one block at a time to `"run"`, in this order:

1. `make_inner_split`
2. `measure_gradient_scales`
3. `select_finetune_lr`
4. `select_finetune_weights`
5. `train_comparison`
6. `comparison_gradients`
7. `evaluate_comparison`
8. `compare_conditions`
9. `extract_action_scores`
10. `action_intervals`

Settings are in `predictor_finetune` in `configs/config.yaml`. The split file, predictor states, fresh heads and score caches are written so they can never be overwritten. A rerun therefore needs those outputs moved aside first.
