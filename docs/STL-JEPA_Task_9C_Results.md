# STL-JEPA · Task 9C · What temporal supervision changed

Results of Task 9C on branch `stl-jepa/core`. Every number below is read from `results/stl_recovery/task9c_temporal_analysis.json`. Nothing was retrained: the analysis reads the 21 saved Task 9B predictors. The test split was never opened.

## Answer

**Temporal supervision mostly changes how far the predicted robustness sits from the truth, not which trials it ranks higher. The error reduction is more than a constant shift. The verdict changes are mostly that shift, and the timing gains are small.**

- **The MAE gains survive removing each predictor's train-fitted shift.** Under the independent heads, margin − jepa goes from −0.194 to −0.188 [−0.300, −0.089]. both − margin goes from −0.034 to −0.020 [−0.031, −0.009]. By the rule fixed in advance, both read as "more than a shift".
- **The verdict trade-offs in Task 9B's predictors are mostly a shift.** Robustness loss cut missed recoveries by 0.405 against JEPA-only, but after shift correction it misses 0.093 more. The predictors compress robustness toward the middle, so moving them up or down just trades one verdict error for the other.
- **Timing improves only slightly.** The auxiliary losses raise the rate of hitting the true deciding step from 8.5% (JEPA-only) to at most 14.1%. Every predictor stays below the 30.2% from always guessing the most common true step. Most of the per-step gain is early in the horizon, before the steps the score reads.
- **Transfer between recorded and imagined latents improves in level, not ranking.** Supervision closes about 40% of the MAE gap between recorded latents and rollouts. Under the independent heads, the rollouts' AUROC stays about 0.15 below the recorded latents', and no setting narrows that gap measurably.

## The question and the design

Task 9B found that margin and robustness losses lower robustness error under heads never trained against, without measurable ranking gains. Task 9C asks where that error reduction comes from.

- **Predictors.** Task 4, and four conditions × five seeds from Task 9B: JEPA-only, +margin, +robustness, +both.
- **Readers**, as in Task 9B:
  - **Independent:** Task 8's recorded-fitted heads, seeds 1–4. This is the primary group.
  - **Training:** the seed-42 head used in fine-tuning.
  - **Fresh:** a head fitted on each predictor's own train rollouts.
- **Traces.** Per-step margins (30 steps) that every reader reads from:
  - each predictor's val and train rollouts
  - the recorded val latents

  The traces are saved once to `checkpoints/stl_recovery/task9c_margin_traces.pt`, which is never overwritten, and checked against their hash before every analysis.
- **Truth.** The physical margin `2 − |e_y|`, and its reach-and-hold score with D = 22, L = 8. A score of 0 or more counts as settled.
- **Intervals.** The same paired track bootstrap as Task 9B: 2000 resamples stratified by collection mode, 95% level. Seeds and readers are averaged inside each resample. \* marks an interval that excludes 0.
- **Fixed before any result:** the boundary bins and the shift-correction rule (in `temporal_analysis` in `configs/config.yaml`).

## Errors by outcome

Under the independent heads, every predictor pulls robustness toward the middle:

- On settled trials, predicted robustness is too low by 0.6 to 1.2.
- On failed trials, it is too high by 2.4 to 2.8.

| Independent heads | false success | missed recovery |
|---|---|---|
| Task 4 | 0.410 | 0.613 |
| JEPA-only | 0.385 | 0.621 |
| +margin | 0.287 | 0.577 |
| +robustness | 0.589 | 0.216 |
| +both | 0.403 | 0.406 |

- **robustness − jepa** trades a missed-recovery drop of −0.405\* for a false-success rise of +0.204\*.
- **both − margin** shows the same trade, smaller: −0.171\* and +0.116\*.
- **margin − jepa** lowers false successes (−0.098\*); its missed-recovery change is not significant.
- **Fresh heads predict failure on every val rollout trial.** Their verdict rates are 0 and 1 for every predictor.

## Near the satisfaction boundary

Trials were binned by |true robustness|, giving 15, 19, 49 and 89 trials in the bins [0, 0.25), [0.25, 0.5), [0.5, 1.0) and ≥ 1.0.

- **Nearest the boundary, nothing is reliable.** In [0, 0.25), verdict agreement is 0.49 to 0.62 for every predictor, and no difference in agreement is significant.
- **The gains start one bin out.** In [0.25, 0.5):
  - JEPA-only agrees with the true verdict on 0.28 of trials. It underpredicts there by 0.41.
  - margin − jepa raises agreement by +0.200\*, robustness − jepa by +0.258\*.
  - "+both" has almost no bias in the two nearest bins (+0.04, −0.02).
- **These agreement gains are shift-sensitive.** Verdict agreement depends on where the scores sit relative to 0, so the next section applies to it too.

## Shift or more than a shift

For each predictor × reader, the correction subtracts a constant c = mean(predicted − true) computed over the 922 train trials. A constant changes neither the ranking nor the error variance. AUROC was unchanged exactly, as a check.

**Primary rule, fixed in advance:** take the shift-corrected MAE difference for margin − jepa and both − margin under the independent heads.
- If its interval includes 0, the gain was a shift.
- If it excludes 0 in the first setting's favour, the gain is more than a shift.

| Independent heads, MAE difference | uncorrected | shift-corrected | reading |
|---|---|---|---|
| margin − jepa | −0.194 [−0.310, −0.091]\* | −0.188 [−0.300, −0.089]\* | more than a shift |
| both − margin | −0.034 [−0.062, −0.007]\* | −0.020 [−0.031, −0.009]\* | more than a shift; about 40% of it was shift |

- **The constants differ by condition.** Under the independent heads they average +0.30 for JEPA-only, +0.32 for Task 4, +0.35 for +margin, +0.54 for +both and +0.76 for +robustness. Robustness loss moves predictions up the most. Fresh-head constants are within ±0.14.
- **Spread dominates the error, not offset.** MSE splits into squared bias (0.3 to 0.9) and error variance (7.8 to 10.9). The auxiliary losses lower error variance: margin − jepa −1.35\*, both − margin −0.15\*.
- **The verdict trade-offs reverse.**
  - After correction, robustness − jepa has missed recovery +0.093\* and false success −0.137\*.
  - both − margin has +0.006 (n.s.) and +0.012\*.
  - Corrected predictors call 91% to 100% of settled trials failed, because the compressed predictions now sit almost entirely below 0.
- **Corrected MAE rises slightly** for every predictor (+both: 1.694 to 1.767), even though MSE falls. The rule's constant is the mean error, which minimizes squared error. MAE is minimized by the median. A median-shift check was not run, because it is not part of the pre-registered rule.

## Timing

These measures do not change when a constant is added to a margin trace.

- **Deciding step:** the step the reach-and-hold score comes from, `reach_hold_step(margin, 22, 8)`, predicted against true.
- **Shape error:** mean |difference| of the two traces after removing each trace's own mean.

| Independent heads | step match | mean step distance | shape error |
|---|---|---|---|
| Task 4 | 0.099 | 7.06 | 1.299 |
| JEPA-only | 0.085 | 7.40 | 1.290 |
| +margin | 0.120 | 6.63 | 1.227 |
| +robustness | 0.111 | 6.73 | 1.321 |
| +both | 0.141 | 6.17 | 1.204 |

- **Differences:**
  - margin − jepa: step match +0.035\*, shape −0.063\*.
  - both − margin: step match +0.021\*, distance −0.46\*, shape −0.023\*.
  - robustness − margin: shape +0.094\*. Robustness loss alone gives worse margin shapes than margin loss.
- **Chance reference.** True deciding steps pile up at step indices 8 (40 trials) and 21 (52 trials). Always guessing the most common one matches 30.2% of trials, more than any predictor.
- **Error by horizon step.** Under the independent heads, MAE at step index 0 falls from 1.43 (JEPA-only) to 0.80 (+margin). From index 19 on it is 2.6 to 3.2 for every predictor. Bias turns positive after the first steps and grows with the horizon for all of them. The score reads its margin near indices 8 and 21, where most of the error remains.
- **Fresh heads** show no step-match or distance differences, and small shape gains (margin − jepa −0.030\*).

## Transfer between recorded and imagined latents

The gap is the metric on rollouts minus the metric on recorded val latents.

**Recorded → imagined, independent heads.** The recorded side is the same latents and heads for every predictor, so its differences are exactly 0. Gap differences here equal the Task 9B rollout differences; this direction gives their scale.

| | MAE recorded | MAE rollouts | MAE gap | AUROC recorded | AUROC rollouts | AUROC gap |
|---|---|---|---|---|---|---|
| Task 4 | 1.433 | 2.029 | +0.596\* | 0.781 | 0.530 | −0.252\* |
| JEPA-only | 1.433 | 1.922 | +0.489\* | 0.781 | 0.549 | −0.232\* |
| +margin | 1.433 | 1.728 | +0.295\* | 0.781 | 0.627 | −0.154\* |
| +robustness | 1.433 | 1.678 | +0.245\* | 0.781 | 0.581 | −0.201\* |
| +both | 1.433 | 1.694 | +0.261\* | 0.781 | 0.632 | −0.150\* |

The AUROC gap differences are not significant (margin − jepa +0.078 [−0.073, +0.238]).

**Imagined → recorded, fresh heads.** Each head was fitted on its own predictor's train rollouts and is read on the recorded val latents.

- **Ranking transfers.** AUROC on recorded latents is 0.65 to 0.68, against 0.59 to 0.63 on the rollouts. No gap is significant.
- **Level does not.** On recorded latents the heads predict far too low: bias −0.38 to −0.90, and missed recovery 0.95 to 1.0. Rollouts are contracted (Task 9B), so a head fitted on them misreads full-scale latents.
- **Supervision reduces this.** On recorded latents, margin − jepa gives MAE −0.294\* and bias +0.522\*. The MAE gap moves toward 0, from −0.514 (JEPA-only) to −0.320 (+margin), a gap difference of +0.194\*. Ranking differences are not significant.

## What this does and does not show

- **It shows** that the Task 9B error reduction is not only a constant offset. The auxiliary losses also reduce the spread of errors and improve the margin shape, mostly early in the horizon.
- **It shows** that the Task 9B verdict trade-offs between false success and missed recovery mostly follow where the predictions sit relative to 0. They are not evidence of better temporal prediction.
- **It does not show** better timing in any useful sense. Every predictor finds the true deciding step less often than a constant guess.
- **It does not show** better ranking. AUROC differences stay non-significant in every view here, as in Task 9B.
- **Seeds are treated as fixed**, as in Task 9B.
- **Only the shift rule was set as primary in advance.** Every other comparison, metric and reader group is uncorrected for multiple testing.
- **The shift constant is the mean**, so it favours MSE over MAE. See the shift section.
- **The boundary bins are small**: 15 and 19 trials nearest the boundary.

## Verification

- 116 tests pass (`PYTHONPATH=src python -m pytest -q tests`).
- The traces reproduce saved results exactly:
  - Robustness from the val rollout traces equals the Task 9B val score cache.
  - The recorded heads on recorded val latents reproduce Task 8's `fit_recorded_eval_recorded`.
  - Task 4's fresh head on recorded val reproduces Task 8's `fit_imagined_eval_recorded`, seed 42.
- Shift correction leaves within-mode AUROC exactly unchanged, and recorded-domain differences under the recorded heads are exactly 0.
- Each analysis run left every earlier section of the results file unchanged.

## Open issues

The three open issues from Task 9B still stand: older evaluation code in `trainers/`, the unprotected inner readout file, and Task 8's float64 AUROCs.

## How to reproduce

Run from the project root with `PYTHONPATH=src python src/main.py`, setting one block at a time to `"run"`, in this order:

1. `extract_margin_traces`
2. `verdict_analysis`
3. `boundary_analysis`
4. `shift_analysis`
5. `timing_analysis`
6. `transfer_analysis`

Settings are in `temporal_analysis` in `configs/config.yaml`. The traces file is written so it can never be overwritten, so it needs to be moved aside before rerunning step 1. Steps 2 to 6 each replace only their own section of the results file.
