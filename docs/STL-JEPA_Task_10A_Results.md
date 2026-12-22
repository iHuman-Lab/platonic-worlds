# STL-JEPA · Task 10A · Does temporal supervision transfer to other requirements?

Results of Task 10A on branch `stl-jepa/core`. Every number below is read from `results/stl_recovery/task10a_temporal_generalization.json`. Nothing was retrained. The analysis rescores the margin traces saved in Task 9C under new reach-and-hold requirements. The test split was never opened.

## Answer

**The robustness-MAE advantage of combined supervision over margin-only appears only at the requirement it was trained on. Averaged over the eight unseen requirements, it is about zero.**

- **Primary result (decided by the rule fixed in advance).** Independent heads, shift-corrected MAE, advantage A = MAE(margin) − MAE(both):
  - at the training requirement (22, 8): A = +0.020 [+0.009, +0.031]\*
  - averaged over the unseen requirements: A = −0.001 [−0.011, +0.008]
  - their difference (the interaction): Δ = +0.022 [+0.012, +0.032]\*

  By the decision table, this is **a stronger benefit at the training requirement, with no evidence of transfer**. The unseen interval does not show the two are equivalent. It does rule out an unseen-average advantage above 0.008.
- **Zero-shot (uncorrected) gives the same reading**, with a larger gap: +0.034\*, +0.000 and +0.034\*.
- **Robustness loss alone does worse than margin-only at unseen requirements.** Shift-corrected, A_unseen = −0.043 [−0.081, −0.003]\*. Its training-pair advantage, +0.008, is not significant.
- **Margin supervision transfers.** margin − jepa lowers MAE by 0.19 to 0.37\* at every requirement, and by the most at short deadlines.
- **Combined supervision finds the deciding step slightly more often at most requirements**, but this does not lower robustness MAE away from (22, 8). Every predictor still matches the true step far less often than a constant guess does.

## The question and the design

Task 9B trained the predictors' robustness loss at one requirement: reach by step D = 22 and hold for L = 8 steps. Task 10A asks whether its benefit holds when the same traces are scored against requirements never used in training.

- **Predictors and readers:** as in Task 9C. They are Task 4 plus the four Task 9B conditions × five seeds, read by the independent (primary), training and fresh head groups.
- **Traces:** Task 9C's hash-checked per-step margin traces. Each requirement rescores them, with no new rollouts.
- **Requirements (D, L):** nine pairs, all with D + L ≤ 30, the 30-step horizon. Each is tagged by what changes from (22, 8):

  | category | pairs |
  |---|---|
  | training | (22, 8) |
  | deadline only | (14, 8), (18, 8) |
  | hold only | (22, 4) |
  | joint | (14, 4), (14, 12), (18, 4), (18, 12), (26, 4) |

- **Truth:** the physical margin `2 − |e_y|`, scored under each (D, L). A score of 0 or more counts as settled.
- **Shift correction:** for each requirement, predictor and reader, c = mean(predicted − true) over the 922 train trials scored under that requirement, subtracted on val. It uses each requirement's physical labels, so the uncorrected MAE is reported as the zero-shot result.
- **Intervals:** the Task 9B paired track bootstrap: 2000 resamples stratified by collection mode, 95% level, seeds and readers averaged inside each resample. All nine pairs share the same resamples, so averages and differences across pairs get valid intervals. \* marks an interval that excludes 0.
- **Fixed before any result:** the grid, the primary comparison and metric, the advantage definition, and the decision table (`temporal_generalization` in `configs/config.yaml`).

## The labels change with the requirement

On val (172 trials), the alternative requirements change the outcomes substantially:

| pair | settled | failure mode (settled / failed) | recovery mode | flips vs (22, 8) | same deciding step | constant-step reference |
|---|---|---|---|---|---|---|
| (14, 4) | 66 | 14 / 53 | 17 / 40 | 0.238 | 0.023 | 0.465 |
| (14, 8) | 60 | 13 / 54 | 12 / 45 | 0.215 | 0.442 | 0.471 |
| (14, 12) | 55 | 10 / 57 | 10 / 47 | 0.244 | 0.006 | 0.459 |
| (18, 4) | 87 | 20 / 47 | 23 / 34 | 0.140 | 0.017 | 0.448 |
| (18, 8) | 79 | 18 / 49 | 18 / 39 | 0.105 | 0.581 | 0.384 |
| (18, 12) | 73 | 15 / 52 | 15 / 42 | 0.140 | 0.012 | 0.378 |
| (22, 4) | 105 | 28 / 39 | 29 / 28 | 0.047 | 0.250 | 0.308 |
| **(22, 8)** | 97 | 25 / 42 | 25 / 32 | 0 | 1 | 0.302 |
| (26, 4) | 112 | 33 / 34 | 31 / 26 | 0.087 | 0.000 | 0.244 |

- **Every pair has at least 10 settled and 10 failed trials** in the failure and recovery modes, so within-mode AUROC is defined everywhere. The normal mode is all settled at (22, 4) and (26, 4), so it adds no pairs there.
- **Changing the hold length almost always moves the deciding step.** With L changed, the true step stays the same on 0 to 25% of trials. With only D changed, it stays the same on 44 to 58%.
- **The constant-step reference** is the train-modal deciding step, scored on val. For every pair it is the last start, index D − 1, and it matches 24 to 47% of val trials. Short deadlines make the deciding step easier to guess.

## Robustness error at each requirement

Shift-corrected MAE under the independent heads:

| pair | jepa | margin | robustness | both | margin − jepa | both − margin | robustness − margin |
|---|---|---|---|---|---|---|---|
| (14, 4) | 1.692 | 1.329 | 1.400 | 1.358 | −0.363\* | +0.029\* | +0.071\* |
| (14, 8) | 2.076 | 1.752 | 1.781 | 1.758 | −0.324\* | +0.006 | +0.029 |
| (14, 12) | 2.422 | 2.081 | 2.105 | 2.078 | −0.341\* | −0.003 | +0.024 |
| (18, 4) | 1.751 | 1.383 | 1.467 | 1.394 | −0.368\* | +0.011 | +0.083\* |
| (18, 8) | 2.108 | 1.784 | 1.810 | 1.770 | −0.324\* | −0.014\* | +0.026 |
| (18, 12) | 2.410 | 2.114 | 2.123 | 2.090 | −0.296\* | −0.024\* | +0.008 |
| (22, 4) | 1.686 | 1.386 | 1.455 | 1.391 | −0.300\* | +0.005 | +0.068\* |
| **(22, 8)** | 1.976 | 1.787 | 1.779 | 1.767 | −0.188\* | −0.020\* | −0.008 |
| (26, 4) | 1.587 | 1.394 | 1.429 | 1.396 | −0.193\* | +0.002 | +0.035 |

- **Margin supervision helps at every requirement.** Its gain is largest at D = 14 and D = 18 (−0.30 to −0.37) and smallest at D = 22 and D = 26 (−0.19 to −0.30). Task 9C found the per-step gains concentrated early in the horizon. Shorter deadlines move the deciding step toward those earlier steps.
- **both − margin varies by pair rather than vanishing evenly.** Corrected, "+both" is better at (18, 8), (18, 12) and (22, 8), and worse at (14, 4). Zero-shot, it is worse at all three D = 14 pairs (+0.024 to +0.028\*) and better at (22, 8) and (26, 4) (−0.034\*, −0.046\*). These per-pair differences are descriptive and uncorrected for multiple testing.
- **Robustness loss alone is never better than margin-only after correction.** It is worse at (14, 4), (18, 4) and (22, 4), all with hold L = 4.
- **Ranking differences carry over from Task 9B.** Correction leaves AUROC unchanged. both − margin AUROC is within ±0.02 at every pair. robustness − margin AUROC is lower at most pairs (for example −0.148\* at (14, 4)).

## The transfer statistic

A(D, L) = MAE(margin) − MAE(alternative), so a positive value favours the alternative. The interaction is A(22, 8) minus the mean of A over the eight unseen pairs.

| Group · comparison | variant | A training | A unseen mean | interaction |
|---|---|---|---|---|
| **independent · both vs margin** | **corrected** | **+0.020 [+0.009, +0.031]\*** | **−0.001 [−0.011, +0.008]** | **+0.022 [+0.012, +0.032]\*** |
| independent · both vs margin | zero-shot | +0.034 [+0.007, +0.062]\* | +0.000 [−0.018, +0.018] | +0.034 [+0.020, +0.049]\* |
| independent · robustness vs margin | corrected | +0.008 [−0.058, +0.068] | −0.043 [−0.081, −0.003]\* | +0.051 [+0.006, +0.094]\* |
| independent · robustness vs margin | zero-shot | +0.050 [−0.039, +0.129] | −0.052 [−0.113, +0.011] | +0.102 [+0.049, +0.145]\* |
| training · both vs margin | corrected | +0.029\* | −0.002 | +0.031\* |
| fresh · both vs margin | corrected | +0.013\* | +0.003 | +0.010\* |
| fresh · robustness vs margin | corrected | −0.036 | −0.042\* | +0.006 |

- **Primary reading:** the interaction is significantly positive and the unseen average is not. That is the "stronger benefit at the training requirement" row of the decision table. It is not the "partial transfer" row.
- **By category (primary comparison, corrected):** the deadline-only, hold-only and joint means are +0.004, −0.005 and −0.003. None is significant.
- **Secondary comparison:** robustness alone has a significantly negative unseen average after correction. Its hold-only (−0.068\*) and joint (−0.044\*) means are negative, and its deadline-only mean (−0.028) is not significant.
- **The training head** gives the largest interaction. It is the head the robustness loss was optimized against, so part of its training-pair advantage is likely fitted to that head.
- **Fresh heads** give a smaller but significant interaction for both vs margin. For robustness vs margin, the training-pair advantage is also negative (−0.036, not significant), so there is no interaction.

## Timing at each requirement

These measures are descriptive, not part of the pre-registered decision. They ignore constant shifts, so only one version is reported.

| Independent heads | jepa | margin | robustness | both | reference | both − margin | margin − jepa |
|---|---|---|---|---|---|---|---|
| (14, 4) | 0.139 | 0.201 | 0.171 | 0.231 | 0.465 | +0.029\* | +0.062\* |
| (14, 8) | 0.112 | 0.208 | 0.181 | 0.240 | 0.471 | +0.033\* | +0.096\* |
| (14, 12) | 0.123 | 0.213 | 0.166 | 0.248 | 0.459 | +0.034\* | +0.090\* |
| (18, 4) | 0.127 | 0.147 | 0.148 | 0.182 | 0.448 | +0.035\* | +0.020 |
| (18, 8) | 0.117 | 0.145 | 0.149 | 0.162 | 0.384 | +0.017 | +0.028 |
| (18, 12) | 0.126 | 0.115 | 0.124 | 0.129 | 0.378 | +0.014 | −0.011 |
| (22, 4) | 0.113 | 0.114 | 0.115 | 0.136 | 0.308 | +0.023\* | +0.001 |
| **(22, 8)** | 0.085 | 0.120 | 0.111 | 0.141 | 0.302 | +0.021\* | +0.035\* |
| (26, 4) | 0.090 | 0.089 | 0.108 | 0.112 | 0.244 | +0.024\* | −0.001 |

(Step match: the share of trials where the predicted deciding step equals the true one.)

- **No predictor reaches its pair's constant-step reference.** The best, 0.248, is about half the 0.459 reference at (14, 12).
- **Unlike MAE, the step-match gain of "+both" over margin-only also shows up at unseen pairs.** It is significant at 6 of 8, with about the same size (+0.023 to +0.035) as at (22, 8). Mean step distance is also lower at (14, 8), (18, 8), (18, 12) and (22, 4).
- **Why step match can improve without MAE improving:** step match depends only on where the minimum falls. MAE depends on the margin value read at that step. A trace can find the right index and still read the wrong level there.
- **margin − jepa step match** is significant only at D = 14 (+0.06 to +0.10\*) and at (22, 8).
- **Robustness alone** shows no consistent step-match difference from margin-only: −0.047\* at (14, 12) and +0.020\* at (26, 4). Its mean step distance is higher at six pairs.
- **Shape error** (mean-removed trace difference) does not depend on (D, L), so it equals Task 9C's values at every pair.
- **Fresh heads** show a both − margin step-match gain only at (14, 8). Their robustness − margin step match is slightly positive at four pairs.

## What this does and does not show

- **It shows** that the robustness-MAE gain from combined supervision over margin-only, established in Tasks 9B and 9C, is specific to the training requirement on average. The unseen-pair average is near zero, both zero-shot and after shift correction.
- **It shows** that robustness loss without margin loss does worse than margin-only at unseen requirements, mostly when the hold length changes.
- **It shows** that margin supervision's MAE gain holds at every requirement tested.
- **It does not show** that combined supervision is equivalent to margin-only at unseen requirements. No equivalence tolerance was set in advance.
- **It does not show** why the advantage fails to transfer. A per-pair benefit that differs in sign (worse at D = 14, better at D = 18 with L ≥ 8) is suggestive but descriptive. Task 10B, retraining at (14, 12), would test whether the advantage follows the training requirement.
- **Seeds are treated as fixed**, as in Tasks 9B and 9C.
- **Only the primary comparison was pre-registered.** The secondary comparison, the per-pair and per-category tables, timing and the non-primary reader groups are uncorrected for multiple testing.
- **The grid is one horizon's worth of pairs.** D = 10 was excluded, and D + L ≤ 30 limits long holds at long deadlines.

## Verification

- 123 tests pass (`PYTHONPATH=src python -m pytest -q tests`). Lint is clean.
- **(22, 8) reproduces Task 9C.** Its per-pair tables equal Task 9C's `shift` section, and its timing equals the `timing` section. A_training equals −(both − margin) from the per-pair tables to 6 decimals.
- **The Task 9C refactors change nothing.** After `shift_tables` and `measure_tables` were extracted, rerunning `shift_analysis` and `timing_analysis` left `results/stl_recovery/task9c_temporal_analysis.json` byte-identical.
- **Shift correction leaves within-mode AUROC exactly unchanged** at every pair.
- **Each 10A run left every earlier section of the results file unchanged.**

## Open issues

The three open issues from Task 9B still stand: older evaluation code in `trainers/`, the unprotected inner readout file, and Task 8's float64 AUROCs.

## How to reproduce

Run from the project root with `PYTHONPATH=src python src/main.py`, setting one block at a time to `"run"`, in this order:

1. `requirement_labels`
2. `requirement_tables`
3. `transfer_intervals`
4. `requirement_timing`

They need the Task 9C traces file (`extract_margin_traces`). Settings are in `temporal_generalization` in `configs/config.yaml`. Each step replaces only its own section of the results file.
