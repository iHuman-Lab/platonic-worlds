# STL-JEPA · CarRacing recovery — results

Results of tasks 1 to 6 in [stl-jepa-carracing.md](stl-jepa-carracing.md). Every number below is read from `results/stl_recovery/`.

## Answer

**The world model is accurate on average but often wrong about whether the car recovers. Most of those mistakes are not at the deciding step.** On the test split, even in the half of trials where the imagined drive is most accurate, the verdict is wrong in 64 of 132. In none of the 53 cases where the model imagines badly is the error mainly at the deciding step. The condition for the next stage, teaching with the score, is not met, so the study stops here.

## The task and the trial

- **Task.** After leaving the center zone (`|e_y| > 2.0`), get back and stay for 8 steps (about 0.5 s), within 30 steps (1.8 s). One recorded step is 0.06 s.
- **Score.** Take the worst margin `2.0 − |e_y|` of every 9-step stretch, then the best of these. A score of 0 or more means the car settled. The step that sets the score is the **deciding step**.
- **Outcomes.** Settled, left again, back too late, never back.

## Task 1 · Score and trials

`src/stl/score.py` and `src/stl/recovery.py`. Later, `deciding_step` was added and the score was rewritten to use it, with two tests. 26 tests pass.

## Task 2 · Data

Three runs of 50 tracks in `dataset_recovery/{normal,recovery,failure}` (seeds 60000, 61000, 62000). Images are 96×96, at most 1200 steps per track.

## Task 3 · Pieces and split

The split is by track: 99 train, 21 val, 30 test (`split.json`). Trials are listed in `trials.json`.

| Split | Run | Trials | Settled | Left again | Back too late | Never back |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| train | normal | 249 | 242 | 1 | 6 | 0 |
| train | recovery | 326 | 147 | 27 | 40 | 112 |
| train | failure | 347 | 126 | 45 | 41 | 135 |
| val | normal | 48 | 47 | 1 | 0 | 0 |
| val | recovery | 57 | 25 | 6 | 5 | 21 |
| val | failure | 67 | 25 | 5 | 9 | 28 |

Without the normal run, timing outcomes (left again plus back too late) make up 22.7% of train trials and 20.2% of val trials. Both are above the 15% target.

## Task 4 · World model

ConvJEPA trained on images and actions only (horizon 30, constraint and STL weights 0). Results are in `task4_world_model.json`, checkpoint from epoch 16.

| Val metric | Value |
| --- | ---: |
| `jepa_last` | 0.761 |
| `copy_last` | 1.067 |
| `jepa_wrong_last` | 0.958 |

Predicting beats copying the present frame, and wrong actions make the prediction worse (ratio 1.26), so the model uses the actions. Both checks pass.

## Task 5 · Readout

An MLP (512 → 128 → 1) maps frozen teacher embeddings of real 2-frame stacks to `e_y`. Training uses only the train split, for 200 fixed epochs. Targets are capped at ±6.67, the road half-width. Fresh Gaussian noise (σ 0.3) is added to each training batch, so the readout can also read imagined embeddings. σ was chosen on train trials, not on val. Results are in `task5_readout.json`.

| Val, mean abs error | Readout | Guess the train mean |
| --- | ---: | ---: |
| On the road (82% of stacks) | 1.36 | 2.04 |
| All stacks | 3.66 | 4.55 |

When the car is off the road, the readout still places it outside the center zone 67% of the time.

**Cost of the noise.** Without noise, the readout was better on real images (0.93 in-road). But on imagined embeddings it failed: C's error was 7.8, and many outputs stuck at one value. Training with noise moves error from B to C:

| σ (922 train trials) | B verdicts right | C verdicts right | B error | C error |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 768 | 446 | 1.08 | 7.82 |
| 0.1 | 700 | 362 | 1.35 | 4.36 |
| 0.2 | 643 | 433 | 1.49 | 2.62 |
| 0.3 | 629 | 502 | 1.63 | 2.16 |

## Task 6 · Compare the scores

- **A** is the score from true positions.
- **B** is the readout on the real future images.
- **C** is the readout on the imagined future, from rolling out the world model on the taken actions.

**Verdict sorting:**
- A verdict is wrong when its sign differs from A's.
- *Sees badly* means B is wrong too.
- *Imagines badly* means B is right and C is wrong.
- *At the deciding step* means C's error at A's deciding step is at least 2× its average error.

Per-trial values are in `task6_trials.json`, summaries in `task6_summary.json`. Val was finished first. Test was run once.

| | Val, accurate half | Val, all | **Test, accurate half** | Test, all |
| --- | ---: | ---: | ---: | ---: |
| Trials | 86 | 172 | **132** | 263 |
| C wrong | 32 | 72 | **64** | 135 |
| Missed failures | 7 | 14 | **15** | 34 |
| False alarms | 25 | 58 | **49** | 101 |
| Sees badly | 7 | 9 | **11** | 23 |
| Imagines badly | 25 | 63 | **53** | 112 |
| … at the deciding step | 2 | 2 | **0** | 0 |

The accurate half is the trials with C's average error up to 2.28 on both splits.

**By outcome, all test trials:**

| Outcome | Trials | B right | C right |
| --- | ---: | ---: | ---: |
| Settled | 155 | 150 | 54 |
| Left again | 18 | 2 | 8 |
| Back too late | 24 | 3 | 17 |
| Never back | 66 | 26 | 49 |

- **B leans toward "settled".** It is almost always right on settled trials and rarely right on the timing outcomes.
- **C leans toward "fails".** Most of its mistakes are false alarms on trials that really settled.
- **C beats nothing.** Overall C is right in 128 of 263 trials, against 155 for always saying "settled".

## What this does and does not show

- **Shown.** Low average error does not mean right verdicts. Most wrong verdicts come from imagining badly, not seeing badly, and the error is spread over the whole drive rather than concentrated at the deciding step.
- **Weak link.** The readout. To read imagined embeddings it needed noise, which made B worse. A different readout could change the sees/imagines split.
- **Choices.** The 2× rule for "at the deciding step" is one choice among several. The accurate half is defined by C's own error.
- **Single runs.** World model training is not repeatable from run to run. The readout is (fixed seed, fixed train order).

## How to reproduce

Run from the project root. Turn on the matching `skip_run` blocks in `src/main.py`: `train_world_model`, `fit_readout`, `compare_scores`. Settings are in the `task`, `readout` and `compare` sections of `configs/config.yaml`. The checkpoints are `checkpoints/stl_recovery/` (readout) and `world_model.overrides.conv_jepa_checkpoint`.

```bash
LD_LIBRARY_PATH=$CONDA_PREFIX/lib PYTHONPATH=src python -u src/main.py
PYTHONPATH=src python -m pytest -q tests
```
