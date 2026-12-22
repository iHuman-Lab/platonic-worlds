# STL-JEPA · CarRacing recovery

Plan for the coding agent and the student. `CLAUDE.md` wins if they disagree.

## What we ask

A world model can look accurate on average and still be wrong about whether a task succeeds. Tasks 1 to 6 measure how often that happens and why. None of them trains the world model with STL.

**The task for the car.** After leaving the center zone, get back and stay for about half a second, within 1.8 seconds.

**One trial.** Take recent images and the actions that follow. Let the model imagine the next 30 steps. Score the imagined drive and the real drive with the same formula. Compare.

One recorded step is 0.06 s, because each action is held for 3 simulator steps.

## Rules

- Do **one task at a time**. State the plan, make small edits, run the check, then stop and wait for the student.
- Leave the existing experiments and their defaults unchanged. Settings for this study go in new sections of `configs/config.yaml`, such as `task`. Run everything from `src/main.py` with `skip_run` blocks.
- Store new data in `dataset_recovery/` and new checkpoints and results under new names. Do not use existing datasets, checkpoints or results.
- The world model never receives true positions. They are used only for the score, the readout and evaluation.
- Do not open the test split before task 6.
- Report what each check showed, including when it fails.

## Task 1. Score a drive and find the trials (done)

`src/stl/score.py` gives the score. `src/stl/recovery.py` finds each trial and names its outcome.

- A trial starts at an **exit**, the first recorded step outside the center zone after a step inside it. The distance is `abs(e_y)`, and exactly on the line counts as inside.
- The two context images end at the exit. The score uses the future steps only.
- Take the worst moment of every stretch that is long enough. The score is the best of these.
- Each trial ends as **settled**, **left again** (came back, then went out), **back too late** (time ran out before it had stayed) or **never back**.

**Check.** From the project root, `PYTHONPATH=src python -m pytest tests` shows 11 passed.

**Pilot.** Seeds 31000 to 31005, the `collect` settings in `configs/config.yaml` as of this commit, 500 recorded steps, first 20 skipped, and 40 future steps required. With `center: 1.5` and `stay: 5` this gives 56 exits.

| Future steps | Settled | Left again | Back too late | Never back |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 0 | 7 | 48 |
| 20 | 17 | 2 | 3 | 34 |
| 30 | 24 | 5 | 5 | 22 |
| 40 | 31 | 7 | 3 | 15 |

For seed 31000 at step 174, the car is back at step 21 and the 30-step score is 0.42569229.

The study uses `center: 2.0` and `stay: 8` instead. Left again and back too late are the trials that depend on timing. On full laps of the same six tracks, without overlapping trials, their share together rises from 15% to 24%. Check this again in task 3. Never use these seeds in the real dataset.

## Task 2. Record the drives

Use the collector in `src/env/`. Record three runs of 50 tracks, with `collection_mode: images`, `image_resolution: low`, `domain_randomize: False` and `max_steps: 1200`.

| Setting | `dataset_recovery/normal` | `dataset_recovery/recovery` | `dataset_recovery/failure` |
| --- | --- | --- | --- |
| `seed` | 60000 | 61000 | 62000 |
| `exploration` | 0.08 | 0.3 | 0.4 |
| `safe_exploration` | True | False | False |
| `boundary_recovery` | True | True | False |
| `babble_prob` | 0.0 | 0.02 | 0.02 |

Record 2 tracks per run first and replay one before recording the rest.

**Check.** Each run has 50 episode files and a `data_info.json`. A replayed episode looks right. None of these seeds was used before.

## Task 3. Cut the drives into pieces

For evaluation, a piece is one trial, so `window_length` is 32. Skip an exit that falls inside the future of the previous trial. For training the world model, use ordinary windows from everywhere on the track. Split by track with `val_per_run: 7` and `test_per_run: 10`.

**Check.** Print, for training and validation, the number of trials and the share of each outcome. Left again and back too late together should be 15% or more, leaving out the normal run, where the car almost always settles. Test that no track appears in two splits.

## Task 4. Train the ordinary world model

Use `src/trainers/conv_jepa.py` with `conv_jepa_horizon: 30`, `conv_jepa_constraint_weight: 0` and `conv_jepa_stl_weight: 0`. It then learns from images and actions only.

**Check, on validation**

- `jepa_last` is lower than `copy_last`, so predicting beats copying the present.
- `jepa_wrong_last` is clearly higher than `jepa_last`, so the actions matter.

If either fails, stop and report. Later results would mean nothing.

## Task 5. Fit the readout

Freeze the world model. Train a small network that maps an embedding of **real** images to the signed distance from the road center, `e_y`. Use the training split only.

**Check.** Report the average validation error next to the error of always guessing the mean.

## Task 6. Compare the scores

| Score | Computed from |
| --- | --- |
| A | True positions |
| B | Readout on the real future images |
| C | Readout on the imagined future |

For every trial, save the three scores, the average distance error of B and C, and the error of C at the step that decides score A. Finish on validation first, then run the test split once.

**Check**

- **How often?** Among the half of the trials where C has the smallest average error, count the wrong verdicts.
- **Why?** Sort the wrong verdicts. If B is wrong too, the model sees badly. If B is right and C is wrong, it imagines badly. Within that second group, count how often C is wrong mainly at the deciding step.
- Report missed failures and false alarms together.

## After task 6

Stop. If most mistakes happen at the deciding step, teach with the score and compare three models with the same data and architecture. They are step-level supervision, the score, and the score with time scrambled.
