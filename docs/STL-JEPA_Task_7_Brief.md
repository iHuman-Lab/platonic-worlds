# STL-JEPA · Coding agent handoff

**Current assignment — Task 7 only.** Generalize the existing CarRacing recovery score into a reusable, differentiable reach-and-hold evaluator. Stop after verification and report the results. Leave model training, datasets, checkpoints and published results unchanged.

## Research goal

Can an action-conditioned visual world model predict how well a proposed maneuver will satisfy a temporal requirement? During training, measured physical states provide signed predicate margins. A readout will estimate the same margins from predicted visual embeddings. Both traces must pass through the same STL evaluator so that future experiments can compare their scores, including violations.

CarRacing is the first application. A Sawyer manipulation task could later supply a margin measuring how far an object is inside a goal region. Only the margin definition, sampling period and time bounds should depend on the environment.

## Starting point

Work in [Bkdogbey/platonic-worlds](https://github.com/Bkdogbey/platonic-worlds). Create `stl-jepa/core` from `stl-jepa/carracing` if the new branch does not already exist. The audited baseline is [cd0e22d](https://github.com/Bkdogbey/platonic-worlds/commit/cd0e22dde5c80740b3939bcb1b3385f6884f3c76). Check for intervening changes and preserve existing work. Record the starting commit.

Read the recovery study in **docs/stl-jepa-carracing.md**, the existing scoring and trial functions in **src/stl/score.py** and **src/stl/recovery.py**, and their tests. Inspect **src/stl/specs.py** for reusable components. Briefly explain the current behavior and the smallest proposed change before editing.

## Required behavior

Accept a batch of signed margin traces with shape **[B, H]** and integer bounds **D** and **L**. Return one exact robustness score per trace, shape **[B]**. Preserve device, floating-point dtype and automatic differentiation. Keep simulator imports, physical-state indexing and unit conversion outside the evaluator.

$$
R_{D,L}(m)=\max_{1\le s\le D}\min_{0\le k\le L}m_{s+k}.
$$

- Future step 1 is the first sample after the decision. The current observation is excluded.
- D is the latest permitted start. L counts additional steps, so a valid stretch contains L + 1 samples. Reject D < 1, L < 0 or D + L > H.
- A score of zero counts as satisfaction. On ties, choose the earliest best start and then the earliest minimum within that stretch. Preserve the existing zero-based deciding index and gradient behavior.
- Preserve the existing CarRacing callers and public functions. CarRacing converts lateral offset to the margin $2-|e_y|$. Its current settings are H = 30, D = 22 and L = 8. Nine samples span 0.48 seconds at 0.06 seconds per step.

## Definition of done

| Check | Expected result |
|---|---|
| Existing tests | Original scoring and recovery tests still pass unchanged. |
| Independent comparison | Compare against the pre-change implementation on random batches and ties. For D = H − L, scores, deciding indices and gradients with respect to the same input agree. Avoid comparing two wrappers calling the same new function. |
| Latest valid start | At D = 22 and L = 8, 21 negative samples followed by nine +1 samples score +1. With 22 samples at −1 followed by eight +1 samples, the score is −1. |
| Boundary and timing | Nine final zeros after 21 negative samples score zero. Verify L = 0, D = 1, invalid bounds and a later good stretch outside the deadline. |
| Reuse across requirements | For two 30-step traces initially at −0.4, set A to +1.2 at steps 3–6 and B to +0.8 at steps 12–24. With (D,L) = (8,2), A wins. With (20,8), B wins. |
| Gradient | Verify the selected sample receives the gradient, including on ties. Samples beyond D + L receive zero. |

## Report and stop

Report the branch and base commit, changed files, test commands and results, any discrepancies and remaining limitations. If a dependency prevents a check, identify which checks remain unverified. Do not begin readout fitting, model training, Sawyer integration, a general formula parser or a new data collection run. The next research decision is whether the frozen readout works equally well on observed and imagined embeddings.
