"""Check the task 9C outcome-split metrics on hand-sized scores."""

import torch

from evaluate.temporal_analysis import (
    boundary_masks,
    boundary_metrics,
    error_metrics,
    horizon_errors,
    modal_step_rate,
    outcome_detail,
    outcome_metrics,
    shift_constants,
    shifted_scores,
    timing_measures,
    transfer_gaps,
)

TRUE = torch.tensor([1.0, 0.5, -1.0, -2.0])  # two settled trials, two failed
STACK = torch.tensor([[1.5, -0.5, 0.0, -1.0], [1.0, 0.5, -3.0, -2.0]])  # two score sets


def test_outcome_metrics_keep_only_their_class() -> None:
    metrics = outcome_metrics(TRUE)
    everything = torch.arange(4)
    assert metrics["mae_settled"](STACK, everything) == 0.375  # (0.5 + 1.0 + 0 + 0) / 4
    assert metrics["bias_settled"](STACK, everything) == -0.125
    assert metrics["mae_failed"](STACK, everything) == 1.0  # (1 + 1 + 2 + 0) / 4
    assert metrics["bias_failed"](STACK, everything) == 0.0
    assert metrics["false_success_rate"](STACK, everything) == 0.25  # only the 0.0 on a failed trial counts as settled
    assert metrics["missed_recovery_rate"](STACK, everything) == 0.25


def test_outcome_metrics_follow_the_resampled_trials() -> None:
    metrics = outcome_metrics(TRUE)
    resample = torch.tensor([1, 1, 3])  # trial 1 drawn twice, trial 3 once
    assert metrics["missed_recovery_rate"](STACK, resample) == 0.5
    assert metrics["mae_failed"](STACK, resample) == 0.5


def test_outcome_detail_reports_each_outcome() -> None:
    masks = {"settled": TRUE >= 0, "never back": TRUE < 0}
    detail = outcome_detail(STACK, TRUE, masks)
    assert detail["settled"] == {"trials": 2, "mae": 0.375, "bias": -0.125}
    assert detail["never back"]["trials"] == 2


def test_boundary_masks_bin_the_distance_from_zero_with_an_open_last_bin() -> None:
    true = torch.tensor([0.1, -0.1, 0.3, -0.7, 2.0, -5.0, 0.5])
    masks = boundary_masks(true, [0.0, 0.25, 0.5])
    assert list(masks) == ["[0.0,0.25)", "[0.25,0.5)", ">=0.5"]
    assert masks["[0.0,0.25)"].tolist() == [True, True, False, False, False, False, False]
    assert masks["[0.25,0.5)"].tolist() == [False, False, True, False, False, False, False]
    assert masks[">=0.5"].tolist() == [False, False, False, True, True, True, True]  # 0.5 starts the open bin


def test_boundary_metrics_score_each_bin_alone() -> None:
    masks = boundary_masks(TRUE, [0.0, 1.0])  # TRUE = 1.0, 0.5, -1.0, -2.0
    metrics = boundary_metrics(TRUE, masks)
    everything = torch.arange(4)
    assert metrics["[0.0,1.0)/mae"](STACK, everything) == 0.5  # trial 1 only: errors 1.0 and 0.0
    assert metrics["[0.0,1.0)/verdict_agreement"](STACK, everything) == 0.5
    # 5 of 6 agree: the 0.0 on a failed trial counts as settled; compared in float32, as the metric computes it
    assert metrics[">=1.0/verdict_agreement"](STACK, everything) == torch.tensor(5 / 6).item()


def test_squared_bias_and_error_variance_add_up_to_mse() -> None:
    metrics = error_metrics(TRUE, torch.zeros(4, dtype=torch.long))
    resample = torch.tensor([0, 2, 2, 3])
    split = metrics["squared_bias"](STACK, resample) + metrics["error_variance"](STACK, resample)
    assert abs(split - metrics["mse"](STACK, resample)) < 1e-6


def test_shift_constants_are_mean_train_errors() -> None:
    config = {"task": {"center": 2.0, "stay": 1}, "readout_matrix": {"deadline": 2}}
    offsets = torch.tensor([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])  # flat traces: true robustness 1.5 and 1.0
    margins = torch.tensor([[2.0, 2.0, 2.0], [1.5, 1.5, 1.5]])  # predicted 2.0 and 1.5: both 0.5 too high
    cache = {"offset": {"train": offsets}, "traces": {"run": {"train": {"head": margins}}}}
    assert shift_constants(cache, config) == {"run": {"head": 0.5}}


def test_a_shift_moves_bias_but_not_the_ranking() -> None:
    metrics = error_metrics(TRUE, torch.zeros(4, dtype=torch.long))
    raised = TRUE.unsqueeze(0) + 0.75
    corrected = shifted_scores({"run": {"head": raised}}, {"run": {"head": 0.75}})["run"]["head"]
    everything = torch.arange(4)
    assert metrics["auroc_within_mode"](corrected, everything) == metrics["auroc_within_mode"](raised, everything)
    assert metrics["bias"](raised, everything) == 0.75
    assert metrics["bias"](corrected, everything) == 0.0
    assert metrics["error_variance"](raised, everything) == 0.0


STEP_CONFIG = {"task": {"stay": 1}, "readout_matrix": {"deadline": 2}}  # starts 1..2, two-sample stretches, three steps


def test_timing_measures_ignore_a_constant_shift() -> None:
    true = torch.tensor([[0.0, 1.0, 2.0], [3.0, 1.0, 0.0]])
    predicted = torch.tensor([[1.0, 0.0, 2.0], [2.0, 2.0, 1.0]])
    plain = timing_measures(predicted, true, STEP_CONFIG)
    raised = timing_measures(predicted + 5.0, true, STEP_CONFIG)
    for measure in plain:
        assert torch.allclose(plain[measure], raised[measure])


def test_timing_measures_compare_deciding_steps() -> None:
    true = torch.tensor([[0.0, 1.0, 2.0], [3.0, 1.0, 0.0]])  # deciding steps 1 and 1
    predicted = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])  # deciding steps 1 and 1, second trial reversed
    measures = timing_measures(predicted, true, STEP_CONFIG)
    assert measures["step_match"].tolist() == [1.0, 1.0]
    assert measures["step_distance"].tolist() == [0.0, 0.0]
    assert measures["shape_error"].tolist() == [0.0, torch.tensor(16 / 9).item()]  # demeaned [-1, 0, 1] vs [5/3, -1/3, -4/3]


def test_horizon_errors_average_each_step() -> None:
    true = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    stack = torch.stack([true + torch.tensor([1.0, -2.0]), true])  # one set off by +1 then -2, one exact
    assert horizon_errors(stack, true) == {"mae": [0.5, 1.0], "bias": [0.5, -1.0]}


def test_modal_step_rate_guesses_the_commonest_step() -> None:
    true = torch.tensor([[0.0, 1.0, 2.0], [0.0, 2.0, 1.0], [0.0, 3.0, 0.0]])  # deciding steps 1, 2, 0
    assert modal_step_rate(true, STEP_CONFIG) == torch.tensor(1 / 3).item()


def test_transfer_gaps_subtract_recorded_from_imagined() -> None:
    metrics = error_metrics(TRUE, torch.zeros(4, dtype=torch.long))
    inputs = {
        "trials": [{}] * 4, "samples": [torch.tensor([0, 1, 2, 3]), torch.tensor([0, 0, 2, 3])],
        "bootstrap": {"level": 0.95}, "pairs": [["a", "b"]],
    }
    recorded = {"a": TRUE.unsqueeze(0), "b": TRUE.unsqueeze(0)}
    imagined = {"a": TRUE.unsqueeze(0) + 0.5, "b": TRUE.unsqueeze(0) + 0.25}  # a drifts twice as far from the truth
    gaps, differences = transfer_gaps(inputs, imagined, recorded, metrics)
    assert gaps["a"]["bias"]["estimate"] == 0.5
    assert gaps["b"]["robustness_mae"]["estimate"] == 0.25
    assert differences["a_minus_b"]["bias"]["estimate"] == 0.25
    assert differences["a_minus_b"]["auroc_within_mode"]["estimate"] == 0.0
