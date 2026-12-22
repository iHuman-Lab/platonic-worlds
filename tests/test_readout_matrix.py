"""Check what the task 8 heads are fitted to and what their outputs stand for."""

import pytest
import torch

from evaluate.readout_matrix import (
    batched_within_group_auroc,
    auroc,
    constant_margins,
    evaluate_cell,
    head_margin,
    head_target,
    interval_tally,
    paired_interval,
    seed_auroc_interval,
    track_resamples,
    within_group_auroc,
)

CONFIG = {"readout": {"target_clip": 6.67}, "task": {"center": 2.0}}
OFFSETS = torch.tensor([[-9.0, -3.0, 0.0, 1.5, 8.0]])


def test_offset_target_is_capped_at_the_clip() -> None:
    assert torch.equal(head_target(OFFSETS, "offset", CONFIG), torch.tensor([[-6.67, -3.0, 0.0, 1.5, 6.67]]))


def test_margin_target_is_the_margin_of_the_capped_offset() -> None:
    expected = [[2.0 - 6.67, -1.0, 2.0, 0.5, 2.0 - 6.67]]
    assert torch.allclose(head_target(OFFSETS, "margin", CONFIG), torch.tensor(expected))


def test_both_heads_stand_for_the_same_margin_on_their_own_targets() -> None:
    from_offset = head_margin(head_target(OFFSETS, "offset", CONFIG), "offset", CONFIG)
    from_margin = head_margin(head_target(OFFSETS, "margin", CONFIG), "margin", CONFIG)
    assert torch.equal(from_offset, from_margin)


def test_an_unknown_target_is_rejected() -> None:
    with pytest.raises(ValueError):
        head_target(OFFSETS, "distance", CONFIG)


def test_a_perfect_prediction_has_no_error_and_full_balanced_accuracy() -> None:
    offset = torch.tensor([[0.0] * 30, [5.0] * 30])  # one settles, one never comes back
    trials = [{"run": "normal", "outcome": "settled"}, {"run": "failure", "outcome": "never back"}]
    config = {**CONFIG, "readout_matrix": {"deadline": 22}, "task": {"center": 2.0, "stay": 8}}
    metrics, scores = evaluate_cell(offset, 2.0 - offset.abs(), trials, config)
    assert (metrics["robustness_mae"], metrics["balanced_accuracy"]) == (0.0, 1.0)
    assert scores.tolist() == [2.0, -3.0]


def test_the_constant_baseline_outputs_the_train_mean_everywhere() -> None:
    train = torch.tensor([[1.0, -3.0], [9.0, 0.0]])  # capped offsets 1, -3, 6.67, 0
    margins = constant_margins(train, torch.zeros(3, 2), "margin", CONFIG)
    expected = (1.0 + -1.0 + (2.0 - 6.67) + 2.0) / 4
    assert torch.allclose(margins, torch.full((3, 2), expected))


TRIALS = [  # two runs; track (normal, 1) has two trials
    {"run": "normal", "seed": 1}, {"run": "normal", "seed": 1}, {"run": "normal", "seed": 2},
    {"run": "failure", "seed": 7}, {"run": "failure", "seed": 8}, {"run": "failure", "seed": 9},
]


def test_resamples_keep_whole_tracks_and_tracks_per_run() -> None:
    for indices in track_resamples(TRIALS, resamples=50, seed=0):
        picked = [TRIALS[i] for i in indices.tolist()]
        assert sum(trial["run"] == "failure" for trial in picked) == 3  # three failure tracks, one trial each
        assert indices.tolist().count(0) == indices.tolist().count(1)  # the two trials of track 1 travel together


def test_identical_methods_give_a_zero_interval() -> None:
    errors = torch.rand(6)
    gap = paired_interval(lambda i: (errors[i] - errors[i]).mean().item(), 6, track_resamples(TRIALS, 50, 0), 0.95)
    assert gap == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_tally_separates_negative_estimates_from_intervals_that_exclude_zero() -> None:
    intervals = [
        {"estimate": -0.2, "low": -0.3, "high": -0.1},  # below zero, interval excludes zero
        {"estimate": -0.1, "low": -0.2, "high": 0.1},  # below zero, interval includes zero
        {"estimate": 0.2, "low": 0.1, "high": 0.3},  # above zero, interval excludes zero
    ]
    tally = interval_tally(intervals)
    assert (tally["estimates_below_zero"], tally["intervals_below_zero"], tally["intervals_above_zero"]) == (2, 1, 1)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        ([3.0, 2.0, 1.0, 0.0], 1.0),  # every settled trial above every failed one
        ([0.0, 1.0, 2.0, 3.0], 0.0),  # reversed
        ([-1.0, -1.0, -1.0, -1.0], 0.5),  # constant: all ties
        ([2.0, 0.5, 1.0, 0.0], 0.75),  # 3 of 4 settled-failed pairs in order
    ],
)
def test_auroc_counts_ordered_pairs_and_half_ties(score: list[float], expected: float) -> None:
    settled = torch.tensor([True, True, False, False])
    assert auroc(settled, torch.tensor(score)) == expected


def test_within_group_auroc_ignores_pairs_across_groups() -> None:
    settled = torch.tensor([True, False, True, False])
    score = torch.tensor([1.0, 0.0, -5.0, -6.0])  # ordered inside each group, not across them
    groups = torch.tensor([0, 0, 1, 1])
    assert within_group_auroc(settled, score, groups) == 1.0
    assert auroc(settled, score) == 0.75  # pooled, (settled -5) loses to (failed 0)


def test_seed_auroc_interval_averages_seeds() -> None:
    settled = torch.tensor([True, True, False, False, True, False])
    perfect, reversed_ = torch.tensor([3.0, 2.0, 1.0, 0.0, 5.0, -1.0]), -torch.tensor([3.0, 2.0, 1.0, 0.0, 5.0, -1.0])
    groups = torch.zeros(6, dtype=torch.long)
    result = seed_auroc_interval(settled, [perfect, reversed_], groups, track_resamples(TRIALS, 20, 0), 0.95)
    assert result["estimate"] == 0.5


def test_batched_within_group_auroc_matches_each_set_scored_alone() -> None:
    generator = torch.Generator().manual_seed(0)
    settled = torch.rand(30, generator=generator) > 0.5
    groups = torch.randint(3, (30,), generator=generator)
    scores = torch.randint(5, (7, 30), generator=generator).float()  # small integers, so ties occur
    batched = batched_within_group_auroc(settled, scores, groups)
    assert batched.tolist() == [within_group_auroc(settled, score, groups) for score in scores]
