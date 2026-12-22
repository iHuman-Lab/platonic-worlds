"""Check trial finding and outcome counts on tracks small enough to work out by hand."""

import pytest
import torch

from dataset.trials import check_trial_keys, count_outcomes, find_trials, timing_share

TASK = {"center": 2.0, "stay": 1, "window": 4, "skip_intro": 0}


def test_trials_on_one_track() -> None:
    #        step: 0    1    2    3    4    5    6    7    8    9   10   11   12   13   14
    track = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    # Exits at 1, 6 and 9. The future of 6 is steps 7 to 10, so the exit at 9 is skipped.
    assert find_trials(torch.tensor(track), TASK) == [
        {"exit_step": 1, "outcome": "settled"},  # future 0, 0, 0, 0
        {"exit_step": 6, "outcome": "left again"},  # future 3, 0, 3, 3
    ]


def test_counts_and_shares_per_run() -> None:
    trials = [
        {"run": "failure", "outcome": "never back"},
        {"run": "failure", "outcome": "never back"},
        {"run": "failure", "outcome": "left again"},
        {"run": "failure", "outcome": "settled"},
        {"run": "normal", "outcome": "settled"},
    ]
    counts = count_outcomes(trials)
    assert counts["failure"]["trials"] == 4
    assert counts["failure"]["count"] == {
        "settled": 1,
        "left again": 1,
        "back too late": 0,
        "never back": 2,
    }
    assert counts["failure"]["share"]["never back"] == pytest.approx(0.5)
    assert counts["normal"]["share"]["settled"] == pytest.approx(1.0)


def test_timing_share_leaves_out_runs_not_listed() -> None:
    trials = [
        {"run": "failure", "outcome": "left again"},
        {"run": "failure", "outcome": "never back"},
        {"run": "recovery", "outcome": "back too late"},
        {"run": "recovery", "outcome": "settled"},
        {"run": "normal", "outcome": "settled"},  # not counted
        {"run": "normal", "outcome": "settled"},  # not counted
    ]
    assert timing_share(trials, ["recovery", "failure"]) == pytest.approx(0.5)


def trial(run: str, seed: int, exit_step: int) -> dict:
    return {"run": run, "seed": seed, "exit_step": exit_step}


def test_separate_tracks_and_unique_keys_pass() -> None:
    check_trial_keys({"train": [trial("normal", 1, 30), trial("normal", 1, 90)], "val": [trial("normal", 2, 30)]})


def test_a_track_in_two_splits_is_rejected() -> None:
    with pytest.raises(ValueError, match="shares tracks"):
        check_trial_keys({"train": [trial("normal", 1, 30)], "val": [trial("normal", 1, 90)]})


def test_a_repeated_trial_is_rejected() -> None:
    with pytest.raises(ValueError, match="repeated"):
        check_trial_keys({"train": [trial("failure", 3, 40), trial("failure", 3, 40)]})
