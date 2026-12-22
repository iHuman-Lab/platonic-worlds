"""Check the within-mode action swaps."""

import pytest
import torch

from evaluate.action_control import error_shift, mode_derangement, score_shift

TRIALS = [{"run": "normal"}] * 4 + [{"run": "failure"}] * 3


def test_swaps_stay_within_mode_and_never_keep_a_trial_own_actions() -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):
        permutation = mode_derangement(TRIALS, generator)
        assert sorted(permutation.tolist()) == list(range(7))  # a permutation
        assert not (permutation == torch.arange(7)).any()  # no trial keeps its own actions
        assert all(TRIALS[i]["run"] == TRIALS[j]["run"] for i, j in enumerate(permutation.tolist()))


def test_a_mode_with_one_trial_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be swapped"):
        mode_derangement([{"run": "normal"}, {"run": "normal"}, {"run": "failure"}], torch.Generator().manual_seed(0))


def test_score_and_error_shift_follow_the_condition() -> None:
    true = torch.tensor([1.0, -1.0])
    original = torch.tensor([[1.0, -1.0]])  # one seed, perfect
    condition = torch.tensor([[[0.5, -1.5]], [[1.5, -0.5]]])  # two swaps, each 0.5 off
    masks = {"normal": torch.tensor([True, False]), "failure": torch.tensor([False, True])}
    shift = score_shift(original, condition, masks)
    assert (shift["all"]["mean_change"], shift["all"]["mean_abs_change"]) == (0.0, 0.5)
    error = error_shift(true, original, condition, masks, None, 0.95)
    assert error["all"] == {"estimate": 0.5}
