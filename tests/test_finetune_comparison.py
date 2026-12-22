"""Check the task 9B pairing of predictors and readers, and the paired differences, on hand-sized scores."""

import torch

from evaluate.finetune_comparison import compare_pair, compared_settings, paired_scores, predictor_name, reader_groups


def test_compared_settings_lists_each_setting_once_in_first_seen_order() -> None:
    pairs = [["both", "margin"], ["robustness", "margin"], ["margin", "jepa"], ["both", "jepa"]]
    assert compared_settings(pairs) == ["both", "margin", "robustness", "jepa"]


def test_predictor_name_gives_the_baseline_no_seed() -> None:
    assert predictor_name("task4", None) == "task4"
    assert predictor_name("task4", 3) == "task4"
    assert predictor_name("margin", 3) == "margin_seed3"


def test_reader_groups_keep_the_training_head_apart() -> None:
    groups = reader_groups({"random_state": 42, "readout_matrix": {"repeat_seeds": [1, 2]}})
    assert groups == {"independent": ["recorded_seed1", "recorded_seed2"], "training": ["recorded_seed42"], "fresh": ["fresh"]}


def test_paired_scores_pair_by_seed_and_reader_and_repeat_the_baseline() -> None:
    scores = {
        "task4": {"a": torch.tensor([0.0]), "b": torch.tensor([1.0])},
        "jepa_seed1": {"a": torch.tensor([2.0]), "b": torch.tensor([3.0])},
        "jepa_seed2": {"a": torch.tensor([4.0]), "b": torch.tensor([5.0])},
    }
    after, before = paired_scores(scores, "jepa", "task4", ["a", "b"], [1, 2])
    assert [value.item() for value in after] == [2.0, 3.0, 4.0, 5.0]
    assert [value.item() for value in before] == [0.0, 1.0, 0.0, 1.0]


def test_compare_pair_gives_after_minus_before() -> None:
    true = torch.tensor([1.0, 1.0, -1.0, -1.0])
    modes = torch.zeros(4, dtype=torch.long)
    perfect = torch.tensor([1.0, 1.0, -1.0, -1.0])
    reversed_ = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    result = compare_pair(true, modes, [perfect], [reversed_], None, 0.95)
    assert result["auroc_within_mode"] == {"estimate": 1.0}
    assert result["robustness_mae"] == {"estimate": -2.0}
