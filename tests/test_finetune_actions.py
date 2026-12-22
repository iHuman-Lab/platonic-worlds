"""Check the task 9B action-control rows line up: each swapped row against its own original row."""

import torch

from evaluate.finetune_actions import effect_change, effect_pair


def test_effect_pair_repeats_each_original_row_once_per_swap() -> None:
    cache = {"scores": {}}
    for seed in (1, 2):
        cache["scores"][f"margin_seed{seed}"] = {
            "original": {"a": torch.tensor([float(seed), 0.0])},
            "swapped": {"a": torch.tensor([[seed + 0.1, 0.0], [seed + 0.2, 0.0], [seed + 0.3, 0.0]])},
            "repeated_start": {"a": torch.tensor([seed + 0.5, 0.0])},
        }
    changed, original = effect_pair(cache, "margin", "swapped", ["a"], [1, 2])
    assert changed[:, 0].tolist() == torch.tensor([1.1, 1.2, 1.3, 2.1, 2.2, 2.3]).tolist()
    assert original[:, 0].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    repeated, alone = effect_pair(cache, "margin", "repeated_start", ["a"], [1, 2])
    assert repeated[:, 0].tolist() == [1.5, 2.5] and alone[:, 0].tolist() == [1.0, 2.0]


def test_effect_change_takes_changed_minus_original() -> None:
    def total(stack: torch.Tensor, indices: torch.Tensor) -> float:
        return stack[:, indices].sum().item()

    change = effect_change(total)
    pair = (torch.tensor([[5.0, 1.0]]), torch.tensor([[2.0, 1.0]]))
    assert change(pair, torch.tensor([0, 1])) == 3.0
    assert change(pair, torch.tensor([1])) == 0.0
