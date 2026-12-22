"""Check the task 10A requirement helpers and label summary on hand-sized traces."""

import torch

from evaluate.temporal_generalization import (
    mae_advantage,
    modal_step_transfer,
    requirement_category,
    requirement_config,
    requirement_inputs,
    split_labels,
    transfer_statistics,
)

CONFIG = {"task": {"center": 2.0, "stay": 1}, "readout_matrix": {"deadline": 2, "chunk_trials": 8}}


def test_requirement_config_overrides_only_deadline_and_hold() -> None:
    changed = requirement_config(CONFIG, [3, 0])
    assert changed["readout_matrix"] == {"deadline": 3, "chunk_trials": 8}
    assert changed["task"] == {"center": 2.0, "stay": 0}
    assert CONFIG["readout_matrix"]["deadline"] == 2 and CONFIG["task"]["stay"] == 1  # the original is untouched


def test_requirement_category_names_what_changed() -> None:
    training = [22, 8]
    assert requirement_category([22, 8], training) == "training"
    assert requirement_category([14, 8], training) == "deadline"
    assert requirement_category([22, 4], training) == "hold"
    assert requirement_category([26, 4], training) == "joint"


def test_split_labels_count_settled_trials_and_flips() -> None:
    margins = torch.tensor([[-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    longer = requirement_config(CONFIG, [3, 0])  # any single step from the first three counts
    labels = split_labels(margins, ["a", "a", "b"], longer, CONFIG)
    assert labels["settled"] == 3  # every trace has a positive step somewhere
    assert labels["settled_by_mode"] == {"a": {"trials": 2, "settled": 2}, "b": {"trials": 1, "settled": 1}}
    assert labels["verdict_flips"] == torch.tensor(2 / 3).item()  # under D=2, L=1 only the second trace holds two steps
    assert labels["same_deciding_step"] == torch.tensor(1 / 3).item()


def test_modal_step_comes_from_train_and_is_scored_on_val() -> None:
    train = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])  # deciding steps 1, 1, 2
    val = torch.tensor([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]])  # deciding steps 2, 2, 1
    assert modal_step_transfer(train, val, CONFIG) == {"step": 1, "val_rate": torch.tensor(1 / 3).item()}


def test_requirement_inputs_rescore_truth_and_predictions() -> None:
    offsets = torch.tensor([[3.0, 1.0, 3.0]])  # true margins -1, 1, -1: only a single step is ever positive
    margins = torch.tensor([[0.5, -0.5, 2.0]])
    cache = {"offset": {"val": offsets}, "traces": {"run": {"val": {"head": margins}}}}
    inputs = {"cache": cache, "true": torch.zeros(1), "seeds": [1]}
    held = requirement_inputs(inputs, CONFIG)  # D=2, L=1: best of the stretches [0, 1] and [1, 2]
    single = requirement_inputs(inputs, requirement_config(CONFIG, [3, 0]))  # D=3, L=0: best single step of the three
    assert held["true"].tolist() == [-1.0] and single["true"].tolist() == [1.0]
    assert held["scores"]["run"]["head"].tolist() == [-0.5] and single["scores"]["run"]["head"].tolist() == [2.0]
    assert held["seeds"] == [1]  # everything else is carried over


def test_mae_advantage_is_positive_when_the_alternative_is_closer() -> None:
    true = torch.tensor([0.0, 1.0, 2.0])
    baseline = torch.tensor([[1.0, 2.0, 3.0]])  # off by 1 everywhere
    alternative = torch.tensor([[0.0, 1.0, 4.0], [0.0, 1.0, 2.0]])  # off by 2 on the last trial in one set, exact in the other
    advantage = mae_advantage(true, baseline, alternative)
    assert abs(advantage(torch.arange(3)) - (1.0 - 2.0 / 6.0)) < 1e-6
    assert advantage(torch.tensor([0, 0, 1])) == 1.0  # resampled trials without the last one


def test_transfer_statistics_split_training_from_unseen_pairs() -> None:
    def constant(value: float):
        return lambda indices: value

    advantages = {"train": constant(0.3), "d": constant(0.1), "h": constant(0.0), "j1": constant(-0.1), "j2": constant(0.2)}
    categories = {"train": "training", "d": "deadline", "h": "hold", "j1": "joint", "j2": "joint"}
    statistics = transfer_statistics(advantages, categories)
    everything = torch.arange(2)
    assert statistics["training"](everything) == 0.3
    assert abs(statistics["unseen_mean"](everything) - 0.05) < 1e-12
    assert abs(statistics["interaction"](everything) - 0.25) < 1e-12  # positive: a larger benefit at the training pair
    assert statistics["deadline_mean"](everything) == 0.1 and statistics["hold_mean"](everything) == 0.0
    assert abs(statistics["joint_mean"](everything) - 0.05) < 1e-12
