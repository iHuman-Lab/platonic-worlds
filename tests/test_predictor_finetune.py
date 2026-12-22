"""Check the task 9B loss terms on values small enough to work out by hand."""

import json

import pytest
import torch

from trainers.predictor_finetune import (
    batch_schedule,
    capped_targets,
    check_chosen_weights,
    choose_weights,
    comparison_runs,
    gradient_shares,
    jepa_loss,
    lr_runs,
    margin_loss,
    robustness_loss,
    save_new_state,
    selection_runs,
    window_means,
)

CONFIG = {"readout": {"target_clip": 6.67}, "task": {"center": 2.0, "stay": 1}, "readout_matrix": {"deadline": 2}}


def test_jepa_and_margin_losses_are_mean_absolute_gaps() -> None:
    assert jepa_loss(torch.ones(2, 3, 4), torch.zeros(2, 3, 4)).item() == 1.0
    assert torch.equal(margin_loss(torch.tensor([[1.0, -1.0, 3.0]]), torch.zeros(1, 3)), torch.tensor(5.0) / 3.0)


def test_robustness_loss_uses_reach_and_hold() -> None:
    margins = torch.tensor([[-1.0, 0.5, 0.5]])  # deadline 2, hold 1: stretches [-1, .5] and [.5, .5]; robustness 0.5
    assert robustness_loss(margins, torch.tensor([0.0]), CONFIG).item() == 0.5


def test_capped_targets_cap_the_offset_before_the_margin() -> None:
    margins, robustness = capped_targets(torch.tensor([[9.0, 1.0, 0.0]]), CONFIG)
    assert torch.allclose(margins, torch.tensor([[2.0 - 6.67, 1.0, 2.0]]))
    assert torch.allclose(robustness, torch.tensor([1.0]))  # best stretch [1, 2]


def test_batch_schedule_covers_whole_passes_and_repeats_for_a_seed() -> None:
    first, again = batch_schedule(10, 4, 5, seed=3), batch_schedule(10, 4, 5, seed=3)
    assert [b.tolist() for b in first] == [b.tolist() for b in again]
    assert len(first) == 5 and all(len(b) == 4 for b in first)
    assert sorted(torch.cat(first)[:10].tolist()) == list(range(10))  # the first pass visits every trial once


def test_selection_runs_try_each_auxiliary_weight_alone_for_every_seed() -> None:
    config = {
        "random_state": 42,
        "readout_matrix": {"repeat_seeds": [1, 2]},
        "predictor_finetune": {"jepa_weight": 1.0, "lr": 3e-5, "weight_grid": {"margin": [0.1, 10.0], "robustness": [1.0]}},
    }
    runs = selection_runs(config)
    assert len(runs) == 4 * 3
    assert [run["seed"] for run in runs[:3]] == [42, 1, 2]
    assert {run["lr"] for run in runs} == {3e-5}
    by_setting = {run["setting"]: run["weights"] for run in runs}
    assert by_setting == {
        "jepa": {"jepa": 1.0},
        "margin_0.1": {"jepa": 1.0, "margin": 0.1},
        "margin_10.0": {"jepa": 1.0, "margin": 10.0},
        "robustness_1.0": {"jepa": 1.0, "robustness": 1.0},
    }


def test_window_means_average_each_term_since_the_previous_snapshot() -> None:
    history = [{"jepa": float(step), "margin": 1.0} for step in range(1, 7)]
    assert window_means(history, [4, 2, 6]) == {
        2: {"jepa": 1.5, "margin": 1.0},
        4: {"jepa": 3.5, "margin": 1.0},
        6: {"jepa": 5.5, "margin": 1.0},
    }


def test_lr_runs_are_jepa_only_at_every_rate_for_every_seed() -> None:
    config = {
        "random_state": 42,
        "readout_matrix": {"repeat_seeds": [1]},
        "predictor_finetune": {"jepa_weight": 1.0, "lr_grid": [1e-4, 1e-5]},
    }
    assert lr_runs(config) == [
        {"setting": "jepa_lr0.0001", "weights": {"jepa": 1.0}, "lr": 1e-4, "seed": 42},
        {"setting": "jepa_lr0.0001", "weights": {"jepa": 1.0}, "lr": 1e-4, "seed": 1},
        {"setting": "jepa_lr1e-05", "weights": {"jepa": 1.0}, "lr": 1e-5, "seed": 42},
        {"setting": "jepa_lr1e-05", "weights": {"jepa": 1.0}, "lr": 1e-5, "seed": 1},
    ]


def selection_result(setting: str, auroc: float) -> dict:
    return {"setting": setting, "snapshots": {"20": {"readers": {"inner": {"auroc_within_mode": auroc}}}, "10": {"readers": {"inner": {"auroc_within_mode": 0.0}}}}}


def test_choose_weights_takes_the_best_mean_ties_to_the_smaller_and_flags_edges() -> None:
    config = {"predictor_finetune": {"snapshot_updates": [10, 20], "weight_grid": {"margin": [0.1, 1.0, 10.0], "robustness": [0.1, 1.0, 10.0]}}}
    aurocs = {
        "jepa": [0.5, 0.5],
        "margin_0.1": [0.5, 0.6], "margin_1.0": [0.7, 0.7], "margin_10.0": [0.6, 0.6],
        "robustness_0.1": [0.5, 0.5], "robustness_1.0": [0.6, 0.6], "robustness_10.0": [0.6, 0.6],
    }
    runs = [selection_result(setting, auroc) for setting, seeds in aurocs.items() for auroc in seeds]
    choice = choose_weights({"runs": runs}, config)
    assert choice["budget"] == 20
    assert choice["jepa_mean_auroc_within_mode"] == 0.5
    assert choice["chosen"]["margin"]["weight"] == 1.0
    assert not choice["chosen"]["margin"]["at_grid_edge"]
    assert choice["chosen"]["robustness"]["weight"] == 1.0
    assert choice["chosen"]["margin"]["mean_auroc_within_mode"]["0.1"] == 0.55


def test_choose_weights_flags_a_pick_at_the_grid_edge() -> None:
    config = {"predictor_finetune": {"snapshot_updates": [20], "weight_grid": {"margin": [0.1, 1.0, 10.0]}}}
    runs = [selection_result(name, auroc) for name, auroc in [("jepa", 0.5), ("margin_0.1", 0.6), ("margin_1.0", 0.7), ("margin_10.0", 0.8)]]
    assert choose_weights({"runs": runs}, config)["chosen"]["margin"] == {
        "weight": 10.0, "at_grid_edge": True, "mean_auroc_within_mode": {"0.1": 0.6, "1.0": 0.7, "10.0": 0.8},
    }


def test_comparison_runs_reuse_the_chosen_weights_unchanged_in_both() -> None:
    config = {
        "random_state": 42,
        "readout_matrix": {"repeat_seeds": [1]},
        "predictor_finetune": {"jepa_weight": 1.0, "lr": 3e-5, "chosen_weights": {"margin": 10.0, "robustness": 1.0}},
    }
    runs = comparison_runs(config)
    assert [(run["setting"], run["seed"]) for run in runs] == [
        ("jepa", 42), ("jepa", 1), ("margin", 42), ("margin", 1), ("robustness", 42), ("robustness", 1), ("both", 42), ("both", 1),
    ]
    by_setting = {run["setting"]: run["weights"] for run in runs}
    assert by_setting["both"] == {"jepa": 1.0, "margin": 10.0, "robustness": 1.0}
    assert by_setting["margin"] == {"jepa": 1.0, "margin": 10.0}
    assert {run["lr"] for run in runs} == {3e-5}


def test_check_chosen_weights_refuses_weights_that_differ_from_the_saved_choice(tmp_path) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"selection_choice": {"chosen": {"margin": {"weight": 10.0}, "robustness": {"weight": 1.0}}}}))
    config = {"predictor_finetune": {"results_file": str(results), "chosen_weights": {"margin": 10.0, "robustness": 1.0}}}
    check_chosen_weights(config)
    config["predictor_finetune"]["chosen_weights"] = {"margin": 1.0, "robustness": 1.0}
    with pytest.raises(ValueError):
        check_chosen_weights(config)


def test_save_new_state_never_overwrites_a_saved_state(tmp_path) -> None:
    path = tmp_path / "runs" / "jepa_seed42.pt"
    digest = save_new_state({"pred": {"w": torch.ones(2)}}, path)
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        save_new_state({"pred": {"w": torch.zeros(2)}}, path)
    assert torch.equal(torch.load(path)["pred"]["w"], torch.ones(2))


def test_gradient_shares_project_each_term_onto_the_summed_gradient() -> None:
    measured = gradient_shares({"jepa": torch.tensor([1.0, 0.0]), "margin": torch.tensor([1.0, 1.0]), "robustness": torch.tensor([0.0, -1.0])})
    # summed gradient (2, 0): JEPA and margin each push half of it; robustness is orthogonal to it
    assert measured["combined_norm"] == 2.0
    assert measured["jepa_share"] == 0.5 and measured["margin_share"] == 0.5 and measured["robustness_share"] == 0.0
    assert abs(measured["margin_cosine_with_jepa"] - 2**-0.5) < 1e-6
    assert measured["robustness_cosine_with_jepa"] == 0.0
    assert "jepa_cosine_with_jepa" not in measured


def test_gradient_shares_turn_negative_for_a_term_that_opposes_the_update() -> None:
    measured = gradient_shares({"jepa": torch.tensor([-1.0, 0.0]), "margin": torch.tensor([3.0, 0.0])})
    assert measured["jepa_share"] == -0.5 and measured["margin_share"] == 1.5
    assert measured["margin_cosine_with_jepa"] == -1.0
