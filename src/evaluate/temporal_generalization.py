"""Task 10A: the saved task 9B predictors scored under deadlines and holds they were not trained with, without retraining."""

from collections.abc import Callable

import torch

from evaluate.finetune_comparison import load_checked_cache, reader_groups, setting_scores
from evaluate.readout_matrix import margin_score, paired_interval
from evaluate.temporal_analysis import (
    absolute_error,
    analysis_inputs,
    margin_step,
    measure_tables,
    shift_constants,
    shift_tables,
    shifted_scores,
    timing_scores,
    trace_scores,
    true_margins,
    true_robustness,
)
from utils import save_results


def requirement_config(config: dict, requirement: list[int]) -> dict:
    """config with the reach-and-hold deadline D and hold L of requirement [D, L]; everything else unchanged."""
    deadline, hold = requirement
    return {
        **config,
        "readout_matrix": {**config["readout_matrix"], "deadline": deadline},
        "task": {**config["task"], "stay": hold},
    }


def requirement_category(requirement: list[int], training: list[int]) -> str:
    """Which parameters differ from the training requirement: training, deadline, hold or joint."""
    deadline_changed = requirement[0] != training[0]
    hold_changed = requirement[1] != training[1]
    if deadline_changed and hold_changed:
        return "joint"
    if deadline_changed:
        return "deadline"
    if hold_changed:
        return "hold"
    return "training"


def split_labels(margins: torch.Tensor, runs: list[str], config: dict, training_config: dict) -> dict:
    """True labels of one split under config: settled counts overall and per mode, and change from the training requirement."""
    settled = margin_score(margins, config) >= 0
    training_settled = margin_score(margins, training_config) >= 0
    by_mode = {}
    for run in sorted(set(runs)):
        mask = torch.tensor([trial_run == run for trial_run in runs])
        by_mode[run] = {"trials": int(mask.sum()), "settled": int(settled[mask].sum())}
    return {
        "trials": len(runs),
        "settled": int(settled.sum()),
        "settled_by_mode": by_mode,
        "verdict_flips": (settled != training_settled).float().mean().item(),
        "same_deciding_step": (margin_step(margins, config) == margin_step(margins, training_config)).float().mean().item(),
    }


def modal_step_transfer(train: torch.Tensor, val: torch.Tensor, config: dict) -> dict:
    """The most common true deciding step on train, and how often it is the true deciding step on val."""
    step = margin_step(train, config).mode().values
    return {"step": int(step), "val_rate": (margin_step(val, config) == step).float().mean().item()}


def label_summary(config: dict) -> dict:
    """Per requirement of the grid, from true margins only: category, labels of train and val, and the modal-step reference."""
    cache, _ = load_checked_cache(config["temporal_analysis"], "traces_file", "traces", "traces_sha256")
    settings = config["temporal_generalization"]
    training_config = requirement_config(config, settings["training_requirement"])
    margins = {split: true_margins(cache, split, config) for split in ("train", "val")}
    summary = {}
    for requirement in settings["requirements"]:
        requirement_settings = requirement_config(config, requirement)
        entry = {"category": requirement_category(requirement, settings["training_requirement"])}
        for split, split_margins in margins.items():
            runs = [trial["run"] for trial in cache["trials"][split]]
            entry[split] = split_labels(split_margins, runs, requirement_settings, training_config)
        entry["modal_step"] = modal_step_transfer(margins["train"], margins["val"], requirement_settings)
        summary[f"D{requirement[0]}_L{requirement[1]}"] = entry
    save_results(settings["results_file"], "labels", summary)
    return summary


def requirement_inputs(inputs: dict, config: dict) -> dict:
    """The 9C analysis inputs with true and predicted val robustness rescored under config's deadline and hold."""
    cache = inputs["cache"]
    return {
        **inputs,
        "true": true_robustness(cache, "val", config).to(inputs["true"].device),
        "scores": trace_scores(cache, "val", config),
    }


def requirement_tables(config: dict) -> dict:
    """Per requirement of the grid: train-fitted shifts, and every metric zero-shot (uncorrected) and shift-corrected."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    settings = config["temporal_generalization"]
    cells = {}
    for requirement in settings["requirements"]:
        requirement_settings = requirement_config(config, requirement)
        constants, tables = shift_tables(requirement_inputs(inputs, requirement_settings), requirement_settings, device)
        cells[f"D{requirement[0]}_L{requirement[1]}"] = {"constants": constants, **tables}
    results = {"seeds": inputs["seeds"], **inputs["bootstrap"], "cells": cells}
    save_results(settings["results_file"], "cells", results)
    return results


def mae_advantage(true: torch.Tensor, baseline: torch.Tensor, alternative: torch.Tensor) -> Callable[[torch.Tensor], float]:
    """A = MAE(baseline) - MAE(alternative) on the resampled trials, over every score set; positive favours the alternative."""

    def statistic(indices: torch.Tensor) -> float:
        indices = indices.to(true.device)  # the all-trials index of an estimate arrives on the CPU
        kept = true[indices]
        return absolute_error(baseline[:, indices], kept) - absolute_error(alternative[:, indices], kept)

    return statistic


def mean_of(statistics: list[Callable[[torch.Tensor], float]]) -> Callable[[torch.Tensor], float]:
    """The mean of several statistics on the same resampled trials."""

    def statistic(indices: torch.Tensor) -> float:
        return sum(part(indices) for part in statistics) / len(statistics)

    return statistic


def difference(first: Callable[[torch.Tensor], float], second: Callable[[torch.Tensor], float]) -> Callable[[torch.Tensor], float]:
    """first minus second on the same resampled trials."""

    def statistic(indices: torch.Tensor) -> float:
        return first(indices) - second(indices)

    return statistic


def transfer_statistics(advantages: dict[str, Callable], categories: dict[str, str]) -> dict[str, Callable]:
    """The training-pair advantage, the mean over unseen pairs, their difference, and each category's mean (descriptive)."""
    training = [advantage for key, advantage in advantages.items() if categories[key] == "training"]
    unseen = [advantage for key, advantage in advantages.items() if categories[key] != "training"]
    statistics = {"training": training[0], "unseen_mean": mean_of(unseen), "interaction": difference(training[0], mean_of(unseen))}
    for category in ("deadline", "hold", "joint"):
        members = [advantage for key, advantage in advantages.items() if categories[key] == category]
        statistics[f"{category}_mean"] = mean_of(members)
    return statistics


def cell_inputs(inputs: dict, config: dict, requirement: list[int]) -> dict[str, dict]:
    """One requirement's rescored inputs, zero-shot (uncorrected) and with each predictor's train-fitted shift removed."""
    requirement_settings = requirement_config(config, requirement)
    rescored = requirement_inputs(inputs, requirement_settings)
    constants = shift_constants(inputs["cache"], requirement_settings)
    return {"uncorrected": rescored, "corrected": {**rescored, "scores": shifted_scores(rescored["scores"], constants)}}


def comparison_intervals(
    inputs: dict, cells: dict[str, dict], categories: dict[str, str], readers: list[str], names: tuple[str, str], variant: str
) -> dict:
    """Intervals of every transfer statistic of one comparison (baseline, alternative), reader group and variant."""
    device = inputs["true"].device
    advantages = {}
    for key, cell in cells.items():
        chosen = cell[variant]
        stacks = []
        for name in names:
            stacks.append(torch.stack(setting_scores(chosen["scores"], name, readers, inputs["seeds"])).to(device))
        advantages[key] = mae_advantage(chosen["true"], stacks[0], stacks[1])
    trials, samples, level = len(inputs["trials"]), inputs["samples"], inputs["bootstrap"]["level"]
    intervals = {}
    for name, statistic in transfer_statistics(advantages, categories).items():
        intervals[name] = paired_interval(statistic, trials, samples, level)
    return intervals


def transfer_intervals(config: dict) -> dict:
    """Per reader group, comparison and variant: training-pair advantage, unseen-pair mean, their interaction, category means."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    settings = config["temporal_generalization"]
    rule = settings["primary"]
    cells, categories = {}, {}
    for requirement in settings["requirements"]:
        key = f"D{requirement[0]}_L{requirement[1]}"
        cells[key] = cell_inputs(inputs, config, requirement)
        categories[key] = requirement_category(requirement, settings["training_requirement"])
    tables = {}
    for group, readers in reader_groups(config).items():
        tables[group] = {}
        for alternative in (rule["alternative"], rule["secondary"]):
            names = (rule["baseline"], alternative)
            variants = {}
            for variant in ("uncorrected", "corrected"):
                variants[variant] = comparison_intervals(inputs, cells, categories, readers, names, variant)
            tables[group][f"{alternative}_vs_{rule['baseline']}"] = variants
    results = {"rule": rule, "categories": categories, "seeds": inputs["seeds"], **inputs["bootstrap"], "groups": tables}
    save_results(settings["results_file"], "transfer", results)
    return results


def requirement_timing(config: dict) -> dict:
    """Per requirement and reader group: deciding-step match, step distance and shape error, with paired differences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    true = true_margins(inputs["cache"], "val", config)
    cells = {}
    for requirement in config["temporal_generalization"]["requirements"]:
        measures = timing_scores(inputs["cache"], true, requirement_config(config, requirement))
        groups = {}
        for group, readers in reader_groups(config).items():
            levels, differences = measure_tables(inputs, measures, readers, device)
            groups[group] = {"levels": levels, "differences": differences}
        cells[f"D{requirement[0]}_L{requirement[1]}"] = groups
    results = {"seeds": inputs["seeds"], **inputs["bootstrap"], "cells": cells}
    save_results(config["temporal_generalization"]["results_file"], "timing", results)
    return results
