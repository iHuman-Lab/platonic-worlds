"""Task 9B: task 9A's action controls on the task 4 predictor and every fine-tuned predictor, on val."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from evaluate.action_control import action_conditions, latent_summary
from evaluate.finetune_comparison import (
    compared_settings,
    comparison_predictors,
    fresh_hashes,
    load_checked_cache,
    load_fresh_readout,
    load_val_scores,
    predictor_name,
    reader_groups,
    recorded_readers,
)
from evaluate.finetune_eval import apply_dynamics_state, read_traces
from evaluate.readout_matrix import (
    batched_within_group_auroc,
    margin_score,
    mode_codes,
    seed_metric_interval,
    track_resamples,
)
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model
from trainers.predictor_finetune import save_new_state, trial_tensors
from utils import save_results


def score_embeddings(
    readers: dict[str, Readout], embeddings: torch.Tensor, config: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Predicted robustness per trial from every reader reading embeddings [trials, horizon, dim]."""
    scores = {}
    for name, traces in read_traces(readers, embeddings, config, device).items():
        scores[name] = margin_score(traces, config)
    return scores


def predictor_actions(
    config: dict, model: ConvJEPA, state: dict, val: dict[str, torch.Tensor], trials: list[dict],
    readers: dict[str, Readout], device: torch.device,
) -> tuple[dict, dict[str, list[float]]]:
    """Reader scores: original actions, each within-mode swap [swaps, trials], the repeated start; and latent distances."""
    score = partial(score_embeddings, readers, config=config, device=device)
    outputs = action_conditions(config, apply_dynamics_state(model, state), val, score, trials, device)
    scores = {"original": outputs["original"], "swapped": {}, "repeated_start": outputs["repeated_start"]}
    for name in readers:
        scores["swapped"][name] = torch.stack([swap[name] for swap in outputs["swapped"]])
    return scores, latent_summary(outputs["latent_shift"], val["targets"], outputs["permutations"])


def extract_action_scores(config: dict) -> dict:
    """Action-control scores of task 4 and every comparison run on val; scores cached, latent distances saved."""
    settings = config["predictor_finetune"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val, trials = trial_tensors(config, config["readout_matrix"]["eval_split"])
    dim = val["start"].shape[-1]
    recorded = recorded_readers(config, dim, device)
    fresh_sha256 = fresh_hashes(config)
    model = load_world_model(config).to(device)
    scores, latent = {}, {}
    for setting, seed, state in comparison_predictors(config, model):
        name = predictor_name(setting, seed)
        readers = {**recorded, "fresh": load_fresh_readout(config, name, fresh_sha256[name], dim, device)}
        scores[name], latent[name] = predictor_actions(config, model, state, val, trials, readers, device)
    true = margin_score(config["task"]["center"] - val["offset"].abs(), config)
    cache_sha256 = save_new_state({"trials": trials, "true": true, "scores": scores}, Path(settings["action_scores_file"]))
    results = {"scores_sha256": cache_sha256, "permutations": config["action_control"]["permutations"], "latent": latent}
    save_results(settings["results_file"], "comparison_actions", results)
    return results


def condition_stack(cache: dict, setting: str, condition: str, readers: list[str], seeds: list[int]) -> torch.Tensor:
    """One setting's scores under one condition as rows [sets, trials]: by seed, then reader, then swap."""
    rows = []
    for seed in seeds:
        for reader in readers:
            scores = cache["scores"][predictor_name(setting, seed)][condition][reader]
            rows.append(scores.reshape(-1, scores.shape[-1]))
    return torch.cat(rows)


def effect_pair(
    cache: dict, setting: str, condition: str, readers: list[str], seeds: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The condition's rows and the matching original rows, each original row repeated once per swap."""
    changed = condition_stack(cache, setting, condition, readers, seeds)
    original = condition_stack(cache, setting, "original", readers, seeds)
    return changed, original.repeat_interleave(len(changed) // len(original), dim=0)


def batched_metrics(true: torch.Tensor, modes: torch.Tensor) -> dict[str, Callable[[torch.Tensor, torch.Tensor], float]]:
    """Mean within-mode AUROC and mean robustness MAE over the rows of a score stack, on the resampled trials."""
    settled = true >= 0

    def auroc_within_mode(stack: torch.Tensor, indices: torch.Tensor) -> float:
        return batched_within_group_auroc(settled[indices], stack[:, indices], modes[indices]).mean().item()

    def robustness_mae(stack: torch.Tensor, indices: torch.Tensor) -> float:
        return (stack[:, indices] - true[indices]).abs().mean().item()

    return {"auroc_within_mode": auroc_within_mode, "robustness_mae": robustness_mae}


def effect_change(metric: Callable[[torch.Tensor, torch.Tensor], float]) -> Callable[[tuple, torch.Tensor], float]:
    """A metric of (changed, original) stacks: the change the condition makes, changed minus original."""

    def change(pair: tuple[torch.Tensor, torch.Tensor], indices: torch.Tensor) -> float:
        return metric(pair[0], indices) - metric(pair[1], indices)

    return change


def stack_intervals(
    metrics: dict[str, Callable], after: object, before: object | None, trials: int, samples: list[torch.Tensor], level: float
) -> dict:
    """Every metric's track interval for after, or for after minus before."""
    paired = None
    if before is not None:
        paired = [before]
    intervals = {}
    for name, metric in metrics.items():
        intervals[name] = seed_metric_interval(metric, [after], trials, samples, level, paired)
    return intervals


def action_intervals(config: dict) -> dict:
    """Per reader group: each setting's swap and repeated-start effects, and the configured differences in swap effect."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache, _ = load_checked_cache(config["predictor_finetune"], "action_scores_file", "comparison_actions", "scores_sha256")
    _, seeds = load_val_scores(config)
    bootstrap = config["readout_matrix"]["bootstrap"]
    resamples = track_resamples(cache["trials"], bootstrap["resamples"], config["random_state"])
    samples = [indices.to(device) for indices in resamples]
    metrics = batched_metrics(cache["true"].to(device), mode_codes(cache["trials"]).to(device))
    changes = {name: effect_change(metric) for name, metric in metrics.items()}
    pairs = config["predictor_finetune"]["comparisons"]
    settings = compared_settings(pairs)
    trials, level = len(cache["trials"]), bootstrap["level"]
    effects, differences = {}, {}
    for group, readers in reader_groups(config).items():
        stacks = {}
        effects[group] = {}
        for setting in settings:
            effects[group][setting] = {}
            for condition in ("swapped", "repeated_start"):
                changed, original = effect_pair(cache, setting, condition, readers, seeds)
                stacks[(setting, condition)] = (changed.to(device), original.to(device))
                effects[group][setting][condition] = stack_intervals(
                    metrics, *stacks[(setting, condition)], trials, samples, level
                )
        differences[group] = {}
        for after, before in pairs:
            swap_after, swap_before = stacks[(after, "swapped")], stacks[(before, "swapped")]
            differences[group][f"{after}_minus_{before}"] = stack_intervals(
                changes, swap_after, swap_before, trials, samples, level
            )
    results = {"seeds": seeds, **bootstrap, "effects": effects, "swap_effect_differences": differences}
    save_results(config["predictor_finetune"]["results_file"], "comparison_actions_bootstrap", results)
    return results
