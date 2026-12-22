"""Task 9B: paired, track-resampled comparison of fine-tuned predictors on val, from the cached per-trial scores."""

import json
from pathlib import Path

import torch

from evaluate.action_control import load_heads
from evaluate.finetune_eval import evaluate_snapshot
from evaluate.readout_matrix import (
    file_digest,
    margin_score,
    mode_codes,
    seed_auroc_interval,
    seed_metric_interval,
    track_resamples,
)
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model
from trainers.predictor_finetune import (
    dynamics_state,
    fresh_readout,
    load_comparison_state,
    save_new_state,
    trial_tensors,
)
from utils import save_results

BASELINE = "task4"  # the unmodified task 4 predictor: one predictor, no seeds


def predictor_name(setting: str, seed: int | None) -> str:
    """The key of one predictor in the scores cache: the setting and seed, or the baseline alone."""
    if setting == BASELINE:
        return setting
    return f"{setting}_seed{seed}"


def reader_groups(config: dict) -> dict[str, list[str]]:
    """Readers compared separately: task 8 recorded heads never trained against, the training head, and each fresh head."""
    return {
        "independent": [f"recorded_seed{seed}" for seed in config["readout_matrix"]["repeat_seeds"]],
        "training": [f"recorded_seed{config['random_state']}"],
        "fresh": ["fresh"],
    }


def setting_scores(
    scores: dict[str, dict[str, torch.Tensor]], setting: str, readers: list[str], seeds: list[int]
) -> list[torch.Tensor]:
    """Per-trial scores of one setting for every seed and reader, seed by seed."""
    chosen = []
    for seed in seeds:
        for reader in readers:
            chosen.append(scores[predictor_name(setting, seed)][reader])
    return chosen


def paired_scores(
    scores: dict[str, dict[str, torch.Tensor]], after: str, before: str, readers: list[str], seeds: list[int]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-trial scores of two settings, paired by seed and reader."""
    return setting_scores(scores, after, readers, seeds), setting_scores(scores, before, readers, seeds)


def compare_pair(
    true: torch.Tensor, modes: torch.Tensor, after: list[torch.Tensor], before: list[torch.Tensor] | None,
    samples: list[torch.Tensor] | None, level: float,
) -> dict:
    """Within-mode AUROC and robustness MAE of after, or of after minus before, with track intervals."""
    settled = true >= 0

    def mae(scores: torch.Tensor, indices: torch.Tensor) -> float:
        return (scores[indices] - true[indices]).abs().mean().item()

    return {
        "auroc_within_mode": seed_auroc_interval(settled, after, modes, samples, level, before=before),
        "robustness_mae": seed_metric_interval(mae, after, len(true), samples, level, before),
    }


def load_checked_cache(settings: dict, file_key: str, section: str, hash_key: str) -> tuple[dict, dict]:
    """The cache at settings[file_key] and its saved section, refused if the file's hash differs from section[hash_key]."""
    with Path(settings["results_file"]).open() as results_file:
        saved = json.load(results_file)[section]
    if file_digest(settings[file_key]) != saved[hash_key]:
        raise ValueError(f"{settings[file_key]} does not match the hash saved in {section}")
    return torch.load(settings[file_key], weights_only=False), saved


def load_val_scores(config: dict) -> tuple[dict, list[int]]:
    """The val scores cache, refused if its hash differs from comparison_val, and the seeds evaluated there."""
    cache, evaluated = load_checked_cache(config["predictor_finetune"], "val_scores_file", "comparison_val", "scores_sha256")
    seeds = list(dict.fromkeys(entry["seed"] for entry in evaluated["predictors"] if entry["seed"] is not None))
    return cache, seeds


def compared_settings(pairs: list[list[str]]) -> list[str]:
    """Every setting named in the comparison pairs, once each, in order of first appearance."""
    settings = []
    for pair in pairs:
        for setting in pair:
            if setting not in settings:
                settings.append(setting)
    return settings


def compare_conditions(config: dict) -> dict:
    """Each setting's level and each configured difference, per reader group, over one shared set of track resamples."""
    cache, seeds = load_val_scores(config)
    bootstrap = config["readout_matrix"]["bootstrap"]
    samples = track_resamples(cache["trials"], bootstrap["resamples"], config["random_state"])
    modes = mode_codes(cache["trials"])
    pairs = config["predictor_finetune"]["comparisons"]
    settings = compared_settings(pairs)
    levels, differences = {}, {}
    for group, readers in reader_groups(config).items():
        levels[group] = {}
        for setting in settings:
            scores = setting_scores(cache["scores"], setting, readers, seeds)
            levels[group][setting] = compare_pair(cache["true"], modes, scores, None, samples, bootstrap["level"])
        differences[group] = {}
        for after, before in pairs:
            first, second = paired_scores(cache["scores"], after, before, readers, seeds)
            name = f"{after}_minus_{before}"
            differences[group][name] = compare_pair(cache["true"], modes, first, second, samples, bootstrap["level"])
    primary = f"{pairs[0][0]}_minus_{pairs[0][1]}"
    results = {"primary": primary, "seeds": seeds, **bootstrap, "levels": levels, "differences": differences}
    save_results(config["predictor_finetune"]["results_file"], "comparison_bootstrap", results)
    return results


def comparison_predictors(config: dict, model: ConvJEPA) -> list[tuple[str, int | None, dict]]:
    """The unmodified task 4 predictor, then every comparison run's saved state, each checked against its hash."""
    with Path(config["predictor_finetune"]["results_file"]).open() as results_file:
        records = json.load(results_file)["comparison_training"]["runs"]
    predictors = [(BASELINE, None, dynamics_state(model))]
    for record in records:
        predictors.append((record["setting"], record["seed"], load_comparison_state(record)))
    return predictors


def recorded_readers(config: dict, dim: int, device: torch.device) -> dict[str, Readout]:
    """Task 8's hash-checked heads fitted on recorded latents, named recorded_seed<seed>."""
    recorded = {}
    for name, reader in task8_readers(config, dim, device).items():
        if name.startswith("recorded_"):
            recorded[name] = reader
    return recorded


def fresh_hashes(config: dict) -> dict[str, str]:
    """The hash saved for every predictor's fresh readout in comparison_val, by predictor name."""
    with Path(config["predictor_finetune"]["results_file"]).open() as results_file:
        evaluated = json.load(results_file)["comparison_val"]["predictors"]
    return {predictor_name(entry["setting"], entry["seed"]): entry["fresh_sha256"] for entry in evaluated}

def load_fresh_readout(config: dict, name: str, sha256: str, dim: int, device: torch.device) -> Readout:
    """One predictor's saved fresh readout, refused if the file's hash differs from the one saved at evaluation."""
    path = fresh_file(config, name)
    if file_digest(str(path)) != sha256:
        raise ValueError(f"{path} does not match the hash saved in comparison_val")
    reader = Readout(dim, config["readout"]["hidden"])
    reader.load_state_dict(torch.load(path, map_location="cpu"))
    return reader.to(device).requires_grad_(False)

def task8_readers(config: dict, dim: int, device: torch.device) -> dict[str, Readout]:
    """Task 8's hash-checked margin heads at readout.input_noise, named by fitted source and seed."""
    readers = {}
    for seed, heads in load_heads(config, dim).items():
        for fitted, head in heads.items():
            readers[f"{fitted}_seed{seed}"] = head.to(device)
    return readers


def fresh_file(config: dict, name: str) -> Path:
    """Where the fresh readout fitted on one predictor's train rollouts is saved."""
    return Path(config["predictor_finetune"]["comparison_dir"]) / f"fresh_readout_{name}.pt"


def evaluate_predictor(
    config: dict, model: ConvJEPA, state: dict, name: str, train: dict[str, torch.Tensor], val: dict[str, torch.Tensor],
    val_trials: list[dict], readers: dict[str, Readout], device: torch.device,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Fit and save a predictor's fresh readout on train rollouts, then evaluate it on val with every reader."""
    fresh = fresh_readout(config, model, state, train, device)
    fresh_sha256 = save_new_state(fresh.state_dict(), fresh_file(config, name))
    result, scores = evaluate_snapshot(config, model, state, {**readers, "fresh": fresh}, val, val_trials, device)
    return {"fresh_sha256": fresh_sha256, **result}, scores


def evaluate_comparison(config: dict) -> dict:
    """The task 4 predictor and every comparison run on val: metrics saved to the results, per-trial scores to a cache."""
    settings = config["predictor_finetune"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, _ = trial_tensors(config, config["readout_matrix"]["fit_split"])
    val, val_trials = trial_tensors(config, config["readout_matrix"]["eval_split"])
    readers = task8_readers(config, train["start"].shape[-1], device)
    model = load_world_model(config).to(device)
    evaluated, scores = [], {}
    for setting, seed, state in comparison_predictors(config, model):
        name = predictor_name(setting, seed)
        result, scores[name] = evaluate_predictor(config, model, state, name, train, val, val_trials, readers, device)
        evaluated.append({"setting": setting, "seed": seed, **result})
    true_score = margin_score(config["task"]["center"] - val["offset"].abs(), config)
    cache_sha256 = save_new_state({"trials": val_trials, "true": true_score, "scores": scores}, Path(settings["val_scores_file"]))
    results = {
        "trials": len(val_trials),
        "training_reader": f"recorded_seed{config['random_state']}",
        "scores_sha256": cache_sha256,
        "predictors": evaluated,
    }
    save_results(settings["results_file"], "comparison_val", results)
    return results
