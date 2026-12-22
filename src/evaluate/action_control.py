"""Task 9A: does the frozen rollout's recovery forecast depend on the actions actually taken?"""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from dataset.torch_dataset import recovery_config
from dataset.trials import check_trial_keys, read_saved_trials
from evaluate.compare import rollout_start
from evaluate.readout_matrix import (
    SOURCES,
    condition_name,
    file_digest,
    head_file,
    map_chunks,
    group_masks,
    margin_score,
    mode_codes,
    paired_interval,
    read_margins,
    seed_auroc_interval,
    track_resamples,
    weights_digest,
    within_group_auroc,
)
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model, world_model_config
from utils import save_results


def rollout_inputs(
    model: ConvJEPA, windows: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per trial: the rollout's start latent [trials, dim] and the actions taken [trials, horizon, action_dim]."""
    batch = {key: value.to(device) for key, value in windows.items()}
    with torch.no_grad():
        context, _, taken, _ = model.split_batch(batch)
        return rollout_start(model, context), taken


def roll_out(
    model: ConvJEPA, start: torch.Tensor, actions: torch.Tensor, size: int, device: torch.device
) -> torch.Tensor:
    """Roll each start latent out with the given actions, size trials at a time: [trials, horizon, dim] on the CPU."""
    rolled = []
    with torch.no_grad():
        for first in range(0, len(start), size):
            chunk = slice(first, first + size)
            rolled.append(model.rollout(start[chunk].to(device), actions[chunk].to(device)).cpu())
    return torch.cat(rolled)


def rollout_matches_cache(
    model: ConvJEPA, inputs: dict[str, torch.Tensor], imagined: torch.Tensor, size: int, device: torch.device
) -> dict:
    """Roll each start out with its own actions, in chunks of size, and compare with the cached imagined embeddings."""
    rolled = roll_out(model, inputs["start"], inputs["actions"], size, device)
    return {"identical": torch.equal(rolled, imagined), "max_abs_diff": (rolled - imagined).abs().max().item()}


def extract_rollout_inputs(config: dict) -> dict:
    """Start latents and actions for every task 8 cached trial, checked by rolling out again; saved with the trials."""
    cache = torch.load(config["readout_matrix"]["embeddings_file"], weights_only=False)
    cfg = recovery_config(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    embed = partial(rollout_inputs, model, device=device)
    inputs, checks = {}, {}
    for split, trials in cache["trials"].items():
        inputs[split] = map_chunks(trials, cfg, ("start", "actions"), embed)
        imagined = cache["embeddings"][split]["imagined"]
        checks[split] = rollout_matches_cache(model, inputs[split], imagined, cfg["readout_matrix"]["chunk_trials"], device)
    path = Path(config["action_control"]["inputs_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"trials": cache["trials"], "inputs": inputs, "checks": checks}
    torch.save(saved, path)
    return saved


def load_heads(config: dict, dim: int) -> dict[int, dict[str, Readout]]:
    """Task 8 heads of action_control.target at readout.input_noise, per seed and source, checked against saved hashes."""
    settings = config["readout_matrix"]
    with Path(settings["results_file"]).open() as results_file:
        matrix = json.load(results_file)["matrix"]
    target = config["action_control"]["target"]
    heads = {}
    for seed in [config["random_state"], *settings["repeat_seeds"]]:
        condition = condition_name(config["readout"]["input_noise"], seed)
        heads[seed] = {}
        for fitted in SOURCES:
            path = head_file(config, target, condition, fitted)
            if file_digest(str(path)) != matrix[condition][target]["heads_sha256"][fitted]:
                raise ValueError(f"{path} does not match the hash saved by task 8")
            head = Readout(dim, config["readout"]["hidden"])
            head.load_state_dict(torch.load(path, map_location="cpu"))
            heads[seed][fitted] = head.eval().requires_grad_(False)
    return heads


def check_identity(config: dict, model: ConvJEPA, trials: dict[str, list[dict]]) -> dict:
    """Whether the world model and trials are the ones task 8 used: file and weight hashes, and the saved trials."""
    settings = config["readout_matrix"]
    with Path(settings["results_file"]).open() as results_file:
        saved = json.load(results_file)["checkpoint"]["extraction"]
    current = read_saved_trials(config, [settings["fit_split"], settings["eval_split"]])
    check_trial_keys(current)
    return {
        "checkpoint_matches": file_digest(world_model_config(config)["conv_jepa_checkpoint"]) == saved["checkpoint_sha256"],
        "weights_match": weights_digest(model) == saved["weights_sha256"],
        "trials_match": current == trials,
    }


def mode_derangement(trials: list[dict], generator: torch.Generator) -> torch.Tensor:
    """A permutation sending each trial to another trial of the same collection mode, never to itself.

    Each mode is shuffled and redrawn until no trial lands on itself, so every such permutation is equally likely.
    """
    permutation = torch.arange(len(trials))
    for mode in sorted({trial["run"] for trial in trials}):
        members = torch.tensor([index for index, trial in enumerate(trials) if trial["run"] == mode])
        if len(members) < 2:
            raise ValueError(f"mode {mode} has {len(members)} trial; actions cannot be swapped within it")
        shuffled = members[torch.randperm(len(members), generator=generator)]
        while (shuffled == members).any():
            shuffled = members[torch.randperm(len(members), generator=generator)]
        permutation[members] = shuffled
    return permutation


def head_scores(
    heads: dict[int, dict[str, Readout]], embeddings: torch.Tensor, config: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Predicted robustness [seeds, trials] of each fitted source's heads reading embeddings [trials, horizon, dim]."""
    target = config["action_control"]["target"]
    scores = {}
    for fitted in SOURCES:
        per_seed = [margin_score(read_margins(heads[seed][fitted], embeddings, target, config, device), config) for seed in heads]
        scores[fitted] = torch.stack(per_seed)
    return scores


def pair_distance(first: torch.Tensor, second: torch.Tensor) -> list[float]:
    """Mean distance between paired latents [trials, horizon, dim], per horizon step."""
    return (first - second).norm(dim=-1).mean(dim=0).tolist()


def latent_shift(original: torch.Tensor, swapped: torch.Tensor, permutation: torch.Tensor) -> dict[str, list[float]]:
    """Per horizon step, mean distance: swapped to own rollout, swapped to donor's rollout, own to donor's rollout."""
    donor = original[permutation]
    return {
        "swapped_to_own": pair_distance(swapped, original),
        "swapped_to_donor": pair_distance(swapped, donor),
        "own_to_donor": pair_distance(donor, original),
    }


def action_conditions(
    config: dict, model: ConvJEPA, inputs: dict[str, torch.Tensor], score: Callable[[torch.Tensor], dict],
    trials: list[dict], device: torch.device,
) -> dict:
    """Scores under the original actions, action_control.permutations within-mode swaps and the repeated start.

    score maps rolled-out embeddings [trials, horizon, dim] to the readers' predicted robustness.
    """
    size = config["readout_matrix"]["chunk_trials"]
    original = roll_out(model, inputs["start"], inputs["actions"], size, device)
    generator = torch.Generator().manual_seed(config["random_state"])
    swapped_scores, shifts, permutations = [], [], []
    for _ in range(config["action_control"]["permutations"]):
        permutation = mode_derangement(trials, generator)
        swapped = roll_out(model, inputs["start"], inputs["actions"][permutation], size, device)
        swapped_scores.append(score(swapped))
        shifts.append(latent_shift(original, swapped, permutation))
        permutations.append(permutation)
    repeated = inputs["start"][:, None].expand(-1, original.shape[1], -1)  # the start latent at every future step
    return {
        "original": score(original),
        "swapped": swapped_scores,
        "repeated_start": score(repeated),
        "latent_shift": shifts,
        "permutations": permutations,
    }


def score_shift(original: torch.Tensor, condition: torch.Tensor, masks: dict[str, torch.Tensor]) -> dict:
    """Mean signed and absolute change of predicted scores, condition minus original, overall and by mode.

    original is [seeds, trials]; condition is [swaps, seeds, trials] or [seeds, trials]; means run over all but trials.
    """
    change = (condition - original).reshape(-1, original.shape[-1])

    def summary(mask: torch.Tensor) -> dict:
        return {"mean_change": change[:, mask].mean().item(), "mean_abs_change": change[:, mask].abs().mean().item()}

    return {"all": summary(torch.ones(original.shape[-1], dtype=torch.bool)), "by_mode": {mode: summary(mask) for mode, mask in masks.items()}}


def error_shift(
    true: torch.Tensor, original: torch.Tensor, condition: torch.Tensor, masks: dict[str, torch.Tensor],
    samples: list[torch.Tensor] | None, level: float,
) -> dict:
    """Paired change in robustness error against the original outcomes, condition minus original, per trial averaged."""
    per_trial = ((condition - true).abs() - (original - true).abs()).reshape(-1, true.shape[0]).mean(dim=0)
    interval = paired_interval(lambda indices: per_trial[indices].mean().item(), len(true), samples, level)
    return {"all": interval, "by_mode": {mode: per_trial[mask].mean().item() for mode, mask in masks.items()}}


def ranking_shift(
    settled: torch.Tensor, original: torch.Tensor, condition: torch.Tensor, modes: torch.Tensor,
    masks: dict[str, torch.Tensor], samples: list[torch.Tensor] | None, level: float,
) -> dict:
    """Within-mode AUROC against the original outcomes: original, condition, and their paired difference."""
    seeds = original.shape[0]
    after = list(condition.reshape(-1, original.shape[-1]))  # seed varies fastest
    before = [original[index % seeds] for index in range(len(after))]
    by_mode = {}
    for mode, mask in masks.items():
        values = [within_group_auroc(settled[mask], scores[mask], modes[mask]) for scores in after]
        by_mode[mode] = sum(values) / len(values)
    return {
        "original": seed_auroc_interval(settled, list(original), modes, samples, level),
        "condition": sum(within_group_auroc(settled, scores, modes) for scores in after) / len(after),
        "condition_minus_original": seed_auroc_interval(settled, after, modes, samples, level, before=before),
        "condition_by_mode": by_mode,
    }


def latent_summary(shifts: list[dict], recorded: torch.Tensor, permutations: list[torch.Tensor]) -> dict[str, list[float]]:
    """Per horizon step, distances averaged over swaps, and the recorded embeddings' own-to-donor distance as a control."""
    summary = {}
    for key in shifts[0]:
        per_swap = torch.tensor([shift[key] for shift in shifts])  # [swaps, horizon]
        summary[key] = per_swap.mean(dim=0).tolist()
    control = [(recorded[permutation] - recorded).norm(dim=-1).mean(dim=0) for permutation in permutations]
    summary["recorded_own_to_donor"] = torch.stack(control).mean(dim=0).tolist()
    return summary


def swap_convergence(original: torch.Tensor, swaps: torch.Tensor) -> list[float]:
    """Mean absolute score change over the first k swaps, for k = 1 .. swaps, to show whether the number is enough."""
    per_swap = (swaps - original).abs().mean(dim=(1, 2))
    return (per_swap.cumsum(dim=0) / torch.arange(1, len(per_swap) + 1)).tolist()


def summarize_split(
    config: dict, outputs: dict, embedded: dict[str, torch.Tensor], trials: list[dict], samples: list[torch.Tensor] | None
) -> dict:
    """Per fitted source and condition: score, error and ranking shifts; swap convergence; latent distances."""
    true = margin_score(config["task"]["center"] - embedded["offset"].abs(), config)
    modes = mode_codes(trials)
    masks, level = group_masks(trials, "run"), config["readout_matrix"]["bootstrap"]["level"]
    summary = {"latent": latent_summary(outputs["latent_shift"], embedded["recorded"], outputs["permutations"])}
    for fitted in SOURCES:
        original = outputs["original"][fitted]
        swaps = torch.stack([swap[fitted] for swap in outputs["swapped"]])
        part = {"swap_convergence": swap_convergence(original, swaps)}
        for name, condition in (("swapped", swaps), ("repeated_start", outputs["repeated_start"][fitted])):
            part[name] = {
                "score_shift": score_shift(original, condition, masks),
                "error_shift": error_shift(true, original, condition, masks, samples, level),
                "ranking": ranking_shift(true >= 0, original, condition, modes, masks, samples, level),
            }
        summary[f"fit_{fitted}"] = part
    return summary


def run_action_control(config: dict) -> dict:
    """Task 9A action control on the fit split (point estimates), then the eval split (track intervals); saved."""
    settings, results_file = config["readout_matrix"], config["action_control"]["results_file"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    saved = torch.load(config["action_control"]["inputs_file"], weights_only=False)
    identity = check_identity(config, model, saved["trials"])
    if not all(identity.values()):
        raise ValueError(f"Not the world model or trials task 8 used: {identity}")
    save_results(results_file, "checks", {"identity": identity, "rollout_matches_cache": saved["checks"]})
    cache = torch.load(settings["embeddings_file"], weights_only=False)
    heads = load_heads(config, model.dim)
    results = {}
    for split in (settings["fit_split"], settings["eval_split"]):
        trials = saved["trials"][split]
        samples = None
        if split == settings["eval_split"]:
            samples = track_resamples(trials, settings["bootstrap"]["resamples"], config["random_state"])
        score = partial(head_scores, heads, config=config, device=torch.device("cpu"))
        outputs = action_conditions(config, model, saved["inputs"][split], score, trials, device)
        results[split] = summarize_split(config, outputs, cache["embeddings"][split], trials, samples)
        save_results(results_file, split, results[split])
    return results
