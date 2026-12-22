"""Task 8: read recovery from frozen recorded or imagined embeddings with per-step readouts."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch

from dataset.torch_dataset import read_split, recovery_config
from dataset.trials import check_against_split, check_trial_keys, load_trial_windows, read_saved_trials
from evaluate.compare import embed_trials, trial_records
from models.readout import Readout
from stl.score import reach_hold_score
from trainers.conv_jepa import ConvJEPA, load_world_model, world_model_config
from trainers.readout import fit_readout, load_readout
from utils import save_results

SOURCES = ("recorded", "imagined")  # the two kinds of embedding a head is fitted on and read from
PRIMARY = "imagined_eval_fit_imagined_minus_fit_recorded"  # imagined eval embeddings fixed, where the head was fitted changes
CELL_METRICS = ("robustness_mae", "balanced_accuracy", "predicted_settled", "missed_recoveries", "false_successes")
CHANGE_METRICS = ("robustness_mae", "balanced_accuracy")


def map_chunks(
    trials: list[dict], config: dict, names: tuple[str, ...], embed: Callable[[dict], tuple]
) -> dict[str, torch.Tensor]:
    """Apply embed to the windows of readout_matrix.chunk_trials trials at a time; name its outputs, join them on the CPU.

    config is the recovery config; embed must return exactly one tensor per name.
    """
    parts = {name: [] for name in names}
    size = config["readout_matrix"]["chunk_trials"]
    for start in range(0, len(trials), size):
        outputs = embed(load_trial_windows(trials[start : start + size], config))
        if len(outputs) != len(names):
            raise ValueError(f"embed returned {len(outputs)} tensors for names {names}")
        for name, value in zip(names, outputs):
            parts[name].append(value.cpu())
    return {name: torch.cat(values) for name, values in parts.items()}


def embed_split(
    model: ConvJEPA, trials: list[dict], config: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Recorded and imagined embeddings [trials, horizon, dim] and true e_y [trials, horizon], on the CPU."""
    return map_chunks(trials, config, ("recorded", "imagined", "offset"), lambda windows: embed_trials(model, windows, device))


def rollout_ignores_future(model: ConvJEPA, windows: dict[str, torch.Tensor], device: torch.device) -> bool:
    """True if the imagined embeddings stay identical when the future frames and all states are zeroed."""
    blanked = {**windows, "images": windows["images"].clone(), "states": torch.zeros_like(windows["states"])}
    blanked["images"][:, model.ctx :] = 0.0
    _, imagined, _ = embed_trials(model, windows, device)
    _, imagined_blanked, _ = embed_trials(model, blanked, device)
    return torch.equal(imagined, imagined_blanked)


def weights_digest(model: torch.nn.Module) -> str:
    """SHA-256 over every parameter and buffer, to show that a frozen module did not change."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_digest(path: str) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_embeddings(config: dict, trials: dict[str, list[dict]]) -> dict:
    """Embed every trial of each split with the frozen task 4 model; save and return embeddings, trials and checks."""
    cfg = recovery_config(config)
    checkpoint = world_model_config(config)["conv_jepa_checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    before = weights_digest(model)
    first = next(iter(trials.values()))[: cfg["readout_matrix"]["chunk_trials"]]
    ignores_future = rollout_ignores_future(model, load_trial_windows(first, cfg), device)
    embedded = {name: embed_split(model, part, cfg, device) for name, part in trials.items()}
    checks = {
        "checkpoint": checkpoint,
        "checkpoint_sha256": file_digest(checkpoint),
        "weights_sha256": before,
        "weights_unchanged": weights_digest(model) == before,
        "eval_mode": not any(module.training for module in model.modules()),
        "no_gradients": not any(parameter.requires_grad for parameter in model.parameters()),
        "rollout_ignores_future": ignores_future,
    }
    path = Path(config["readout_matrix"]["embeddings_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {"trials": trials, "embeddings": embedded, "checks": checks}
    torch.save(cache, path)
    return cache


def margin_score(margin: torch.Tensor, config: dict) -> torch.Tensor:
    """Reach-and-hold robustness of margin traces [trials, horizon]: readout_matrix.deadline, hold task.stay."""
    return reach_hold_score(margin, config["readout_matrix"]["deadline"], config["task"]["stay"])


def verdict_counts(true: torch.Tensor, predicted: torch.Tensor) -> dict:
    """Settled (score >= 0) verdicts of predicted scores against true scores, and the balanced accuracy."""
    settled, called = true >= 0, predicted >= 0
    hit_rate = (called & settled).sum() / settled.sum()
    reject_rate = (~called & ~settled).sum() / (~settled).sum()
    return {
        "trials": len(true),
        "true_settled": int(settled.sum()),
        "predicted_settled": int(called.sum()),
        "missed_recoveries": int((settled & ~called).sum()),
        "false_successes": int((~settled & called).sum()),
        "balanced_accuracy": ((hit_rate + reject_rate) / 2).item(),
    }


def saved_task6_scores(config: dict, trials: list[dict], split: str) -> dict[str, torch.Tensor]:
    """Scores A, B and C saved by task 6 for split, in the order of trials, matched by (run, seed, exit_step)."""
    with Path(config["compare"]["trials_file"]).open() as rows_file:
        rows = json.load(rows_file)[split]
    by_key = {(row["run"], row["seed"], row["exit_step"]): row for row in rows}
    ordered = [by_key[(trial["run"], trial["seed"], trial["exit_step"])] for trial in trials]
    scores = {}
    for name in ("score_a", "score_b", "score_c"):
        scores[name] = torch.tensor([row[name] for row in ordered])
    return scores


def historical_baseline(config: dict, cache: dict) -> dict:
    """The unchanged task 5 readout on the cached eval embeddings, checked trial by trial against task 6."""
    split = config["readout_matrix"]["eval_split"]
    embedded, center = cache["embeddings"][split], config["task"]["center"]
    readout = load_readout(config, embedded["recorded"].shape[-1])
    scores = {"score_a": margin_score(center - embedded["offset"].abs(), config)}
    with torch.no_grad():
        for name, source in (("score_b", "recorded"), ("score_c", "imagined")):
            offset = readout(embedded[source].flatten(0, 1)).view(embedded[source].shape[:2])
            scores[name] = margin_score(center - offset.abs(), config)
    saved = saved_task6_scores(config, cache["trials"][split], split)
    agreement = {
        name: {
            "max_abs_diff": (scores[name] - saved[name]).abs().max().item(),
            "verdict_flips": int(((scores[name] >= 0) != (saved[name] >= 0)).sum()),
        }
        for name in scores
    }
    verdicts = {source: verdict_counts(scores["score_a"], scores[name]) for name, source in (("score_b", "recorded"), ("score_c", "imagined"))}
    return {"agreement_with_task6": agreement, "verdicts": verdicts}


def head_target(offset: torch.Tensor, target: str, config: dict) -> torch.Tensor:
    """What a head is fitted to: the offset capped at readout.target_clip, or the margin of that capped offset."""
    clip = config["readout"]["target_clip"]
    capped = offset.clamp(-clip, clip)
    if target == "offset":
        return capped
    if target == "margin":
        return config["task"]["center"] - capped.abs()
    raise ValueError(f"Unknown readout target: {target}")


def head_margin(output: torch.Tensor, target: str, config: dict) -> torch.Tensor:
    """The margin a head's output stands for: center - |output| for an offset head, the output for a margin head."""
    if target == "offset":
        return config["task"]["center"] - output.abs()
    if target == "margin":
        return output
    raise ValueError(f"Unknown readout target: {target}")


def fit_heads(config: dict, train: dict[str, torch.Tensor], target: str, device: torch.device) -> dict[str, Readout]:
    """One head per embedding source, on the same train trial-steps, labels, seed, noise and batch order."""
    labels = head_target(train["offset"], target, config).flatten()
    return {source: fit_readout(config, train[source].flatten(0, 1), labels, device) for source in SOURCES}


def read_margins(
    head: Readout, embeddings: torch.Tensor, target: str, config: dict, device: torch.device
) -> torch.Tensor:
    """Margins [trials, horizon] that a head reads from embeddings [trials, horizon, dim], on the CPU."""
    with torch.no_grad():
        output = head(embeddings.flatten(0, 1).to(device)).view(embeddings.shape[:2]).cpu()
    return head_margin(output, target, config)

def constant_margins(train_offset: torch.Tensor, eval_offset: torch.Tensor, target: str, config: dict) -> torch.Tensor:
    """Margins [trials, horizon] of a head that always outputs the train mean of its target."""
    mean = head_target(train_offset, target, config).mean().item()
    return head_margin(torch.full_like(eval_offset, mean), target, config)


def mode_codes(trials: list[dict]) -> torch.Tensor:
    """An integer per trial for its collection mode (run), for comparisons within a mode."""
    runs = sorted({trial["run"] for trial in trials})
    return torch.tensor([runs.index(trial["run"]) for trial in trials])


def group_masks(trials: list[dict], field: str) -> dict[str, torch.Tensor]:
    """A boolean mask over trials for each value of field, such as run or outcome."""
    values = sorted({trial[field] for trial in trials})
    masks = {}
    for value in values:
        masks[value] = torch.tensor([trial[field] == value for trial in trials])
    return masks


def score_metrics(true_score: torch.Tensor, predicted_score: torch.Tensor) -> dict:
    """Mean absolute robustness error and the settled verdicts."""
    return {"robustness_mae": (predicted_score - true_score).abs().mean().item(), **verdict_counts(true_score, predicted_score)}


def margin_errors(
    true_margin: torch.Tensor, capped_margin: torch.Tensor, predicted: torch.Tensor, outcomes: dict[str, torch.Tensor]
) -> dict:
    """Mean absolute margin error by horizon step and by outcome, against raw and against capped true margins."""
    raw, capped = (predicted - true_margin).abs(), (predicted - capped_margin).abs()
    return {
        "raw_by_horizon": raw.mean(dim=0).tolist(),
        "capped_by_horizon": capped.mean(dim=0).tolist(),
        "raw_by_outcome": {name: raw[mask].mean().item() for name, mask in outcomes.items()},
        "capped_by_outcome": {name: capped[mask].mean().item() for name, mask in outcomes.items()},
    }


def evaluate_cell(
    offset: torch.Tensor, predicted: torch.Tensor, trials: list[dict], config: dict
) -> tuple[dict, torch.Tensor]:
    """Metrics of predicted margins [trials, horizon] against the true offsets, and the predicted score per trial.

    The true score comes from the uncapped margin center - |offset|; capped margin errors are reported apart.
    """
    true_margin = config["task"]["center"] - offset.abs()
    true_score, predicted_score = margin_score(true_margin, config), margin_score(predicted, config)
    outcomes = group_masks(trials, "outcome")
    by_outcome = {
        name: {
            "trials": int(mask.sum()),
            "robustness_mae": (predicted_score[mask] - true_score[mask]).abs().mean().item(),
            "predicted_settled": int((predicted_score[mask] >= 0).sum()),
        }
        for name, mask in outcomes.items()
    }
    metrics = {
        **score_metrics(true_score, predicted_score),
        "by_run": {run: score_metrics(true_score[mask], predicted_score[mask]) for run, mask in group_masks(trials, "run").items()},
        "by_outcome": by_outcome,
        "margin_error": margin_errors(true_margin, head_target(offset, "margin", config), predicted, outcomes),
    }
    return metrics, predicted_score

def track_resamples(trials: list[dict], resamples: int, seed: int) -> list[torch.Tensor]:
    """Trial indices of each resample: per run, draw as many of its tracks with replacement, keep all their trials."""
    by_track = defaultdict(list)
    for index, trial in enumerate(trials):
        by_track[(trial["run"], trial["seed"])].append(index)
    tracks_by_run = defaultdict(list)
    for track in by_track:
        tracks_by_run[track[0]].append(track)
    generator = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(resamples):
        chosen = []
        for run in sorted(tracks_by_run):
            tracks = tracks_by_run[run]
            for pick in torch.randint(len(tracks), (len(tracks),), generator=generator).tolist():
                chosen += by_track[tracks[pick]]
        samples.append(torch.tensor(chosen))
    return samples


def paired_interval(
    statistic: Callable[[torch.Tensor], float], trials: int, samples: list[torch.Tensor] | None, level: float
) -> dict:
    """statistic on all trials, and its percentile interval over the same track resamples for every method.

    With samples None only the estimate is returned, for splits too large to resample.
    """
    estimate = statistic(torch.arange(trials))
    if samples is None:
        return {"estimate": estimate}
    resampled = torch.tensor([statistic(indices) for indices in samples], dtype=torch.float64)
    tail = (1.0 - level) / 2.0
    low, high = torch.quantile(resampled, torch.tensor([tail, 1.0 - tail], dtype=torch.float64)).tolist()
    return {"estimate": estimate, "low": low, "high": high}


def run_config(config: dict, seed: int, noise: float) -> dict:
    """config with this run's seed and readout input noise; everything else unchanged."""
    return {**config, "random_state": seed, "readout": {**config["readout"], "input_noise": noise}}


def head_file(config: dict, target: str, condition: str, fitted: str) -> Path:
    """Where the head of one target, condition and embedding source is saved."""
    return Path(config["readout_matrix"]["heads_dir"]) / f"{target}_{condition}_{fitted}.pt"


def save_head(head: Readout, path: Path) -> str:
    """Save a fitted head's weights and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), path)
    return file_digest(str(path))


def head_change(
    true: torch.Tensor, before: torch.Tensor, after: torch.Tensor, samples: list[torch.Tensor], level: float
) -> dict:
    """Paired change from the scores before to the scores after: robustness MAE and balanced accuracy."""

    def mae_change(indices: torch.Tensor) -> float:
        return ((after[indices] - true[indices]).abs().mean() - (before[indices] - true[indices]).abs().mean()).item()

    def accuracy_change(indices: torch.Tensor) -> float:
        after_counts, before_counts = verdict_counts(true[indices], after[indices]), verdict_counts(true[indices], before[indices])
        return after_counts["balanced_accuracy"] - before_counts["balanced_accuracy"]

    return {
        "robustness_mae": paired_interval(mae_change, len(true), samples, level),
        "balanced_accuracy": paired_interval(accuracy_change, len(true), samples, level),
    }


def score_heads(
    config: dict, cache: dict, heads: dict[str, Readout], target: str, device: torch.device
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Metrics and per-trial scores of each head on each eval source, and of the constant baseline."""
    settings = config["readout_matrix"]
    train, evaluated = cache["embeddings"][settings["fit_split"]], cache["embeddings"][settings["eval_split"]]
    trials = cache["trials"][settings["eval_split"]]
    cells, scores = {}, {}
    for fitted, head in heads.items():
        for source in SOURCES:
            name = f"fit_{fitted}_eval_{source}"
            margins = read_margins(head, evaluated[source], target, config, device)
            cells[name], scores[name] = evaluate_cell(evaluated["offset"], margins, trials, config)
    constant = constant_margins(train["offset"], evaluated["offset"], target, config)
    cells["constant"], scores["constant"] = evaluate_cell(evaluated["offset"], constant, trials, config)
    return cells, scores


def evaluate_condition(
    config: dict, cache: dict, target: str, samples: list[torch.Tensor], name: str, device: torch.device
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Fit both heads for one target and run config; the primary comparison holds imagined eval embeddings fixed."""
    settings = config["readout_matrix"]
    heads = fit_heads(config, cache["embeddings"][settings["fit_split"]], target, device)
    cells, scores = score_heads(config, cache, heads, target, device)
    offset = cache["embeddings"][settings["eval_split"]]["offset"]
    scores["true"] = margin_score(config["task"]["center"] - offset.abs(), config)
    primary = head_change(
        scores["true"], scores["fit_recorded_eval_imagined"], scores["fit_imagined_eval_imagined"],
        samples, settings["bootstrap"]["level"],
    )
    heads_sha256 = {fitted: save_head(head, head_file(config, target, name, fitted)) for fitted, head in heads.items()}
    return {"cells": cells, PRIMARY: primary, "heads_sha256": heads_sha256}, scores

def check_readout_inputs(config: dict) -> dict:
    """Task 8 first checkpoint: check the trials, embed them with the frozen model, reproduce task 6; save it all."""
    settings = config["readout_matrix"]
    trials = read_saved_trials(config, [settings["fit_split"], settings["eval_split"]])
    check_trial_keys(trials)
    check_against_split(trials, read_split(config["recovery_data"]["split_file"]), config["task"])
    cache = extract_embeddings(config, trials)
    results = {
        "trials": {name: len(part) for name, part in trials.items()},
        "extraction": cache["checks"],
        "readout_checkpoint": config["readout"]["checkpoint"],
        "readout_checkpoint_sha256": file_digest(config["readout"]["checkpoint"]),
        "historical_baseline": historical_baseline(config, cache),
    }
    save_results(settings["results_file"], "checkpoint", results)
    return results


def condition_name(noise: float, seed: int) -> str:
    """The key of one run in the results: noise level and seed."""
    return f"noise{noise}_seed{seed}"


def conditions(config: dict) -> list[tuple[str, dict]]:
    """Name and run config of every (noise, seed): readout.input_noise then ablation_noise, random_state then repeat_seeds."""
    settings = config["readout_matrix"]
    runs = []
    for noise in (config["readout"]["input_noise"], settings["ablation_noise"]):
        for seed in [config["random_state"], *settings["repeat_seeds"]]:
            runs.append((condition_name(noise, seed), run_config(config, seed, noise)))
    return runs


def target_change(scores: dict[str, dict], targets: list[str], samples: list[torch.Tensor], level: float) -> dict:
    """Paired change from the first target to the second, cell by cell, on the same resamples."""
    first, second = scores[targets[0]], scores[targets[1]]
    cells = [name for name in first if name.startswith("fit_")]
    return {name: head_change(first["true"], first[name], second[name], samples, level) for name in cells}


def fit_readout_matrix(config: dict) -> None:
    """Task 8: per condition and target, fit both heads on train, score them on val, save results and trial rows."""
    settings = config["readout_matrix"]
    cache = torch.load(settings["embeddings_file"], weights_only=False)
    trials = cache["trials"][settings["eval_split"]]
    samples = track_resamples(trials, settings["bootstrap"]["resamples"], config["random_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_results(settings["results_file"], "matrix_settings", {"readout": config["readout"], "readout_matrix": settings})
    for name, run in conditions(config):
        results, scores = {}, {}
        for target in settings["targets"]:
            results[target], scores[target] = evaluate_condition(run, cache, target, samples, name, device)
            save_results(settings["trials_file"], f"{name}/{target}", trial_records(trials, scores[target]))
        level = settings["bootstrap"]["level"]
        results[f"{settings['targets'][1]}_minus_{settings['targets'][0]}"] = target_change(scores, settings["targets"], samples, level)
        save_results(settings["results_file"], f"matrix/{name}", results)


def spread(values: list[float]) -> dict:
    """Mean, standard deviation, minimum and maximum over seeds, with the per-seed values."""
    seeds = torch.tensor(values, dtype=torch.float64)
    return {"mean": seeds.mean().item(), "std": seeds.std().item(), "min": seeds.min().item(), "max": seeds.max().item(), "per_seed": values}


def interval_tally(intervals: list[dict]) -> dict:
    """Per-seed paired intervals; how many estimates are below zero, and how many intervals exclude zero on each side."""
    return {
        "per_seed": intervals,
        "estimates_below_zero": sum(interval["estimate"] < 0 for interval in intervals),
        "intervals_below_zero": sum(interval["high"] < 0 for interval in intervals),
        "intervals_above_zero": sum(interval["low"] > 0 for interval in intervals),
    }


def metric_summaries(entries: list[dict], metrics: tuple[str, ...], summarize: Callable[[list], dict]) -> dict:
    """Per metric: summarize applied to that metric's value in every entry, one entry per seed."""
    summaries = {}
    for metric in metrics:
        summaries[metric] = summarize([entry[metric] for entry in entries])
    return summaries


def target_seed_summary(runs: list[dict], target: str) -> dict:
    """One target over seeds: every cell metric's spread, and the tally of the primary change."""
    cells = {}
    for cell in runs[0][target]["cells"]:
        cells[cell] = metric_summaries([run[target]["cells"][cell] for run in runs], CELL_METRICS, spread)
    primary = metric_summaries([run[target][PRIMARY] for run in runs], CHANGE_METRICS, interval_tally)
    return {"cells": cells, PRIMARY: primary}


def seed_summary(matrix: dict, config: dict) -> dict:
    """Per noise level: each target over seeds, and the tally of the change between targets, cell by cell."""
    settings = config["readout_matrix"]
    change = f"{settings['targets'][1]}_minus_{settings['targets'][0]}"
    seeds = [config["random_state"], *settings["repeat_seeds"]]
    summary = {}
    for noise in (config["readout"]["input_noise"], settings["ablation_noise"]):
        runs = [matrix[condition_name(noise, seed)] for seed in seeds]
        part = {target: target_seed_summary(runs, target) for target in settings["targets"]}
        part[change] = {}
        for cell in runs[0][change]:
            part[change][cell] = metric_summaries([run[change][cell] for run in runs], CHANGE_METRICS, interval_tally)
        summary[f"noise{noise}"] = part
    return summary


def batched_within_group_auroc(settled: torch.Tensor, scores: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """AUROC of each score set in scores [sets, trials], over settled-failed pairs from the same group only, ties half."""
    pairs = (groups[:, None] == groups[None, :]) & settled[:, None] & ~settled[None, :]
    wins = ((scores[:, :, None] > scores[:, None, :]) & pairs).sum(dim=(1, 2))
    ties = ((scores[:, :, None] == scores[:, None, :]) & pairs).sum(dim=(1, 2))
    return (wins + 0.5 * ties) / pairs.sum()


def within_group_auroc(settled: torch.Tensor, score: torch.Tensor, groups: torch.Tensor) -> float:
    """AUROC over settled-failed pairs from the same group only, every eligible pair weighted equally, ties half."""
    return batched_within_group_auroc(settled, score[None], groups)[0].item()


def auroc(settled: torch.Tensor, score: torch.Tensor) -> float:
    """Chance that a settled trial scores above a failed one, ties counted half (Mann-Whitney)."""
    return within_group_auroc(settled, score, torch.zeros(len(score), dtype=torch.long))


def seed_auroc_interval(
    settled: torch.Tensor,
    after: list[torch.Tensor],
    groups: torch.Tensor,
    samples: list[torch.Tensor] | None,
    level: float,
    before: list[torch.Tensor] | None = None,
) -> dict:
    """Mean over seeds of within-group AUROC of after, or of after minus before; each resample averages the seeds."""

    def metric(scores: torch.Tensor, indices: torch.Tensor) -> float:
        return within_group_auroc(settled[indices], scores[indices], groups[indices])

    return seed_metric_interval(metric, after, len(settled), samples, level, before)


def seed_metric_interval(
    metric: Callable[[Any, torch.Tensor], float],
    after: list,
    trials: int,
    samples: list[torch.Tensor] | None,
    level: float,
    before: list | None = None,
) -> dict:
    """Mean of metric(scores, indices) over the score sets in after, or of after minus before paired by position.

    A score set is whatever metric reads: one score tensor, a stack of them, or a pair of stacks.

    Each resample averages every pair, so the interval reflects the tracks, with seeds and readers averaged inside it.
    """

    def statistic(indices: torch.Tensor) -> float:
        values = []
        for position, scores in enumerate(after):
            value = metric(scores, indices)
            if before is not None:
                value -= metric(before[position], indices)
            values.append(value)
        return sum(values) / len(values)

    return paired_interval(statistic, trials, samples, level)


def score_distribution(true_score: torch.Tensor, predicted_score: torch.Tensor, quantiles: list[float]) -> dict:
    """Quantiles and spread of predicted scores, the share called settled, and the median within each true verdict."""
    settled = true_score >= 0
    predicted = predicted_score.double()
    values = torch.quantile(predicted, torch.tensor(quantiles, dtype=torch.float64)).tolist()
    return {
        "quantiles": dict(zip([str(level) for level in quantiles], values)),
        "std": predicted.std().item(),
        "share_at_or_above_zero": (predicted >= 0).double().mean().item(),
        "median_if_settled": predicted[settled].median().item(),
        "median_if_failed": predicted[~settled].median().item(),
    }


def ranking_cells(rows: list[dict], samples: list[torch.Tensor], config: dict) -> dict:
    """Per cell of one condition and target: AUROC, the interval of AUROC - 0.5, and the predicted-score distribution."""
    settings = config["readout_matrix"]
    true = torch.tensor([row["true"] for row in rows])
    settled = true >= 0
    cells = [name for name in rows[0] if name.startswith("fit_")] + ["constant"]
    ranking = {}
    for cell in cells:
        predicted = torch.tensor([row[cell] for row in rows])

        def above_chance(indices: torch.Tensor, predicted: torch.Tensor = predicted) -> float:
            return auroc(settled[indices], predicted[indices]) - 0.5

        ranking[cell] = {
            "auroc": auroc(settled, predicted),
            "auroc_minus_half": paired_interval(above_chance, len(rows), samples, settings["bootstrap"]["level"]),
            "distribution": score_distribution(true, predicted, settings["quantiles"]),
        }
    return ranking


def ranking_seed_summary(ranking: dict, config: dict) -> dict:
    """Per noise level, target and cell: AUROC spread over seeds, and the tally of AUROC - 0.5 intervals."""
    settings = config["readout_matrix"]
    seeds = [config["random_state"], *settings["repeat_seeds"]]
    summary = {}
    for noise in (config["readout"]["input_noise"], settings["ablation_noise"]):
        runs = [ranking[condition_name(noise, seed)] for seed in seeds]
        summary[f"noise{noise}"] = {}
        for target in settings["targets"]:
            cells = {}
            for cell in runs[0][target]:
                cells[cell] = {
                    "auroc": spread([run[target][cell]["auroc"] for run in runs]),
                    "auroc_minus_half": interval_tally([run[target][cell]["auroc_minus_half"] for run in runs]),
                }
            summary[f"noise{noise}"][target] = cells
    return summary


def summarize_readout_matrix(config: dict) -> dict:
    """Task 8 summary from the saved matrix and trial rows, without refitting: seeds, ranking and score spread."""
    settings = config["readout_matrix"]
    with Path(settings["results_file"]).open() as results_file:
        matrix = json.load(results_file)["matrix"]
    with Path(settings["trials_file"]).open() as trials_file:
        records = json.load(trials_file)
    first = next(iter(records.values()))[settings["targets"][0]]
    samples = track_resamples(first, settings["bootstrap"]["resamples"], config["random_state"])
    ranking = {}
    for name, targets in records.items():
        ranking[name] = {target: ranking_cells(rows, samples, config) for target, rows in targets.items()}
    summary = {"seeds": seed_summary(matrix, config), "ranking": ranking, "ranking_seeds": ranking_seed_summary(ranking, config)}
    save_results(settings["results_file"], "summary", summary)
    return summary
