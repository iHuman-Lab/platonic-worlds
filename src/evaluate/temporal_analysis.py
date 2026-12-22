"""Task 9C: what temporal supervision changed, read from the saved task 9B predictors without retraining."""

from collections.abc import Callable
from pathlib import Path

import torch

from evaluate.action_control import roll_out
from evaluate.finetune_actions import batched_metrics, effect_change, stack_intervals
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
    setting_scores,
)
from evaluate.finetune_eval import apply_dynamics_state, read_traces
from evaluate.readout_matrix import group_masks, margin_score, mode_codes, track_resamples
from models.readout import Readout
from stl.score import reach_hold_step
from trainers.conv_jepa import ConvJEPA, load_world_model
from trainers.predictor_finetune import save_new_state, trial_tensors
from utils import save_results


def predictor_traces(
    config: dict, model: ConvJEPA, state: dict, readers: dict[str, Readout], splits: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Margins every reader reads from one predictor's rollouts of each split, and from the recorded val latents."""
    model = apply_dynamics_state(model, state)
    size = config["readout_matrix"]["chunk_trials"]
    traces = {}
    for split, tensors in splits.items():
        rolled = roll_out(model, tensors["start"], tensors["actions"], size, device)
        traces[split] = read_traces(readers, rolled, config, device)
    traces["recorded_val"] = read_traces(readers, splits["val"]["targets"], config, device)
    return traces


def extract_margin_traces(config: dict) -> dict:
    """Per-step margins of the task 4 predictor and every comparison run, through the recorded heads and its fresh head."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources = {"val": config["readout_matrix"]["eval_split"], "train": config["readout_matrix"]["fit_split"]}
    splits, trials = {}, {}
    for split, source in sources.items():
        splits[split], trials[split] = trial_tensors(config, source)
    dim = splits["val"]["start"].shape[-1]
    recorded = recorded_readers(config, dim, device)
    hashes = fresh_hashes(config)
    model = load_world_model(config).to(device)
    traces = {}
    for setting, seed, state in comparison_predictors(config, model):
        name = predictor_name(setting, seed)
        readers = {**recorded, "fresh": load_fresh_readout(config, name, hashes[name], dim, device)}
        traces[name] = predictor_traces(config, model, state, readers, splits, device)
    offsets = {split: tensors["offset"] for split, tensors in splits.items()}
    settings = config["temporal_analysis"]
    cache_sha256 = save_new_state({"trials": trials, "offset": offsets, "traces": traces}, Path(settings["traces_file"]))
    counts = {split: len(listed) for split, listed in trials.items()}
    results = {"traces_sha256": cache_sha256, "predictors": list(traces), "trials": counts}
    save_results(settings["results_file"], "traces", results)
    return results


def true_margins(cache: dict, split: str, config: dict) -> torch.Tensor:
    """Physical per-step margin of each trial of a split, from its lateral offsets: [trials, steps]."""
    return config["task"]["center"] - cache["offset"][split].abs()


def true_robustness(cache: dict, split: str, config: dict) -> torch.Tensor:
    """Physical reach-and-hold robustness of each trial of a split."""
    return margin_score(true_margins(cache, split, config), config)


def trace_scores(cache: dict, split: str, config: dict) -> dict[str, dict[str, torch.Tensor]]:
    """Predicted robustness per trial of every predictor and reader, from its traces of split (val rollouts, recorded_val)."""
    scores = {}
    for name, traces in cache["traces"].items():
        scores[name] = {}
        for reader, margins in traces[split].items():
            scores[name][reader] = margin_score(margins, config)
    return scores


def restricted(mask: torch.Tensor, true: torch.Tensor, measure: Callable) -> Callable[[torch.Tensor, torch.Tensor], float]:
    """A stack metric that keeps only the resampled trials inside mask, then applies measure(predicted, true)."""

    def metric(stack: torch.Tensor, indices: torch.Tensor) -> float:
        indices = indices.to(mask.device)  # the all-trials index of an estimate arrives on the CPU
        kept = indices[mask[indices]]
        return measure(stack[:, kept], true[kept])

    return metric


def absolute_error(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Mean absolute robustness error."""
    return (predicted - true).abs().mean().item()


def signed_error(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Mean predicted minus true robustness."""
    return (predicted - true).mean().item()


def predicted_settled(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Share of predictions at or above the zero threshold."""
    return (predicted >= 0).float().mean().item()


def predicted_failed(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Share of predictions below the zero threshold."""
    return (predicted < 0).float().mean().item()


def outcome_metrics(true: torch.Tensor) -> dict[str, Callable[[torch.Tensor, torch.Tensor], float]]:
    """Error and bias on settled and on failed trials, the false-success rate and the missed-recovery rate."""
    settled = true >= 0
    return {
        "mae_settled": restricted(settled, true, absolute_error),
        "mae_failed": restricted(~settled, true, absolute_error),
        "bias_settled": restricted(settled, true, signed_error),
        "bias_failed": restricted(~settled, true, signed_error),
        "false_success_rate": restricted(~settled, true, predicted_settled),
        "missed_recovery_rate": restricted(settled, true, predicted_failed),
    }


def outcome_detail(stack: torch.Tensor, true: torch.Tensor, masks: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Mean absolute and signed error on each detailed outcome, all trials, without intervals."""
    detail = {}
    for outcome, mask in masks.items():
        detail[outcome] = {
            "trials": int(mask.sum()),
            "mae": absolute_error(stack[:, mask], true[mask]),
            "bias": signed_error(stack[:, mask], true[mask]),
        }
    return detail


def analysis_inputs(config: dict, device: torch.device) -> dict:
    """What every 9C analysis of val reads: trials, seeds, true and predicted robustness, shared resamples, comparisons."""
    cache, _ = load_checked_cache(config["temporal_analysis"], "traces_file", "traces", "traces_sha256")
    _, seeds = load_val_scores(config)
    trials = cache["trials"]["val"]
    bootstrap = config["readout_matrix"]["bootstrap"]
    pairs = config["predictor_finetune"]["comparisons"]
    return {
        "trials": trials,
        "seeds": seeds,
        "cache": cache,
        "true": true_robustness(cache, "val", config).to(device),
        "scores": trace_scores(cache, "val", config),
        "samples": [indices.to(device) for indices in track_resamples(trials, bootstrap["resamples"], config["random_state"])],
        "bootstrap": bootstrap,
        "pairs": pairs,
        "names": compared_settings(pairs),
    }


def setting_stacks(inputs: dict, readers: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    """Each setting's predicted robustness as a stack [seeds x readers, trials]."""
    stacks = {}
    for name in inputs["names"]:
        stacks[name] = torch.stack(setting_scores(inputs["scores"], name, readers, inputs["seeds"])).to(device)
    return stacks


def interval_tables(inputs: dict, stacks: dict[str, torch.Tensor], metrics: dict[str, Callable]) -> tuple[dict, dict]:
    """Each setting's level and each configured paired difference, for every metric, over the shared resamples."""
    trials, samples, level = len(inputs["trials"]), inputs["samples"], inputs["bootstrap"]["level"]
    levels, differences = {}, {}
    for name, stack in stacks.items():
        levels[name] = stack_intervals(metrics, stack, None, trials, samples, level)
    for after, before in inputs["pairs"]:
        differences[f"{after}_minus_{before}"] = stack_intervals(metrics, stacks[after], stacks[before], trials, samples, level)
    return levels, differences


def verdict_analysis(config: dict) -> dict:
    """Per reader group: each setting's outcome-split errors and verdict rates, and the configured paired differences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    metrics = outcome_metrics(inputs["true"])
    masks = {name: mask.to(device) for name, mask in group_masks(inputs["trials"], "outcome").items()}
    levels, details, differences = {}, {}, {}
    for group, readers in reader_groups(config).items():
        stacks = setting_stacks(inputs, readers, device)
        levels[group], differences[group] = interval_tables(inputs, stacks, metrics)
        details[group] = {}
        for name, stack in stacks.items():
            details[group][name] = outcome_detail(stack, inputs["true"], masks)
    results = {
        "seeds": inputs["seeds"], **inputs["bootstrap"], "levels": levels, "outcome_detail": details, "differences": differences,
    }
    save_results(config["temporal_analysis"]["results_file"], "verdicts", results)
    return results


def verdict_agreement(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Share of predictions on the same side of the zero threshold as the truth."""
    return ((predicted >= 0) == (true >= 0)).float().mean().item()


def boundary_masks(true: torch.Tensor, edges: list[float]) -> dict[str, torch.Tensor]:
    """A mask per bin of |true robustness|: [edge, next edge), and the last bin open above its edge."""
    distance = true.abs()
    masks = {}
    for position, low in enumerate(edges):
        if position + 1 < len(edges):
            high = edges[position + 1]
            masks[f"[{low},{high})"] = (distance >= low) & (distance < high)
        else:
            masks[f">={low}"] = distance >= low
    return masks


def boundary_metrics(
    true: torch.Tensor, masks: dict[str, torch.Tensor]
) -> dict[str, Callable[[torch.Tensor, torch.Tensor], float]]:
    """Per bin: mean absolute error, mean signed error and verdict agreement."""
    measures = {"mae": absolute_error, "bias": signed_error, "verdict_agreement": verdict_agreement}
    metrics = {}
    for name, mask in masks.items():
        for measure, function in measures.items():
            metrics[f"{name}/{measure}"] = restricted(mask, true, function)
    return metrics


def boundary_analysis(config: dict) -> dict:
    """Per reader group: error, bias and verdict agreement in each |true robustness| bin, with paired differences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    masks = boundary_masks(inputs["true"], config["temporal_analysis"]["boundary_bins"])
    metrics = boundary_metrics(inputs["true"], masks)
    levels, differences = {}, {}
    for group, readers in reader_groups(config).items():
        levels[group], differences[group] = interval_tables(inputs, setting_stacks(inputs, readers, device), metrics)
    counts = {}
    for name, mask in masks.items():
        counts[name] = {"trials": int(mask.sum()), "settled": int((mask & (inputs["true"] >= 0)).sum())}
    results = {"bins": counts, "seeds": inputs["seeds"], **inputs["bootstrap"], "levels": levels, "differences": differences}
    save_results(config["temporal_analysis"]["results_file"], "boundary", results)
    return results


def shift_constants(cache: dict, config: dict) -> dict[str, dict[str, float]]:
    """Per predictor and reader: mean predicted minus true robustness over the train trials, the shift to remove."""
    true = true_robustness(cache, "train", config)
    constants = {}
    for name, traces in cache["traces"].items():
        constants[name] = {}
        for reader, margins in traces["train"].items():
            constants[name][reader] = (margin_score(margins, config) - true).mean().item()
    return constants


def shifted_scores(scores: dict[str, dict[str, torch.Tensor]], constants: dict[str, dict[str, float]]) -> dict:
    """Every predictor and reader's scores minus its own train-fitted constant."""
    shifted = {}
    for name, readers in scores.items():
        shifted[name] = {}
        for reader, predicted in readers.items():
            shifted[name][reader] = predicted - constants[name][reader]
    return shifted


def squared_error(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Mean squared robustness error over every score set and trial."""
    return ((predicted - true) ** 2).mean().item()


def squared_bias(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Squared mean error of each score set, averaged over the sets."""
    return ((predicted - true).mean(dim=1) ** 2).mean().item()


def error_variance(predicted: torch.Tensor, true: torch.Tensor) -> float:
    """Population variance of each score set's errors around its own mean, averaged over the sets."""
    return (predicted - true).var(dim=1, unbiased=False).mean().item()


def error_metrics(true: torch.Tensor, modes: torch.Tensor) -> dict[str, Callable[[torch.Tensor, torch.Tensor], float]]:
    """Within-mode AUROC, MAE, the outcome-split errors and verdict rates, and MSE split into squared bias and variance."""
    everything = torch.ones_like(true, dtype=torch.bool)
    decomposition = {"bias": signed_error, "squared_bias": squared_bias, "error_variance": error_variance, "mse": squared_error}
    metrics = {**batched_metrics(true, modes), **outcome_metrics(true)}
    for name, measure in decomposition.items():
        metrics[name] = restricted(everything, true, measure)
    return metrics


def primary_intervals(config: dict, tables: dict) -> dict:
    """The pre-registered rule and the intervals it reads, before and after the shift correction."""
    rule = config["temporal_analysis"]["primary"]
    intervals = {}
    for variant, groups in tables.items():
        differences = groups[rule["group"]]["differences"]
        intervals[variant] = {comparison: differences[comparison][rule["metric"]] for comparison in rule["comparisons"]}
    return {"rule": rule, "intervals": intervals}


def shift_tables(inputs: dict, config: dict, device: torch.device) -> tuple[dict, dict]:
    """The train-fitted shift constants under config, and every metric's levels and differences before and after removing them."""
    constants = shift_constants(inputs["cache"], config)
    variants = {"uncorrected": inputs, "corrected": {**inputs, "scores": shifted_scores(inputs["scores"], constants)}}
    metrics = error_metrics(inputs["true"], mode_codes(inputs["trials"]).to(device))
    tables = {}
    for variant, variant_inputs in variants.items():
        tables[variant] = {}
        for group, readers in reader_groups(config).items():
            levels, differences = interval_tables(variant_inputs, setting_stacks(variant_inputs, readers, device), metrics)
            tables[variant][group] = {"levels": levels, "differences": differences}
    return constants, tables


def shift_analysis(config: dict) -> dict:
    """Per reader group, before and after removing each predictor's train-fitted shift: errors, verdicts and AUROC."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    constants, tables = shift_tables(inputs, config, device)
    results = {
        "constants": constants, "seeds": inputs["seeds"], **inputs["bootstrap"],
        "primary": primary_intervals(config, tables), **tables,
    }
    save_results(config["temporal_analysis"]["results_file"], "shift", results)
    return results


def margin_step(margins: torch.Tensor, config: dict) -> torch.Tensor:
    """The step each margin trace's reach-and-hold score comes from, with the evaluation deadline and hold."""
    return reach_hold_step(margins, config["readout_matrix"]["deadline"], config["task"]["stay"])


def timing_measures(predicted: torch.Tensor, true: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
    """Per trial, unchanged by adding a constant to a trace: deciding-step match and distance, and shape error."""
    predicted_step, true_step = margin_step(predicted, config), margin_step(true, config)
    predicted_shape = predicted - predicted.mean(dim=1, keepdim=True)
    true_shape = true - true.mean(dim=1, keepdim=True)
    return {
        "step_match": (predicted_step == true_step).float(),
        "step_distance": (predicted_step - true_step).abs().float(),
        "shape_error": (predicted_shape - true_shape).abs().mean(dim=1),
    }


def timing_scores(cache: dict, true: torch.Tensor, config: dict) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """Every timing measure per predictor and reader on its val rollouts: {measure: {predictor: {reader: [trials]}}}."""
    scores = {}
    for name, traces in cache["traces"].items():
        for reader, margins in traces["val"].items():
            for measure, values in timing_measures(margins, true, config).items():
                scores.setdefault(measure, {}).setdefault(name, {})[reader] = values
    return scores


def trial_mean(stack: torch.Tensor, indices: torch.Tensor) -> float:
    """Mean of a per-trial measure over every score set and the resampled trials."""
    return stack[:, indices.to(stack.device)].mean().item()


def horizon_errors(stack: torch.Tensor, true: torch.Tensor) -> dict[str, list[float]]:
    """Mean absolute and signed margin error at each horizon step of a trace stack [sets, trials, steps], all trials."""
    errors = stack - true
    return {"mae": errors.abs().mean(dim=(0, 1)).tolist(), "bias": errors.mean(dim=(0, 1)).tolist()}


def modal_step_rate(true: torch.Tensor, config: dict) -> float:
    """Step-match rate of always guessing the most common true deciding step: the chance reference."""
    steps = margin_step(true, config)
    return (steps == steps.mode().values).float().mean().item()


def measure_tables(inputs: dict, measures: dict[str, dict], readers: list[str], device: torch.device) -> tuple[dict, dict]:
    """Levels and configured paired differences of each per-trial measure's mean, for one reader group."""
    levels, differences = {}, {}
    for measure, scores in measures.items():
        stacks = setting_stacks({**inputs, "scores": scores}, readers, device)
        levels[measure], differences[measure] = interval_tables(inputs, stacks, {measure: trial_mean})
    return levels, differences


def timing_analysis(config: dict) -> dict:
    """Per reader group: deciding-step match and distance and shape error with paired intervals, and error by step."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    true = true_margins(inputs["cache"], "val", config)
    measures = timing_scores(inputs["cache"], true, config)
    traces = {**inputs, "scores": {name: cached["val"] for name, cached in inputs["cache"]["traces"].items()}}
    levels, differences, horizon = {}, {}, {}
    for group, readers in reader_groups(config).items():
        levels[group], differences[group] = measure_tables(inputs, measures, readers, device)
        horizon[group] = {}
        for name, stack in setting_stacks(traces, readers, device).items():
            horizon[group][name] = horizon_errors(stack, true.to(device))
    results = {
        "modal_step_rate": modal_step_rate(true, config), "seeds": inputs["seeds"], **inputs["bootstrap"],
        "levels": levels, "differences": differences, "horizon_errors": horizon,
    }
    save_results(config["temporal_analysis"]["results_file"], "timing", results)
    return results


def transfer_gaps(
    inputs: dict, imagined: dict[str, torch.Tensor], recorded: dict[str, torch.Tensor], metrics: dict[str, Callable]
) -> tuple[dict, dict]:
    """Each setting's imagined minus recorded metric, and each configured paired difference of that gap."""
    trials, samples, level = len(inputs["trials"]), inputs["samples"], inputs["bootstrap"]["level"]
    changes = {name: effect_change(metric) for name, metric in metrics.items()}
    gaps, differences = {}, {}
    for name in imagined:
        gaps[name] = stack_intervals(metrics, imagined[name], recorded[name], trials, samples, level)
    for after, before in inputs["pairs"]:
        pair_after, pair_before = (imagined[after], recorded[after]), (imagined[before], recorded[before])
        differences[f"{after}_minus_{before}"] = stack_intervals(changes, pair_after, pair_before, trials, samples, level)
    return gaps, differences


def transfer_analysis(config: dict) -> dict:
    """Per reader group: every metric on val rollouts and on recorded val latents, the gap, and paired gap differences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = analysis_inputs(config, device)
    recorded_inputs = {**inputs, "scores": trace_scores(inputs["cache"], "recorded_val", config)}
    metrics = error_metrics(inputs["true"], mode_codes(inputs["trials"]).to(device))
    tables = {}
    for group, readers in reader_groups(config).items():
        imagined, recorded = setting_stacks(inputs, readers, device), setting_stacks(recorded_inputs, readers, device)
        tables[group] = {}
        for domain, domain_inputs, stacks in (("imagined", inputs, imagined), ("recorded", recorded_inputs, recorded)):
            levels, differences = interval_tables(domain_inputs, stacks, metrics)
            tables[group][domain] = {"levels": levels, "differences": differences}
        tables[group]["gaps"], tables[group]["gap_differences"] = transfer_gaps(inputs, imagined, recorded, metrics)
    results = {"seeds": inputs["seeds"], **inputs["bootstrap"], **tables}
    save_results(config["temporal_analysis"]["results_file"], "transfer", results)
    return results
