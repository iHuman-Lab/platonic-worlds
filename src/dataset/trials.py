"""Find the recovery trials on recorded tracks and count their outcomes."""

from __future__ import annotations

import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch
import webdataset as wds

from dataset.pre_process import build_preprocessor, is_moving, window_to_tensors
from dataset.torch_dataset import create_dataloader, read_split, recovery_config, skip_png
from env.road_geometry import STATE_NAMES
from stl.recovery import (
    OUTCOMES,
    TIMING_OUTCOMES,
    find_exits,
    future_distance,
    outcome,
    select_trials,
)
from utils import save_results

OFFSET = STATE_NAMES.index("e_y")


def read_track(path: str, images: bool) -> list[dict]:
    """Every recorded step of one track, in order; images False leaves the frames undecoded."""
    decoders = ("rgb8",) if images else (skip_png, "rgb8")
    samples = list(wds.WebDataset(path, shardshuffle=False).decode(*decoders))
    steps = [int(sample["__key__"]) for sample in samples]
    if steps != list(range(len(samples))):
        raise ValueError(f"{path}: recorded steps are not 0, 1, 2, ... in order")
    return samples


def load_offsets(path: str) -> torch.Tensor:
    """Signed distance from the road center at every recorded step of one track; images are not decoded."""
    samples = read_track(path, images=False)
    offsets = torch.tensor([float(sample["state.npy"][OFFSET]) for sample in samples])
    if torch.isnan(offsets).any():
        raise ValueError(f"{path}: e_y has missing values")
    return offsets


def find_trials(offsets: torch.Tensor, task: dict) -> list[dict]:
    """Exit step and outcome of every trial on one track, without overlapping futures."""
    trials = []
    for step in select_trials(find_exits(offsets, task), task):
        label = outcome(future_distance(offsets, step, task), task)
        trials.append({"exit_step": step, "outcome": label})
    return trials


def list_trials(episodes: list[dict], task: dict) -> list[dict]:
    """The trials on every given track, each tagged with its run, seed and file."""
    trials = []
    for episode in episodes:
        for trial in find_trials(load_offsets(episode["path"]), task):
            source = {key: episode[key] for key in ("run", "seed", "path")}
            trials.append({**source, **trial})
    return trials


def read_saved_trials(config: dict, names: list[str]) -> dict[str, list[dict]]:
    """The task 3 trials of the named splits, as saved in recovery_data.trials_file."""
    with Path(config["recovery_data"]["trials_file"]).open() as trials_file:
        saved = json.load(trials_file)
    return {name: saved[name] for name in names}


def check_trial_keys(trials: dict[str, list[dict]]) -> None:
    """Raise if a track (run, seed) is in two splits, or a (run, seed, exit_step) key repeats."""
    seen_tracks, keys = set(), []
    for name, part in trials.items():
        tracks = {(trial["run"], trial["seed"]) for trial in part}
        shared = seen_tracks & tracks
        if shared:
            raise ValueError(f"{name} shares tracks with an earlier split: {sorted(shared)}")
        seen_tracks |= tracks
        keys += [(trial["run"], trial["seed"], trial["exit_step"]) for trial in part]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{len(keys) - len(set(keys))} repeated (run, seed, exit_step) keys")


def check_against_split(trials: dict[str, list[dict]], split: dict[str, list[dict]], task: dict) -> None:
    """Raise if the saved trials of a split differ from the trials found again on its tracks."""
    for name, part in trials.items():
        found = list_trials(split[name], task)
        if found != part:
            raise ValueError(f"{name}: {len(part)} saved trials, {len(found)} found again, and they differ")


def load_trial_windows(trials: list[dict], config: dict) -> dict[str, torch.Tensor]:
    """Each trial's piece, stacked in trial order: the context frames ending at the exit, then the future.

    config is the recovery config; its window_length must be the context frames plus task.window.
    """
    context, length = config["conv_jepa_frames"], config["dataset"]["window_length"]
    if length != context + config["task"]["window"]:
        raise ValueError(f"window_length {length} is not {context} context frames + task.window")
    preprocessor = build_preprocessor(config)
    pieces, samples, loaded = [], [], None
    for trial in trials:
        if trial["path"] != loaded:  # trials are grouped by track, so each track is decoded once
            samples, loaded = read_track(trial["path"], images=True), trial["path"]
        start = trial["exit_step"] - (context - 1)
        pieces.append(window_to_tensors(samples[start : start + length], preprocessor))
    windows = {}
    for key in pieces[0]:
        windows[key] = torch.stack([piece[key] for piece in pieces])  # [trials, ...]
    return windows


def count_outcomes(trials: list[dict]) -> dict[str, dict]:
    """Per run: the number of trials, and the count and share of each outcome."""
    counts = {}
    for run in sorted({trial["run"] for trial in trials}):
        found = Counter(trial["outcome"] for trial in trials if trial["run"] == run)
        total = sum(found.values())
        counts[run] = {
            "trials": total,
            "count": {name: found[name] for name in OUTCOMES},
            "share": {name: found[name] / total for name in OUTCOMES},
        }
    return counts


def timing_share(trials: list[dict], runs: list[str]) -> float:
    """Share of the trials in the given runs that ended left again or back too late."""
    chosen = [trial for trial in trials if trial["run"] in runs]
    timed = [trial for trial in chosen if trial["outcome"] in TIMING_OUTCOMES]
    return len(timed) / len(chosen)


def count_windows(episodes: list[dict], config: dict) -> dict[str, dict]:
    """Per run: world-model windows before and after leaving out the stopped-car ones."""
    keep = partial(is_moving, stop_speed=config["dataset"]["stop_speed"])
    counts = {}
    for run in sorted({episode["run"] for episode in episodes}):
        files = [episode["path"] for episode in episodes if episode["run"] == run]
        windows = 0
        for batch in create_dataloader(files, config, False, images=False):
            windows += len(batch["states"])
        kept = 0
        for batch in create_dataloader(files, config, False, images=False, keep_window=keep):
            kept += len(batch["states"])
        counts[run] = {"windows": windows, "kept": kept, "dropped": windows - kept}
    return counts


def cut_recovery_data(config: dict) -> dict[str, dict]:
    """Task 3 on the saved split: trials, outcomes and windows for train and val, saved to results."""
    cfg = recovery_config(config)
    settings = cfg["dataset"]
    split = read_split(settings["split_file"])
    summary = {}
    for name in ("train", "val"):
        trials = list_trials(split[name], config["task"])
        save_results(settings["trials_file"], name, trials)
        summary[name] = {
            "outcomes": count_outcomes(trials),
            "timing_share": timing_share(trials, settings["timing_runs"]),
            "windows": count_windows(split[name], cfg),
        }
    save_results(settings["counts_file"], "task3", summary)
    return summary


def format_counts(summary: dict[str, dict], min_timing_share: float) -> str:
    """A plain-text table of trials, outcomes and windows per split and run."""
    lines = []
    for name, part in summary.items():
        lines.append(f"{name}: {'run':<9} {'trials':>6} " + " ".join(f"{o:>14}" for o in OUTCOMES) + "   windows kept/dropped")
        for run, found in part["outcomes"].items():
            cells = " ".join(f"{found['count'][o]:>5} ({found['share'][o]:>5.1%})" for o in OUTCOMES)
            windows = part["windows"][run]
            lines.append(f"{'':<7}{run:<9} {found['trials']:>6} {cells}   {windows['kept']}/{windows['dropped']}")
        share = part["timing_share"]
        verdict = "pass" if share >= min_timing_share else "FAIL"
        lines.append(f"{'':<7}left again + back too late in timing runs: {share:.1%} ({verdict}, needs {min_timing_share:.0%})")
    return "\n".join(lines)
