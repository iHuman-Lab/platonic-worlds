"""Find CarRacing episode tars, split them by seed, and build DataLoaders."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import webdataset as wds
from torch.utils.data import DataLoader

import torch

from dataset.pre_process import (
    build_preprocessor,
    is_moving,
    sliding_windows,
    window_to_state_tensors,
    window_to_tensors,
)


def list_episodes(root: str) -> list[dict]:
    """Collect every episode under root/<run>/ using each run's data_info.json."""
    episodes = []
    frame_skips = set()
    for info_path in sorted(Path(root).glob("*/data_info.json")):
        with info_path.open() as info_file:
            info = json.load(info_file)
        frame_skips.add(info["frame_skip"])
        for episode in info["episodes"]:
            tar_path = info_path.parent / f"episode_{episode['episode_id']:05d}.tar"
            if not tar_path.exists():
                raise FileNotFoundError(tar_path)
            episodes.append(
                {
                    "run": info_path.parent.name,
                    "seed": int(episode["seed"]),
                    "path": str(tar_path),
                }
            )
    if not episodes:
        raise FileNotFoundError(f"No episodes found under {root}")
    if len(frame_skips) > 1:
        raise ValueError(f"Runs use different frame_skip values: {sorted(frame_skips)}")
    return episodes


def held_out_name(rank: int, held_out: dict[str, int], rest: str) -> str:
    """The split a track lands in from its rank in its run's shuffled order: held-out splits first, in order."""
    bound = 0
    for name, count in held_out.items():
        bound += count
        if rank < bound:
            return name
    return rest


def hold_out_tracks(episodes: list[dict], held_out: dict[str, int], rest: str, seed: int) -> dict[str, list[dict]]:
    """Per run, send held_out[name] whole tracks to each named split, in order, and the remaining tracks to rest."""
    rng = np.random.default_rng(seed)
    split = {rest: [], **{name: [] for name in held_out}}
    for run in sorted({episode["run"] for episode in episodes}):
        run_episodes = [e for e in episodes if e["run"] == run]
        order = rng.permutation(len(run_episodes))
        for rank, index in enumerate(order):
            split[held_out_name(rank, held_out, rest)].append(run_episodes[index])
    return split


def split_episodes(episodes: list[dict], config: dict) -> dict[str, list[dict]]:
    """Hold out whole seeds per run, so no track appears in two splits."""
    cfg = config["dataset"]
    held_out = {"test": cfg["test_per_run"], "val": cfg["val_per_run"]}
    return hold_out_tracks(episodes, held_out, "train", config["random_state"])


def write_split(split: dict[str, list[dict]], path: str, exclusive: bool = False) -> None:
    """Save which seeds went to which split; exclusive refuses to replace an existing file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with Path(path).open(mode) as split_file:
        json.dump(split, split_file, indent=2)


def read_split(path: str, names: tuple[str, ...] = ("train", "val", "test")) -> dict[str, list[dict]]:
    """Load a split saved by write_split; names are the sections it must have."""
    with Path(path).open() as split_file:
        split = json.load(split_file)
    missing = set(names) - set(split)
    if missing:
        raise ValueError(f"Split file {path} is missing {sorted(missing)}")
    return split


def recovery_config(config: dict) -> dict:
    """The config with `dataset` overlaid by `recovery_data`, for the recovery study."""
    dataset = {
        **config["dataset"],
        **config["recovery_data"],
        "skip_intro": config["task"]["skip_intro"],
    }
    return {**config, "dataset": dataset}


def recovery_loaders(config: dict, shuffle_train: bool = True) -> dict[str, DataLoader]:
    """Train and val loaders on the saved recovery split, without stopped-car windows.

    Val windows are shuffled with a fixed seed, so a batch mixes windows from far apart.
    shuffle_train False reads the train tracks in split-file order, the same order every run.
    The test split is not loaded.
    """
    cfg = recovery_config(config)
    settings = cfg["dataset"]
    split = read_split(settings["split_file"])
    keep = partial(is_moving, stop_speed=settings["stop_speed"])
    train_files = [episode["path"] for episode in split["train"]]
    val_files = [episode["path"] for episode in split["val"]]
    return {
        "train": create_dataloader(train_files, cfg, shuffle_train, keep_window=keep),
        "val": create_dataloader(
            val_files, cfg, False, keep_window=keep, shuffle_seed=cfg["random_state"]
        ),
    }


def make_recovery_split(config: dict) -> dict[str, list[dict]]:
    """Split the recovery recordings by track once and save it; later tasks read the file."""
    cfg = recovery_config(config)
    split = split_episodes(list_episodes(cfg["dataset"]["root"]), cfg)
    write_split(split, cfg["dataset"]["split_file"], exclusive=True)
    return split


def make_inner_split(config: dict) -> dict[str, list[dict]]:
    """Split the task 3 train tracks once into inner_fit and inner_holdout, per run, for choices made on train only."""
    settings = config["predictor_finetune"]
    train = read_split(config["recovery_data"]["split_file"])["train"]
    split = hold_out_tracks(train, {"inner_holdout": settings["inner_holdout_per_run"]}, "inner_fit", config["random_state"])
    write_split(split, settings["inner_split_file"], exclusive=True)
    return split


def skip_png(key: str, data: bytes) -> bytes | None:
    """wds decoder that leaves PNG frames undecoded (state-only loading)."""
    return b"" if key.endswith("png") else None


def create_dataloader(
    files: list[str],
    config: dict,
    train: bool,
    images: bool = True,
    keep_window: Callable[[list[dict]], bool] | None = None,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Build a DataLoader of windows; shuffles shards and windows when training.

    images=False skips decoding the frames and returns only states, extras, actions.
    keep_window, if given, drops every window for which it returns False.
    shuffle_seed, if given for a non-training loader, shuffles its windows in the same order every run.
    """
    cfg = config["dataset"]
    decoders = ("rgb8",) if images else (skip_png, "rgb8")
    if images:
        make_tensors = partial(window_to_tensors, preprocessor=build_preprocessor(config))
    else:
        make_tensors = window_to_state_tensors
    pipeline = wds.WebDataset(
        files,
        shardshuffle=100 if train else False,
        empty_check=False,
    ).decode(*decoders)
    pipeline = pipeline.compose(
        partial(
            sliding_windows,
            window=cfg["window_length"],
            stride=cfg["stride"],
            skip_intro=cfg["skip_intro"],
        )
    )
    if keep_window is not None:
        pipeline = pipeline.select(keep_window)
    pipeline = pipeline.map(make_tensors)
    if train:
        pipeline = pipeline.shuffle(cfg["shuffle_buffer"])
    elif shuffle_seed is not None:
        pipeline = pipeline.shuffle(cfg["shuffle_buffer"], seed=shuffle_seed)
    return DataLoader(
        pipeline, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"]
    )


def get_car_racing_dataloaders(config: dict) -> dict[str, DataLoader]:
    """Split episodes by seed, save the split, and return train/val/test loaders."""
    cfg = config["dataset"]
    split = split_episodes(list_episodes(cfg["root"]), config)
    write_split(split, cfg["split_file"])
    return {
        name: create_dataloader([e["path"] for e in episodes], config, name == "train")
        for name, episodes in split.items()
    }


def load_state_windows(config: dict, window_length: int) -> dict[str, dict[str, torch.Tensor]]:
    """Load every train/val window (no images) into memory as stacked tensors."""
    sized = {**config, "dataset": {**config["dataset"], "window_length": window_length}}
    split = split_episodes(list_episodes(config["dataset"]["root"]), config)
    windows = {}
    for name in ("train", "val"):
        loader = create_dataloader([e["path"] for e in split[name]], sized, False, images=False)
        batches = list(loader)
        windows[name] = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    return windows
