"""Build episode-based DataLoaders for CarRacing and Sawyer."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import webdataset as wds
from torch.utils.data import DataLoader

from dataset.pre_process import (
    build_preprocessor,
    prepare_sawyer_frame,
    sawyer_window_to_tensors,
    scene_arrays,
    sliding_windows,
    window_to_state_tensors,
    window_to_tensors,
)
from utils import MANIFEST


def list_episodes(root: str) -> list[dict]:
    """Discover episodes from each run’s data_info.json."""
    episodes = []
    frame_skips = set()
    for info_path in sorted(Path(root).glob(f"*/{MANIFEST}")):
        with info_path.open() as info_file:
            info = json.load(info_file)
        frame_skips.add(info["frame_skip"])
        for episode in info["episodes"]:
            tar_path = (
                info_path.parent / f"episode_{episode['episode_id']:05d}.tar"
            )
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
        raise ValueError(
            f"Runs use different frame_skip values: {sorted(frame_skips)}"
        )
    return episodes


def split_episodes(
    episodes: list[dict], config: dict
) -> dict[str, list[dict]]:
    """Hold out whole seeds per run, so no track appears in two splits."""
    cfg = config["dataset"]
    rng = np.random.default_rng(config["random_state"])
    split = {"train": [], "val": [], "test": []}
    for run in sorted({episode["run"] for episode in episodes}):
        run_episodes = [e for e in episodes if e["run"] == run]
        order = rng.permutation(len(run_episodes))
        n_test, n_val = cfg["test_per_run"], cfg["val_per_run"]
        for rank, index in enumerate(order):
            if rank < n_test:
                name = "test"
            elif rank < n_test + n_val:
                name = "val"
            else:
                name = "train"
            split[name].append(run_episodes[index])
    return split


def write_split(split: dict[str, list[dict]], path: str) -> None:
    """Save which seeds went to which split."""
    with Path(path).open("w") as split_file:
        json.dump(split, split_file, indent=2)


def skip_png(key: str, data: bytes) -> bytes | None:
    """wds decoder that leaves PNG frames undecoded (state-only loading)."""
    return b"" if key.endswith("png") else None


def create_dataloader(
    files: list[str],
    config: dict,
    train: bool,
    images: bool = True,
    *,
    sawyer_scenes: dict | None = None,
) -> DataLoader:
    """Stream windows with optional image decoding."""
    if not files:
        return DataLoader([])
    cfg = config["dataset"]
    decoders = ("rgb8",) if images else (skip_png, "rgb8")
    if sawyer_scenes is not None:
        make_tensors = partial(sawyer_window_to_tensors, scenes=sawyer_scenes)
    elif images:
        make_tensors = partial(
            window_to_tensors, preprocessor=build_preprocessor(config)
        )
    else:
        make_tensors = window_to_state_tensors
    pipeline = wds.WebDataset(
        files,
        shardshuffle=100 if train else False,
        empty_check=False,
    ).decode(*decoders)
    if sawyer_scenes is not None and images:
        # Resize both views once per frame before overlapping windows.
        pipeline = pipeline.map(
            partial(prepare_sawyer_frame, size=cfg["image_size"])
        )
    pipeline = pipeline.compose(
        partial(
            sliding_windows,
            window=cfg["window_length"],
            stride=cfg["stride"],
            skip_intro=cfg["skip_intro"],
        )
    ).map(make_tensors)
    if train:
        pipeline = pipeline.shuffle(cfg["shuffle_buffer"])
    return DataLoader(
        pipeline, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"]
    )


def load_sawyer_scenes(root):
    scenes = {}
    settings = set()
    seen = set()
    for path in Path(root).glob(f"*/{MANIFEST}"):
        info = json.loads(path.read_text())
        settings.add(
            (
                info["environment"]["control_freq"],
                info["collection"]["collection_mode"],
            )
        )
        for episode in info["episodes"]:
            identity = episode["seed"], episode["reset_index"]
            if identity in seen:
                raise ValueError(f"Repeated seed and reset index: {identity}")
            seen.add(identity)
            filename = f"episode_{episode['episode_id']:05d}.tar"
            scenes[str(path.parent / filename)] = scene_arrays(
                episode["scene"]
            )
    if len(settings) > 1:
        raise ValueError("Use one recording mode and control rate per root")
    return scenes


def _split_loaders(config: dict, scenes=None) -> dict[str, DataLoader]:
    cfg = config["dataset"]
    split = split_episodes(list_episodes(cfg["root"]), config)
    if scenes is not None and not split["train"]:
        raise ValueError("Reduce test_per_run or val_per_run for small runs")
    write_split(split, cfg["split_file"])
    return {
        name: create_dataloader(
            [e["path"] for e in episodes],
            config,
            name == "train",
            sawyer_scenes=scenes,
        )
        for name, episodes in split.items()
    }


def get_car_racing_dataloaders(config: dict) -> dict[str, DataLoader]:
    return _split_loaders(config)


def get_sawyer_dataloaders(config: dict) -> dict[str, DataLoader]:
    cfg = {"shuffle_buffer": 8, **config["sawyer"]["dataset"], "skip_intro": 0}
    if cfg["window_length"] < 2 or cfg["stride"] < 1:
        raise ValueError("Need at least two frames and a positive stride")
    scenes = load_sawyer_scenes(cfg["root"])
    return _split_loaders({**config, "dataset": cfg}, scenes)


def load_state_windows(
    config: dict, window_length: int
) -> dict[str, dict[str, torch.Tensor]]:
    """Stack train and validation windows without images in memory."""
    sized = {
        **config,
        "dataset": {**config["dataset"], "window_length": window_length},
    }
    split = split_episodes(list_episodes(config["dataset"]["root"]), config)
    windows = {}
    for name in ("train", "val"):
        loader = create_dataloader(
            [e["path"] for e in split[name]], sized, False, images=False
        )
        batches = list(loader)
        windows[name] = {
            key: torch.cat([b[key] for b in batches]) for key in batches[0]
        }
    return windows
