"""Check the split by track on made-up episodes, so no recordings are needed."""

from pathlib import Path

import numpy as np
import pytest

from dataset.pre_process import SPEED, is_moving
from dataset.torch_dataset import read_split, split_episodes, write_split

RUNS = {"normal": 60000, "recovery": 61000, "failure": 62000}
CONFIG = {"random_state": 42, "dataset": {"val_per_run": 7, "test_per_run": 10}}


def make_episodes() -> list[dict]:
    return [
        {"run": run, "seed": first + index, "path": f"{run}/episode_{index:05d}.tar"}
        for run, first in RUNS.items()
        for index in range(50)
    ]


def test_each_run_is_split_33_7_10() -> None:
    split = split_episodes(make_episodes(), CONFIG)
    for run in RUNS:
        sizes = [sum(e["run"] == run for e in split[name]) for name in ("train", "val", "test")]
        assert sizes == [33, 7, 10]


def test_no_track_appears_in_two_splits() -> None:
    split = split_episodes(make_episodes(), CONFIG)
    seeds = {name: {e["seed"] for e in episodes} for name, episodes in split.items()}
    assert not seeds["train"] & seeds["val"]
    assert not seeds["train"] & seeds["test"]
    assert not seeds["val"] & seeds["test"]
    assert seeds["train"] | seeds["val"] | seeds["test"] == {e["seed"] for e in make_episodes()}


def test_a_saved_split_is_read_back_and_never_replaced(tmp_path: Path) -> None:
    split = split_episodes(make_episodes(), CONFIG)
    path = str(tmp_path / "stl_recovery" / "split.json")
    write_split(split, path, exclusive=True)
    assert read_split(path) == split
    with pytest.raises(FileExistsError):
        write_split(split, path, exclusive=True)


def make_window(speeds: list[float]) -> list[dict]:
    frames = []
    for speed in speeds:
        state = np.zeros(13)
        state[SPEED] = speed
        frames.append({"state.npy": state})
    return frames


@pytest.mark.parametrize(
    ("speeds", "expected"),
    [
        ([0.0, 0.0, 0.0], False),  # stopped the whole time
        ([0.9, 0.5, 0.99], False),  # crawling, below 1.0 at every frame
        ([0.0, 0.0, 1.0], True),  # starts moving; exactly 1.0 counts as moving
        ([20.0, 5.0, 0.0], True),  # comes to a stop inside the window
    ],
)
def test_a_window_is_dropped_only_if_stopped_at_every_frame(
    speeds: list[float], expected: bool
) -> None:
    assert is_moving(make_window(speeds), stop_speed=1.0) is expected
