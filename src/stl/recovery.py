"""Find the moments when the car leaves the center zone, and say what happened next."""

import torch

from stl.score import settle_score

OUTCOMES = ("settled", "left again", "back too late", "never back")
TIMING_OUTCOMES = ("left again", "back too late")  # the outcomes that depend on timing


def find_exits(offset: torch.Tensor, task: dict) -> list[int]:
    """Steps where the car has just left the center zone and the full future was recorded.

    offset: (steps,), signed distance from the road center for one track.
    """
    inside = offset.abs() <= task["center"]
    just_left = inside[:-1] & ~inside[1:]
    exits = (torch.where(just_left)[0] + 1).tolist()
    first, last = task["skip_intro"] + 1, len(offset) - 1 - task["window"]
    return [step for step in exits if first <= step <= last]


def select_trials(exits: list[int], task: dict) -> list[int]:
    """Keep exits in order, skipping any that falls inside the future of the last kept trial."""
    trials = []
    for step in exits:
        if not trials or step > trials[-1] + task["window"]:
            trials.append(step)
    return trials


def future_distance(offset: torch.Tensor, exit_step: int, task: dict) -> torch.Tensor:
    """Distance from the center over the future steps only, without the exit step itself."""
    return offset[exit_step + 1 : exit_step + 1 + task["window"]].abs()


def outcome(distance: torch.Tensor, task: dict) -> str:
    """'settled', 'left again', 'back too late' (time ran out before it had stayed) or 'never back'."""
    if settle_score(distance[None], task["center"], task["stay"]).item() >= 0:
        return "settled"
    inside = distance <= task["center"]
    if not inside.any():
        return "never back"
    if (inside[:-1] & ~inside[1:]).any():
        return "left again"
    return "back too late"
