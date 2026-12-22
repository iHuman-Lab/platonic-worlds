"""Reach-and-hold robustness on signed margin traces, and the road task built on it.

reach_hold_* know nothing about roads or simulators; settle_score and deciding_step keep the
CarRacing interface (distance from the road center) and pass the matching margin through.
"""

import torch


def reach_hold_step(margin: torch.Tensor, deadline: int, hold: int) -> torch.Tensor:
    """Return, per trace, the zero-based index of the sample the reach-and-hold score comes from.

    margin: (traces, steps), signed; index 0 is the first step after the decision.
    deadline: latest allowed start, counted from 1. hold: extra samples, so a stretch has hold + 1.
    Ties go to the earliest start, then to the earliest minimum inside that stretch.
    """
    if deadline < 1 or hold < 0 or deadline + hold > margin.shape[1]:
        raise ValueError(f"Need deadline >= 1, hold >= 0, deadline + hold <= {margin.shape[1]}; "
                         f"got deadline={deadline}, hold={hold}")
    stretches = margin[:, : deadline + hold].unfold(1, hold + 1, 1)  # one stretch per allowed start
    worst = stretches.min(dim=-1)  # a stretch is as good as its worst sample
    best = worst.values.argmax(dim=1)  # the trace is as good as its best stretch
    return best + worst.indices.gather(1, best[:, None]).squeeze(1)


def reach_hold_score(margin: torch.Tensor, deadline: int, hold: int) -> torch.Tensor:
    """Return max over starts 1..deadline of the min margin over that start and the next hold samples.

    margin: (traces, steps). Zero or more means satisfied. Only the deciding sample gets a gradient.
    """
    step = reach_hold_step(margin, deadline, hold)
    return margin.gather(1, step[:, None]).squeeze(1)


def _settle_arguments(distance: torch.Tensor, center: float, stay: int) -> tuple[torch.Tensor, int, int]:
    """Turn the road task into reach-and-hold arguments: margin, deadline = steps - stay, hold = stay."""
    if distance.shape[1] < stay + 1:
        raise RuntimeError(f"A drive needs at least stay + 1 = {stay + 1} steps, got {distance.shape[1]}")
    margin = center - distance  # positive while the car is centered
    return margin, distance.shape[1] - stay, stay


def deciding_step(distance: torch.Tensor, center: float, stay: int) -> torch.Tensor:
    """Return, per drive, the step the score comes from: the worst moment of the best stretch.

    distance: (drives, steps), how far the car is from the road center.
    """
    return reach_hold_step(*_settle_arguments(distance, center, stay))


def settle_score(distance: torch.Tensor, center: float, stay: int) -> torch.Tensor:
    """Return one score per drive; positive means the car settled.

    distance: (drives, steps), how far the car is from the road center.
    Only the deciding step gets a gradient.
    """
    return reach_hold_score(*_settle_arguments(distance, center, stay))
