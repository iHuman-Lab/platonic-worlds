"""Check the score on drives small enough to work out by hand."""

import torch

from stl.score import deciding_step, settle_score

STAYS = [4.0, 3.0, 1.0, 1.0, 3.0]  # centered for two steps in a row
CROSSES = [4.0, 1.0, 3.0, 1.0, 3.0]  # centered twice, but never in a row


def test_staying_passes_and_crossing_fails() -> None:
    scores = settle_score(torch.tensor([STAYS, CROSSES]), center=2.0, stay=1)
    assert scores.tolist() == [1.0, -1.0]


def test_only_the_deciding_moment_gets_a_gradient() -> None:
    distance = torch.tensor([[4.0, 3.0, 1.5, 1.0, 3.0]], requires_grad=True)
    settle_score(distance, center=2.0, stay=1).sum().backward()
    assert distance.grad.tolist() == [[0.0, 0.0, -1.0, 0.0, 0.0]]


def test_deciding_step_is_the_moment_with_the_gradient() -> None:
    distance = torch.tensor([[4.0, 3.0, 1.5, 1.0, 3.0]])
    assert deciding_step(distance, center=2.0, stay=1).tolist() == [2]


def test_score_is_the_margin_at_the_deciding_step() -> None:
    distance = torch.rand(200, 30, generator=torch.Generator().manual_seed(0)) * 6.0
    step = deciding_step(distance, center=2.0, stay=8)
    margin = 2.0 - distance[torch.arange(200), step]
    assert torch.equal(settle_score(distance, center=2.0, stay=8), margin)
