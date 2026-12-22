"""Check reach-and-hold timing on traces small enough to work out by hand."""

import pytest
import torch

from stl.score import reach_hold_score, reach_hold_step

DEADLINE, HOLD = 22, 8  # CarRacing: 30 future steps, nine samples span 0.48 s at 0.06 s per step
BOUNDS = [(22, 8), (8, 2), (20, 8), (1, 0), (30, 0), (1, 29), (5, 4)]  # (deadline, hold) on 30 steps
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def reference_step(row: list[float], deadline: int, hold: int) -> int:
    """Deciding index straight from the formula with plain loops: earliest best start, earliest minimum."""
    best_value, best_index = float("-inf"), 0
    for start in range(deadline):  # zero-based start of every allowed stretch
        low = start
        for index in range(start, start + hold + 1):
            if row[index] < row[low]:
                low = index
        if row[low] > best_value:
            best_value, best_index = row[low], low
    return best_index


def random_batches() -> list[torch.Tensor]:
    """Smooth values, and small integers so that ties are common."""
    gen = torch.Generator().manual_seed(4)
    smooth = torch.randn(100, 30, generator=gen, dtype=torch.float64)
    ties = torch.randint(-2, 3, (100, 30), generator=gen).to(torch.float64)
    return [smooth, ties]


def trace(*runs: tuple[float, int]) -> torch.Tensor:
    """One trace as a batch of one, built from (value, count) runs."""
    return torch.cat([torch.full((count,), value) for value, count in runs])[None]


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        (((-1.0, 21), (1.0, 9)), 1.0),  # the good stretch starts at step 22, the last allowed start
        (((-1.0, 21), (0.0, 9)), 0.0),  # exactly on the line counts as satisfied
        (((-1.0, 22), (1.0, 8)), -1.0),  # one step too late: every allowed stretch holds a -1
    ],
)
def test_the_last_allowed_start_counts_and_one_later_does_not(runs: tuple, expected: float) -> None:
    assert reach_hold_score(trace(*runs), DEADLINE, HOLD).item() == expected


@pytest.mark.parametrize(("deadline", "expected"), [(5, -0.5), (10, -0.5), (11, 1.0)])
def test_a_good_stretch_after_the_deadline_is_ignored(deadline: int, expected: float) -> None:
    margin = trace((-0.5, 10), (1.0, 20))  # good from step 11 on
    assert reach_hold_score(margin, deadline, hold=2).item() == expected


def test_deadline_one_is_the_worst_of_the_first_stretch() -> None:
    margin = torch.randn(50, 30, generator=torch.Generator().manual_seed(1))
    assert torch.equal(reach_hold_score(margin, 1, HOLD), margin[:, : HOLD + 1].min(dim=1).values)


def test_hold_zero_is_the_best_sample_before_the_deadline() -> None:
    margin = torch.randn(50, 30, generator=torch.Generator().manual_seed(2))
    assert torch.equal(reach_hold_score(margin, DEADLINE, 0), margin[:, :DEADLINE].max(dim=1).values)


def test_a_one_sample_trace_scores_its_only_margin() -> None:
    assert reach_hold_score(torch.tensor([[-0.3]]), 1, 0).tolist() == [pytest.approx(-0.3)]


def test_equal_samples_pick_the_first_start_and_first_minimum() -> None:
    assert reach_hold_step(torch.full((3, 30), 0.5), DEADLINE, HOLD).tolist() == [0, 0, 0]


def test_samples_after_the_last_stretch_change_nothing() -> None:
    margin = torch.randn(50, 30, generator=torch.Generator().manual_seed(3))
    changed = margin.clone()
    changed[:, 10 + 3 :] = 100.0  # beyond deadline + hold
    assert torch.equal(reach_hold_score(changed, 10, 3), reach_hold_score(margin, 10, 3))
    assert torch.equal(reach_hold_step(changed, 10, 3), reach_hold_step(margin, 10, 3))


@pytest.mark.parametrize(("deadline", "hold"), [(0, 8), (22, -1), (23, 8)])
def test_bounds_outside_the_trace_are_rejected(deadline: int, hold: int) -> None:
    with pytest.raises(ValueError):
        reach_hold_score(torch.zeros(2, 30), deadline, hold)


@pytest.mark.parametrize(("deadline", "hold"), BOUNDS)
def test_score_and_step_match_the_loop_reference(deadline: int, hold: int) -> None:
    for margin in random_batches():
        expected = [reference_step(row, deadline, hold) for row in margin.tolist()]
        assert reach_hold_step(margin, deadline, hold).tolist() == expected
        assert torch.equal(reach_hold_score(margin, deadline, hold), margin[torch.arange(100), expected])


@pytest.mark.parametrize(("deadline", "hold"), BOUNDS)
def test_only_the_reference_sample_gets_the_gradient(deadline: int, hold: int) -> None:
    for values in random_batches():
        margin = values.clone().requires_grad_(True)
        reach_hold_score(margin, deadline, hold).sum().backward()
        expected = torch.zeros_like(values)
        expected[torch.arange(100), [reference_step(row, deadline, hold) for row in values.tolist()]] = 1.0
        assert torch.equal(margin.grad, expected)
        assert not margin.grad[:, deadline + hold :].any()  # nothing after the last stretch


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_and_device_are_kept(device: str, dtype: torch.dtype) -> None:
    margin = torch.randn(4, 30, dtype=dtype, device=device)
    score = reach_hold_score(margin, DEADLINE, HOLD)
    assert (score.dtype, score.device, score.shape) == (dtype, margin.device, (4,))


def test_the_gradient_reaches_the_input_of_a_predicted_margin() -> None:
    torch.manual_seed(5)
    readout = torch.nn.Linear(16, 1)
    embeddings = torch.randn(8, 30, 16, requires_grad=True)
    margin = readout(embeddings).squeeze(-1)
    step = reach_hold_step(margin.detach(), DEADLINE, HOLD)
    reach_hold_score(margin, DEADLINE, HOLD).sum().backward()
    expected = torch.zeros(8, 30, 16)
    expected[torch.arange(8), step] = readout.weight.detach()[0]  # d margin / d embedding at the deciding step
    assert torch.equal(embeddings.grad, expected)
    assert readout.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("deadline", "hold", "expected"),
    [
        (8, 2, [1.2, -0.4]),  # quick and short: A's burst fits, B starts too late
        (20, 8, [-0.4, 0.8]),  # slower but longer: only B holds nine samples
    ],
)
def test_the_requirement_alone_decides_which_trace_wins(deadline: int, hold: int, expected: list) -> None:
    a = trace((-0.4, 2), (1.2, 4), (-0.4, 24))  # +1.2 on steps 3-6
    b = trace((-0.4, 11), (0.8, 13), (-0.4, 6))  # +0.8 on steps 12-24
    scores = reach_hold_score(torch.cat([a, b]), deadline, hold)
    assert torch.equal(scores, torch.tensor(expected))
