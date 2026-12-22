"""Task 9B: evaluate one predictor state, rolling out cached starts and actions and reading the rollouts with readouts."""

import torch

from evaluate.action_control import mode_derangement, pair_distance, roll_out
from evaluate.readout_matrix import auroc, evaluate_cell, margin_score, mode_codes, read_margins, within_group_auroc
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA


def apply_dynamics_state(model: ConvJEPA, state: dict[str, dict[str, torch.Tensor]]) -> ConvJEPA:
    """Put a snapshot's predictor and action embedding weights into the model."""
    model.pred.load_state_dict(state["pred"])
    model.act_embed.load_state_dict(state["act_embed"])
    return model


def reader_metrics(
    reader: Readout, rolled: torch.Tensor, offset: torch.Tensor, trials: list[dict], config: dict, device: torch.device
) -> tuple[dict, torch.Tensor]:
    """Task 8 metrics of one readout on rolled-out latents against raw physical robustness, with AUROC overall and within mode."""
    margins = read_margins(reader, rolled, "margin", config, device)
    metrics, scores = evaluate_cell(offset, margins, trials, config)
    settled = margin_score(config["task"]["center"] - offset.abs(), config) >= 0
    metrics["auroc"] = auroc(settled, scores)
    metrics["auroc_within_mode"] = within_group_auroc(settled, scores, mode_codes(trials))
    return metrics, scores


def evaluate_snapshot(
    config: dict, model: ConvJEPA, state: dict, readers: dict[str, Readout], tensors: dict[str, torch.Tensor],
    trials: list[dict], device: torch.device,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Roll out with a snapshot's dynamics; latent error and contraction by horizon, and every reader's metrics and scores."""
    model = apply_dynamics_state(model, state)
    rolled = roll_out(model, tensors["start"], tensors["actions"], config["readout_matrix"]["chunk_trials"], device)
    pairs = mode_derangement(trials, torch.Generator().manual_seed(config["random_state"]))
    result = {
        "latent_error_by_horizon": (rolled - tensors["targets"]).abs().mean(dim=(0, 2)).tolist(),
        "contraction": {"rollout": pair_distance(rolled[pairs], rolled), "recorded": pair_distance(tensors["targets"][pairs], tensors["targets"])},
        "readers": {},
    }
    scores = {}
    for name, reader in readers.items():
        result["readers"][name], scores[name] = reader_metrics(reader, rolled, tensors["offset"], trials, config, device)
    return result, scores


def read_traces(
    readers: dict[str, Readout], embeddings: torch.Tensor, config: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Per-step margins [trials, horizon] that every reader reads from embeddings [trials, horizon, dim], on the CPU."""
    traces = {}
    for name, reader in readers.items():
        traces[name] = read_margins(reader, embeddings, config["action_control"]["target"], config, device)
    return traces
