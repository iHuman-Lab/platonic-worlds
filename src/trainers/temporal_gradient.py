"""Task 9A: does the temporal loss alone send a gradient to the predictor and action embedding? No optimizer step."""

import math

import torch

from evaluate.action_control import load_heads
from evaluate.readout_matrix import margin_score, weights_digest
from stl.score import reach_hold_step
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model
from trainers.predictor_finetune import head_rollout, robustness_loss, unfreeze_dynamics
from utils import save_results


def sample_batch(settled: torch.Tensor, size: int, generator: torch.Generator) -> torch.Tensor:
    """Indices of size trials drawn without replacement; raises unless both settled and failed trials are in it."""
    batch = torch.randperm(len(settled), generator=generator)[:size]
    if settled[batch].all() or not settled[batch].any():
        raise ValueError("A gradient batch needs both settled and failed trials")
    return batch


def no_gradients(modules: list[torch.nn.Module]) -> bool:
    """Whether no parameter of any of the modules received a gradient."""
    for module in modules:
        for parameter in module.parameters():
            if parameter.grad is not None:
                return False
    return True


def gradient_report(model: ConvJEPA, head: Readout, rolled: torch.Tensor, margins: torch.Tensor, config: dict) -> dict:
    """Gradient norms of the predictor and action embedding, and which trials and future steps got a gradient."""
    norms = {}
    for name, module in (("pred", model.pred), ("act_embed", model.act_embed)):
        gradient = torch.cat([parameter.grad.flatten() for parameter in module.parameters()])
        norms[name] = gradient.norm().item()
    reached = rolled.grad.abs().sum(dim=-1) > 0  # [trials, horizon]: did this step's latent get a gradient
    deciding = torch.nn.functional.one_hot(reach_hold_index(margins.detach(), config), margins.shape[1]).bool()
    frozen = [model.encoder, model.target, model.constraint_head, head]
    return {
        "grad_norm": norms,
        "finite": all(math.isfinite(value) for value in norms.values()),
        "trials_with_gradient": reached.any(dim=1).double().mean().item(),
        "steps_per_trial": reached.sum(dim=1).unique().tolist(),
        "gradient_at_deciding_step": torch.equal(reached, deciding),
        "steps_hit": reached.sum(dim=0).tolist(),  # per future step 1..horizon, trials whose latent got a gradient
        "frozen_grads_none": no_gradients(frozen),
    }


def reach_hold_index(margins: torch.Tensor, config: dict) -> torch.Tensor:
    """The deciding future step of each margin trace under the configured deadline and hold."""
    return reach_hold_step(margins, config["readout_matrix"]["deadline"], config["task"]["stay"])


def check_temporal_gradient(config: dict) -> dict:
    """Backward the temporal loss alone through both random_state heads on train batches; no optimizer; saved."""
    settings = config["temporal_gradient"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = unfreeze_dynamics(load_world_model(config).to(device))
    heads = {fitted: head.to(device) for fitted, head in load_heads(config, model.dim)[config["random_state"]].items()}
    saved = torch.load(config["action_control"]["inputs_file"], weights_only=False)
    cache = torch.load(config["readout_matrix"]["embeddings_file"], weights_only=False)
    split = config["readout_matrix"]["fit_split"]
    inputs = {key: value.to(device) for key, value in saved["inputs"][split].items()}
    true = margin_score(config["task"]["center"] - cache["embeddings"][split]["offset"].abs(), config).to(device)
    before = {"model": weights_digest(model), **{fitted: weights_digest(head) for fitted, head in heads.items()}}
    generator = torch.Generator().manual_seed(config["random_state"])
    reports = {fitted: [] for fitted in heads}
    for _ in range(settings["batches"]):
        batch = sample_batch((true >= 0).cpu(), settings["batch_trials"], generator).to(device)
        for fitted, head in heads.items():
            model.zero_grad(set_to_none=True)
            rolled, margins = head_rollout(model, head, inputs["start"][batch], inputs["actions"][batch])
            rolled.retain_grad()  # so the report can see which future steps got a gradient
            loss = robustness_loss(margins, true[batch], config)
            loss.backward()
            reports[fitted].append({"loss": loss.item(), "settled": int((true[batch] >= 0).sum()), **gradient_report(model, head, rolled, margins, config)})
    after = {"model": weights_digest(model), **{fitted: weights_digest(head) for fitted, head in heads.items()}}
    results = {"batches": reports, "weights_unchanged": before == after}
    save_results(config["action_control"]["results_file"], "gradient", results)
    return results
