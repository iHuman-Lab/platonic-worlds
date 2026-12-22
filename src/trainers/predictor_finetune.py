"""Task 9B: fine-tune the predictor and action embedding of the frozen world model on cached exit trials."""

import json
from pathlib import Path

import torch

from dataset.torch_dataset import read_split
from evaluate.action_control import load_heads, roll_out
from evaluate.finetune_eval import apply_dynamics_state, evaluate_snapshot
from evaluate.readout_matrix import file_digest, head_target, margin_score, save_head, weights_digest
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model, world_model_config
from trainers.readout import fit_readout
from utils import save_results


def trial_tensors(config: dict, split: str) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Per trial of split: start latent, actions, teacher targets and offsets from the task 8 and 9A caches.

    Both caches must list the same trials in the same order; the trials are returned with the tensors.
    """
    cache = torch.load(config["readout_matrix"]["embeddings_file"], weights_only=False)
    inputs = torch.load(config["action_control"]["inputs_file"], weights_only=False)
    if cache["trials"][split] != inputs["trials"][split]:
        raise ValueError(f"The task 8 and 9A caches list different {split} trials")
    tensors = {
        "start": inputs["inputs"][split]["start"],
        "actions": inputs["inputs"][split]["actions"],
        "targets": cache["embeddings"][split]["recorded"],  # frozen teacher's embeddings of the real future
        "offset": cache["embeddings"][split]["offset"],
    }
    return tensors, cache["trials"][split]


def select_tracks(
    tensors: dict[str, torch.Tensor], trials: list[dict], episodes: list[dict]
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """The tensors and trials of the trials recorded on the given tracks, in their original order."""
    tracks = {(episode["run"], episode["seed"]) for episode in episodes}
    keep = [index for index, trial in enumerate(trials) if (trial["run"], trial["seed"]) in tracks]
    return {name: value[keep] for name, value in tensors.items()}, [trials[index] for index in keep]


def capped_targets(offset: torch.Tensor, config: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Training targets: margins of the offset capped at readout.target_clip [trials, horizon], and their robustness."""
    margins = head_target(offset, "margin", config)
    return margins, margin_score(margins, config)


def head_rollout(
    model: ConvJEPA, head: Readout, start: torch.Tensor, actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rolled-out latents [trials, horizon, dim] and the frozen head's margins on them [trials, horizon]."""
    rolled = model.rollout(start, actions)
    return rolled, head(rolled.flatten(0, 1)).view(rolled.shape[:2])


def jepa_loss(rolled: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean absolute gap between rolled-out latents and the frozen teacher's embeddings of the real future."""
    return (rolled - targets).abs().mean()


def margin_loss(margins: torch.Tensor, target_margins: torch.Tensor) -> torch.Tensor:
    """Mean absolute gap between the head's margins and the target margins, every future step."""
    return (margins - target_margins).abs().mean()


def robustness_loss(margins: torch.Tensor, target_score: torch.Tensor, config: dict) -> torch.Tensor:
    """Mean absolute gap between the reach-and-hold robustness of the head's margins and the target robustness."""
    return (margin_score(margins, config) - target_score).abs().mean()


def unfreeze_dynamics(model: ConvJEPA) -> ConvJEPA:
    """Let gradients reach the predictor and action embedding only; encoder, teacher and heads stay frozen."""
    model.pred.requires_grad_(True)
    model.act_embed.requires_grad_(True)
    return model


def fit_margin_readout(config: dict, latents: torch.Tensor, offset: torch.Tensor, device: torch.device) -> Readout:
    """Task 8's margin head recipe (seed random_state, noise readout.input_noise) on latents [trials, horizon, dim]."""
    labels = head_target(offset, "margin", config).flatten()
    return fit_readout(config, latents.flatten(0, 1), labels, device).requires_grad_(False)


def fit_inner_readout(config: dict, tensors: dict[str, torch.Tensor], device: torch.device) -> Readout:
    """The task 8 recorded-fitted margin head's recipe on these trials' recorded latents."""
    return fit_margin_readout(config, tensors["targets"], tensors["offset"], device)


def fresh_readout(
    config: dict, model: ConvJEPA, state: dict, train: dict[str, torch.Tensor], device: torch.device
) -> Readout:
    """A margin head fitted on the train rollouts of one predictor state, like task 8's rollout-fitted head."""
    model = apply_dynamics_state(model, state)
    rolled = roll_out(model, train["start"], train["actions"], config["readout_matrix"]["chunk_trials"], device)
    return fit_margin_readout(config, rolled, train["offset"], device)


def loss_terms(model: ConvJEPA, head: Readout, batch: dict[str, torch.Tensor], config: dict) -> dict[str, torch.Tensor]:
    """The three unweighted L1 terms of a batch: JEPA, per-step margin and reach-and-hold robustness, capped targets."""
    rolled, margins = head_rollout(model, head, batch["start"], batch["actions"])
    target_margins, target_score = capped_targets(batch["offset"], config)
    return {
        "jepa": jepa_loss(rolled, batch["targets"]),
        "margin": margin_loss(margins, target_margins),
        "robustness": robustness_loss(margins, target_score, config),
    }


def dynamics_gradient(model: ConvJEPA) -> torch.Tensor:
    """The current gradient over the predictor and action embedding, flattened into one vector."""
    parameters = [*model.pred.parameters(), *model.act_embed.parameters()]
    return torch.cat([parameter.grad.flatten() for parameter in parameters])


def dynamics_gradient_norm(model: ConvJEPA) -> float:
    """Norm of the current gradient over the predictor and action embedding together."""
    return dynamics_gradient(model).norm().item()


def gradient_shares(gradients: dict[str, torch.Tensor]) -> dict[str, float]:
    """Norm of each weighted term's gradient, its share of the summed gradient, and each auxiliary term's cosine with JEPA.

    A share is the term's projection onto the summed gradient over that gradient's squared norm: shares sum to one,
    and a negative share pulls against the update.
    """
    combined = sum(gradients.values())
    measured = {"combined_norm": combined.norm().item()}
    for name, gradient in gradients.items():
        measured[f"{name}_norm"] = gradient.norm().item()
        measured[f"{name}_share"] = (gradient @ combined / combined.norm() ** 2).item()
        if name != "jepa":
            measured[f"{name}_cosine_with_jepa"] = torch.nn.functional.cosine_similarity(gradient, gradients["jepa"], dim=0).item()
    return measured


def weighted_gradients(
    model: ConvJEPA, head: Readout, batch: dict[str, torch.Tensor], weights: dict[str, float], config: dict
) -> dict[str, float]:
    """Backpropagate each weighted term of a batch on its own and compare the gradients it gives the dynamics."""
    terms = loss_terms(model, head, batch, config)
    gradients = {}
    for name, weight in weights.items():
        model.zero_grad(set_to_none=True)
        (weight * terms[name]).backward(retain_graph=True)
        gradients[name] = dynamics_gradient(model).clone()
    model.zero_grad(set_to_none=True)
    return gradient_shares(gradients)


def term_gradient_norms(model: ConvJEPA, head: Readout, batch: dict[str, torch.Tensor], config: dict) -> dict[str, float]:
    """Each loss term's value and, backpropagated on its own, its gradient norm on the predictor and action embedding."""
    terms = loss_terms(model, head, batch, config)
    measured = {}
    for name, loss in terms.items():
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        measured[f"{name}_grad_norm"] = dynamics_gradient_norm(model)
        measured[f"{name}_value"] = loss.item()
    model.zero_grad(set_to_none=True)
    return measured


def fixed_batches(tensors: dict[str, torch.Tensor], config: dict, device: torch.device) -> list[dict[str, torch.Tensor]]:
    """scale_batches batches of batch_trials trials, drawn with random_state, for measuring gradients at fixed weights."""
    settings = config["predictor_finetune"]
    generator = torch.Generator().manual_seed(config["random_state"])
    batches = []
    for _ in range(settings["scale_batches"]):
        index = torch.randperm(len(tensors["start"]), generator=generator)[: settings["batch_trials"]]
        batches.append({key: value[index].to(device) for key, value in tensors.items()})
    return batches


def mean_measures(measures: list[dict[str, float]]) -> dict[str, float]:
    """The mean of every measure over batches."""
    means = {}
    for key in measures[0]:
        means[key] = sum(measure[key] for measure in measures) / len(measures)
    return means

def measure_gradient_scales(config: dict) -> dict:
    """At the task 4 weights, on inner_fit batches: each term's gradient norm and value, through the inner-fit readout."""
    settings = config["predictor_finetune"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = unfreeze_dynamics(load_world_model(config).to(device))
    tensors, trials = trial_tensors(config, config["readout_matrix"]["fit_split"])
    inner = read_split(settings["inner_split_file"], ("inner_fit", "inner_holdout"))
    fit, _ = select_tracks(tensors, trials, inner["inner_fit"])
    head = fit_inner_readout(config, fit, device)
    head_sha256 = save_head(head, Path(settings["inner_readout_file"]))
    before = weights_digest(model)
    batches = [term_gradient_norms(model, head, batch, config) for batch in fixed_batches(fit, config, device)]
    means = mean_measures(batches)
    results = {
        "inner_readout_sha256": head_sha256,
        "batches": batches,
        "mean": means,
        "grad_norm_ratio_to_jepa": {name: means[f"{name}_grad_norm"] / means["jepa_grad_norm"] for name in ("margin", "robustness")},
        "weights_unchanged": weights_digest(model) == before,
    }
    save_results(settings["results_file"], "gradient_scales", results)
    return results


def batch_schedule(trials: int, size: int, updates: int, seed: int) -> list[torch.Tensor]:
    """Trial indices of every update: shuffled passes over the trials, cut into batches; the same for every condition."""
    generator = torch.Generator().manual_seed(seed)
    passes = -(-updates * size // trials)  # enough whole passes to fill every update
    order = torch.cat([torch.randperm(trials, generator=generator) for _ in range(passes)])
    return list(order[: updates * size].split(size))


def run_seeds(config: dict) -> list[int]:
    """The seeds every fine-tuning setting is run with: random_state, then task 8's repeat seeds."""
    return [config["random_state"], *config["readout_matrix"]["repeat_seeds"]]


def lr_runs(config: dict) -> list[dict]:
    """JEPA-only runs at every rate of lr_grid, for every seed: the rate is chosen before any auxiliary weight."""
    weights = {"jepa": config["predictor_finetune"]["jepa_weight"]}
    runs = []
    for lr in config["predictor_finetune"]["lr_grid"]:
        for seed in run_seeds(config):
            runs.append({"setting": f"jepa_lr{lr}", "weights": weights, "lr": lr, "seed": seed})
    return runs


def selection_runs(config: dict) -> list[dict]:
    """Every selection run at the chosen rate: JEPA only, then each auxiliary weight of each term alone, for every seed."""
    settings = config["predictor_finetune"]
    jepa = {"jepa": settings["jepa_weight"]}
    weightings = {"jepa": jepa}
    for term, grid in settings["weight_grid"].items():
        for weight in grid:
            weightings[f"{term}_{weight}"] = {**jepa, term: weight}
    return seeded_runs(weightings, config)


def seeded_runs(weightings: dict[str, dict[str, float]], config: dict) -> list[dict]:
    """One run per setting and seed, all at predictor_finetune.lr."""
    runs = []
    for name, weights in weightings.items():
        for seed in run_seeds(config):
            runs.append({"setting": name, "weights": weights, "lr": config["predictor_finetune"]["lr"], "seed": seed})
    return runs


def check_chosen_weights(config: dict) -> None:
    """Raise if predictor_finetune.chosen_weights differ from the weights saved in selection_choice."""
    settings = config["predictor_finetune"]
    with Path(settings["results_file"]).open() as results_file:
        chosen = json.load(results_file)["selection_choice"]["chosen"]
    saved = {term: choice["weight"] for term, choice in chosen.items()}
    if saved != settings["chosen_weights"]:
        raise ValueError(f"chosen_weights {settings['chosen_weights']} differ from selection_choice {saved}")


def comparison_runs(config: dict) -> list[dict]:
    """Every comparison run: JEPA only, each chosen auxiliary weight alone, then both chosen weights unchanged, for every seed."""
    settings = config["predictor_finetune"]
    jepa = {"jepa": settings["jepa_weight"]}
    chosen = settings["chosen_weights"]
    weightings = {
        "jepa": jepa,
        "margin": {**jepa, "margin": chosen["margin"]},
        "robustness": {**jepa, "robustness": chosen["robustness"]},
        "both": {**jepa, **chosen},
    }
    return seeded_runs(weightings, config)


def dynamics_optimizer(model: ConvJEPA, config: dict, lr: float) -> torch.optim.Optimizer:
    """AdamW over the predictor and action embedding only, at rate lr with task 4's weight decay."""
    parameters = [*model.pred.parameters(), *model.act_embed.parameters()]
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=world_model_config(config)["conv_jepa_weight_decay"])


def dynamics_state(model: ConvJEPA) -> dict[str, dict[str, torch.Tensor]]:
    """A CPU copy of the predictor and action embedding weights."""
    state = {}
    for name, module in (("pred", model.pred), ("act_embed", model.act_embed)):
        state[name] = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
    return state


def train_step(
    model: ConvJEPA, head: Readout, batch: dict[str, torch.Tensor], weights: dict[str, float],
    optimizer: torch.optim.Optimizer, config: dict,
) -> dict[str, float]:
    """One update on the weighted sum of the loss terms named in weights; returns every term's value."""
    terms = loss_terms(model, head, batch, config)
    loss = sum(weight * terms[name] for name, weight in weights.items())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return {name: value.item() for name, value in terms.items()}


def frozen_digests(model: ConvJEPA, head: Readout) -> dict[str, str]:
    """Hashes of every part that must not change while the predictor and action embedding learn."""
    parts = {"encoder": model.encoder, "target": model.target, "constraint_head": model.constraint_head, "readout": head}
    return {name: weights_digest(module) for name, module in parts.items()}


def fine_tune(
    config: dict, tensors: dict[str, torch.Tensor], head: Readout, weights: dict[str, float], lr: float, seed: int,
    snapshots: list[int], device: torch.device,
) -> dict:
    """From the task 4 weights, update the predictor and action embedding; snapshot them at the given update counts."""
    model = unfreeze_dynamics(load_world_model(config).to(device))
    optimizer = dynamics_optimizer(model, config, lr)
    before = frozen_digests(model, head)
    schedule = batch_schedule(len(tensors["start"]), config["predictor_finetune"]["batch_trials"], max(snapshots), seed)
    saved, history = {}, []
    for update, index in enumerate(schedule, start=1):
        history.append(train_step(model, head, {key: value[index].to(device) for key, value in tensors.items()}, weights, optimizer, config))
        if update in snapshots:
            saved[update] = dynamics_state(model)
    return {"snapshots": saved, "history": history, "frozen_unchanged": frozen_digests(model, head) == before}


def window_means(history: list[dict[str, float]], snapshots: list[int]) -> dict[int, dict[str, float]]:
    """Per snapshot, the mean of each training term over the updates since the previous snapshot."""
    means, start = {}, 0
    for update in sorted(snapshots):
        window = history[start:update]
        totals = dict.fromkeys(window[0], 0.0)
        for step in window:
            for name, value in step.items():
                totals[name] += value
        means[update] = {name: total / len(window) for name, total in totals.items()}
        start = update
    return means


def selection_run(
    config: dict, run: dict, fit: dict[str, torch.Tensor], holdout: dict[str, torch.Tensor], holdout_trials: list[dict],
    head: Readout, device: torch.device,
) -> dict:
    """Train one selection run on inner_fit; evaluate every snapshot on inner_holdout through the inner readout."""
    snapshots = config["predictor_finetune"]["snapshot_updates"]
    trained = fine_tune(config, fit, head, run["weights"], run["lr"], run["seed"], snapshots, device)
    training = window_means(trained["history"], snapshots)
    model = load_world_model(config).to(device)
    evaluated = {}
    for update, state in trained["snapshots"].items():
        result, _ = evaluate_snapshot(config, model, state, {"inner": head}, holdout, holdout_trials, device)
        evaluated[update] = {"training_terms": training[update], **result}
    return {**run, "frozen_unchanged": trained["frozen_unchanged"], "snapshots": evaluated}


def setting_means(runs: list[dict], budget: str) -> dict[str, float]:
    """Per setting, the mean over seeds of the inner readout's within-mode AUROC on inner_holdout at the budget snapshot."""
    values = {}
    for run in runs:
        values.setdefault(run["setting"], []).append(run["snapshots"][budget]["readers"]["inner"]["auroc_within_mode"])
    return {name: sum(seeds) / len(seeds) for name, seeds in values.items()}


def choose_weights(results: dict, config: dict) -> dict:
    """Per auxiliary term, the grid weight with the highest mean within-mode AUROC at the budget; ties go to the smaller.

    results is the saved selection_weights section, so snapshot keys are strings; a pick at either end of its grid is flagged.
    """
    settings = config["predictor_finetune"]
    budget = str(max(settings["snapshot_updates"]))
    means = setting_means(results["runs"], budget)
    chosen = {}
    for term, grid in settings["weight_grid"].items():
        best = None
        for weight in sorted(grid):
            if best is None or means[f"{term}_{weight}"] > means[f"{term}_{best}"]:
                best = weight
        chosen[term] = {
            "weight": best,
            "at_grid_edge": best in (min(grid), max(grid)),
            "mean_auroc_within_mode": {str(weight): means[f"{term}_{weight}"] for weight in grid},
        }
    return {"budget": int(budget), "jepa_mean_auroc_within_mode": means["jepa"], "chosen": chosen}

def inner_inputs(config: dict, device: torch.device) -> tuple[dict, dict, list[dict], Readout]:
    """inner_fit and inner_holdout tensors, holdout trials, and the inner readout checked against its saved hash."""
    settings = config["predictor_finetune"]
    tensors, trials = trial_tensors(config, config["readout_matrix"]["fit_split"])
    inner = read_split(settings["inner_split_file"], ("inner_fit", "inner_holdout"))
    fit, _ = select_tracks(tensors, trials, inner["inner_fit"])
    holdout, holdout_trials = select_tracks(tensors, trials, inner["inner_holdout"])
    with Path(settings["results_file"]).open() as results_file:
        saved = json.load(results_file)["gradient_scales"]["inner_readout_sha256"]
    if file_digest(settings["inner_readout_file"]) != saved:
        raise ValueError(f"{settings['inner_readout_file']} does not match the hash saved with the gradient scales")
    head = Readout(fit["start"].shape[-1], config["readout"]["hidden"])
    head.load_state_dict(torch.load(settings["inner_readout_file"], map_location="cpu"))
    return fit, holdout, holdout_trials, head.to(device).requires_grad_(False)


STAGES = {"lr": lr_runs, "weights": selection_runs}


def run_selection_stage(config: dict, stage: str) -> dict:
    """Train every run of a stage on inner_fit and evaluate it, and the task 4 baseline, on inner_holdout; saved apart."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit, holdout, holdout_trials, head = inner_inputs(config, device)
    model = load_world_model(config).to(device)
    baseline, _ = evaluate_snapshot(config, model, dynamics_state(model), {"inner": head}, holdout, holdout_trials, device)
    runs = [selection_run(config, run, fit, holdout, holdout_trials, head, device) for run in STAGES[stage](config)]
    results = {"baseline": baseline, "runs": runs}
    save_results(config["predictor_finetune"]["results_file"], f"selection_{stage}", results)
    return results


def record_weight_choice(config: dict) -> dict:
    """Choose each auxiliary weight from the saved selection_weights section and save the choice as selection_choice."""
    path = config["predictor_finetune"]["results_file"]
    with Path(path).open() as results_file:
        choice = choose_weights(json.load(results_file)["selection_weights"], config)
    save_results(path, "selection_choice", choice)
    return choice


def comparison_file(config: dict, run: dict) -> Path:
    """Where the final dynamics weights of one comparison run are saved."""
    return Path(config["predictor_finetune"]["comparison_dir"]) / f"{run['setting']}_seed{run['seed']}.pt"


def save_new_state(state: dict, path: Path) -> str:
    """Save weights to a file that must not exist yet, and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as state_file:
        torch.save(state, state_file)
    return file_digest(str(path))


def train_comparison(config: dict) -> list[dict]:
    """Train every comparison run on all train trials through the task 8 seed head; save each final state and its record."""
    settings = config["predictor_finetune"]
    check_chosen_weights(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors, _ = trial_tensors(config, config["readout_matrix"]["fit_split"])
    head = load_heads(config, tensors["start"].shape[-1])[config["random_state"]]["recorded"].to(device).requires_grad_(False)
    budget = max(settings["snapshot_updates"])
    records = []
    for run in comparison_runs(config):
        trained = fine_tune(config, tensors, head, run["weights"], run["lr"], run["seed"], [budget], device)
        path = comparison_file(config, run)
        records.append({
            **run,
            "frozen_unchanged": trained["frozen_unchanged"],
            "training_terms": window_means(trained["history"], settings["snapshot_updates"]),
            "state_file": str(path),
            "state_sha256": save_new_state(trained["snapshots"][budget], path),
        })
    save_results(settings["results_file"], "comparison_training", {"trials": len(tensors["start"]), "runs": records})
    return records


def load_comparison_state(record: dict) -> dict:
    """The saved dynamics weights of one comparison run, refused if the file's hash differs from its training record."""
    if file_digest(record["state_file"]) != record["state_sha256"]:
        raise ValueError(f"{record['state_file']} does not match the hash saved when it was trained")
    return torch.load(record["state_file"], map_location="cpu")


def gradient_contributions(config: dict) -> dict:
    """Each weighted objective's gradient contribution per condition: at the task 4 weights, and at every run's final weights."""
    settings = config["predictor_finetune"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors, _ = trial_tensors(config, config["readout_matrix"]["fit_split"])
    head = load_heads(config, tensors["start"].shape[-1])[config["random_state"]]["recorded"].to(device).requires_grad_(False)
    batches = fixed_batches(tensors, config, device)
    model = unfreeze_dynamics(load_world_model(config).to(device))
    task4 = {}
    for run in comparison_runs(config):
        task4[run["setting"]] = mean_measures([weighted_gradients(model, head, batch, run["weights"], config) for batch in batches])
    with Path(settings["results_file"]).open() as results_file:
        records = json.load(results_file)["comparison_training"]["runs"]
    final = []
    for record in records:
        apply_dynamics_state(model, load_comparison_state(record))
        measures = [weighted_gradients(model, head, batch, record["weights"], config) for batch in batches]
        final.append({"setting": record["setting"], "seed": record["seed"], **mean_measures(measures)})
    results = {"batches": len(batches), "batch_trials": settings["batch_trials"], "task4": task4, "final": final}
    save_results(settings["results_file"], "comparison_gradients", results)
    return results
