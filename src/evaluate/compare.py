"""Task 6: score every trial from true positions (A), the real future (B) and the imagined future (C)."""

from collections import Counter

import torch
import torch.nn.functional as F

from dataset.torch_dataset import read_split, recovery_config
from dataset.trials import OFFSET, list_trials, load_trial_windows
from models.readout import Readout
from stl.score import deciding_step, settle_score
from trainers.conv_jepa import ConvJEPA, load_world_model
from trainers.readout import load_readout
from utils import save_results


def rollout_start(model: ConvJEPA, context: torch.Tensor) -> torch.Tensor:
    """The latent the rollout starts from: the student's layer-normed embedding of the context frames."""
    return F.layer_norm(model.encoder(context), (model.dim,))


def embed_trials(
    model: ConvJEPA, windows: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per trial: teacher embeddings of the real future, imagined embeddings from the rollout, and true e_y.

    Embeddings are [trials, horizon, dim] and e_y is [trials, horizon], all on device; step j is
    the frame j steps after the exit. The rollout sees only the context frames and the actions taken.
    """
    batch = {key: value.to(device) for key, value in windows.items()}
    with torch.no_grad():
        context, futures, taken, _ = model.split_batch(batch)
        real = model.encode_targets(futures)  # teacher embeddings of the real future, as in task 5
        imagined = model.rollout(rollout_start(model, context), taken)
    return real, imagined, batch["states"][:, model.ctx :, OFFSET]


def read_offsets(
    model: ConvJEPA, readout: Readout, windows: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True e_y over each trial's future, and the readout's e_y on the real (B) and imagined (C) future.

    Each is [trials, horizon]; step j is the frame j steps after the exit.
    """
    real, imagined, true = embed_trials(model, windows, device)
    with torch.no_grad():
        b = readout(real.flatten(0, 1)).view(real.shape[:2])
        c = readout(imagined.flatten(0, 1)).view(imagined.shape[:2])
    return true.cpu(), b.cpu(), c.cpu()


def score_trials(true: torch.Tensor, b: torch.Tensor, c: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
    """Per trial: scores A, B and C, the distance errors of B and C, and C's error at the step that decides A.

    Errors compare distances with the true distance capped at readout.target_clip, the cap the readout learned.
    """
    task = config["task"]
    distance = true.abs()
    capped = distance.clamp(max=config["readout"]["target_clip"])
    error_b, error_c = (b.abs() - capped).abs(), (c.abs() - capped).abs()
    step = deciding_step(distance, task["center"], task["stay"])
    return {
        "score_a": settle_score(distance, task["center"], task["stay"]),
        "score_b": settle_score(b.abs(), task["center"], task["stay"]),
        "score_c": settle_score(c.abs(), task["center"], task["stay"]),
        "error_b": error_b.mean(dim=1),
        "error_c": error_c.mean(dim=1),
        "deciding_step": step,
        "error_c_at_deciding": error_c.gather(1, step[:, None]).squeeze(1),
    }


def trial_records(trials: list[dict], scores: dict[str, torch.Tensor]) -> list[dict]:
    """One row per trial: where it comes from, its outcome, and its scores and errors."""
    rows = []
    for index, trial in enumerate(trials):
        row = {key: trial[key] for key in ("run", "seed", "exit_step", "outcome")}
        for name, values in scores.items():
            row[name] = values[index].item()
        rows.append(row)
    return rows


def count_verdicts(rows: list[dict], ratio: float) -> dict:
    """Wrong C verdicts in rows, split into missed failures and false alarms, and by where they come from.

    Sees badly: B is wrong too. Imagines badly: B is right. At deciding: C's error at the step that
    decides A is at least ratio times its average error.
    """
    counts = Counter()
    wrong_by_outcome = Counter()
    for row in rows:
        settled_a, settled_b, settled_c = (row[f"score_{x}"] >= 0 for x in "abc")
        counts["b_wrong"] += settled_b != settled_a
        if settled_c == settled_a:
            continue
        wrong_by_outcome[row["outcome"]] += 1
        counts["missed_failures" if settled_c else "false_alarms"] += 1
        if settled_b != settled_a:
            counts["sees_badly"] += 1
            continue
        counts["imagines_badly"] += 1
        counts["imagines_badly_at_deciding"] += row["error_c_at_deciding"] >= ratio * row["error_c"]
    wrong = counts["missed_failures"] + counts["false_alarms"]
    keys = ("missed_failures", "false_alarms", "sees_badly", "imagines_badly", "imagines_badly_at_deciding", "b_wrong")
    return {"trials": len(rows), "c_wrong": wrong, **{key: counts[key] for key in keys}, "c_wrong_by_outcome": dict(wrong_by_outcome)}


def summarize(rows: list[dict], config: dict) -> dict:
    """Verdict counts in the share of trials where C's average error is smallest, and in all trials."""
    settings = config["compare"]
    ranked = sorted(rows, key=lambda row: row["error_c"])
    accurate = ranked[: round(settings["accurate_share"] * len(rows))]
    return {
        "accurate": count_verdicts(accurate, settings["deciding_ratio"]),
        "accurate_max_error_c": accurate[-1]["error_c"],
        "all": count_verdicts(rows, settings["deciding_ratio"]),
    }


def compare_scores(config: dict) -> dict:
    """Task 6 on compare.split: score every trial, save the rows and the summary."""
    settings, cfg = config["compare"], recovery_config(config)
    trials = list_trials(read_split(cfg["dataset"]["split_file"])[settings["split"]], config["task"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    readout = load_readout(config, model.dim).to(device)
    scores = score_trials(*read_offsets(model, readout, load_trial_windows(trials, cfg), device), config)
    rows = trial_records(trials, scores)
    summary = summarize(rows, config)
    save_results(settings["trials_file"], settings["split"], rows)
    save_results(settings["results_file"], settings["split"], summary)
    return summary
