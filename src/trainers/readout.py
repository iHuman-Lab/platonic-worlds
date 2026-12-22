from pathlib import Path

import torch
import torch.nn.functional as F
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
from torch.utils.data import DataLoader

from dataset.torch_dataset import recovery_loaders
from dataset.trials import OFFSET
from models.readout import Readout
from trainers.conv_jepa import ConvJEPA, load_world_model
from utils import save_results


def frame_stack_config(config: dict) -> dict:
    """The config with recovery windows as long as the encoder's input, so each window is one frame stack."""
    data = {**config["recovery_data"], "window_length": config["conv_jepa_frames"]}
    return {**config, "recovery_data": data}


def embed_windows(
    model: ConvJEPA, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher embeddings of every frame stack in loader, normalised as in task 4, and e_y at each stack's last frame."""
    embeddings, offsets = [], []
    with torch.no_grad():
        for batch in loader:
            frames = batch["images"].squeeze(2).to(device)  # [B, ctx, S, S]
            z = F.layer_norm(model.target(frames), (model.dim,))
            embeddings.append(z.cpu())
            offsets.append(batch["states"][:, -1, OFFSET])
    return torch.cat(embeddings), torch.cat(offsets)


def fit_readout(config: dict, z: torch.Tensor, target: torch.Tensor, device: torch.device) -> Readout:
    """Train the readout on embeddings z to predict target as given, for a fixed number of epochs.

    Each mini-batch gets fresh noise of std readout.input_noise, then the layer norm again, so the
    readout does not depend on directions that a small error in an imagined embedding would change.
    """
    cfg = config["readout"]
    torch.manual_seed(config["random_state"])
    readout = Readout(z.shape[1], cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(readout.parameters(), lr=cfg["lr"])
    z, target = z.to(device), target.to(device)
    for _ in range(cfg["epochs"]):
        for index in torch.randperm(len(z), device=device).split(cfg["batch_size"]):
            noisy = F.layer_norm(z[index] + cfg["input_noise"] * torch.randn_like(z[index]), (z.shape[1],))
            loss = F.mse_loss(readout(noisy), target[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return readout.eval()


def errors(predicted: torch.Tensor, e_y: torch.Tensor) -> dict[str, float]:
    """Average and root-mean-square distance error."""
    gap = predicted - e_y
    return {"mean_abs": gap.abs().mean().item(), "rms": gap.pow(2).mean().sqrt().item()}


def evaluate_readout(
    readout: Readout,
    z: torch.Tensor,
    e_y: torch.Tensor,
    train_mean: float,
    center: float,
    device: torch.device,
) -> dict:
    """Errors of the readout and of always guessing the train mean, on all stacks and on those inside the road.

    Off the road the target was capped in training, so there it reports how often the readout
    still puts the car outside the center zone, which is all the score needs from those frames.
    """
    with torch.no_grad():
        predicted = readout(z.to(device)).cpu()
    guess = torch.full_like(e_y, train_mean)
    in_road = e_y.abs() <= TRACK_WIDTH
    outside = predicted[~in_road].abs() > center
    return {
        "stacks": len(e_y),
        "in_road_share": in_road.float().mean().item(),
        "readout": errors(predicted, e_y),
        "mean_guess": errors(guess, e_y),
        "readout_in_road": errors(predicted[in_road], e_y[in_road]),
        "mean_guess_in_road": errors(guess[in_road], e_y[in_road]),
        "off_road_outside_center": outside.float().mean().item(),
    }


def train_readout(config: dict) -> dict:
    """Task 5: fit the readout on frozen teacher embeddings of the train split and save its train and val errors."""
    cfg = config["readout"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    # Unshuffled train order, so the seeded mini-batches in fit_readout repeat every run
    loaders = recovery_loaders(frame_stack_config(config), shuffle_train=False)
    data = {name: embed_windows(model, loader, device) for name, loader in loaders.items()}
    z, e_y = data["train"]
    clip = cfg["target_clip"]
    readout = fit_readout(config, z, e_y.clamp(-clip, clip), device)  # capped at the road half-width
    train_mean = e_y.mean().item()
    center = config["task"]["center"]
    results = {
        name: evaluate_readout(readout, z, e_y, train_mean, center, device) for name, (z, e_y) in data.items()
    }
    Path(cfg["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(readout.state_dict(), cfg["checkpoint"])
    save_results(cfg["results_file"], "task5", results)
    return results


def load_readout(config: dict, dim: int) -> Readout:
    """The task 5 readout with its saved weights, frozen."""
    readout = Readout(dim, config["readout"]["hidden"])
    readout.load_state_dict(torch.load(config["readout"]["checkpoint"], map_location="cpu"))
    return readout.eval().requires_grad_(False)
