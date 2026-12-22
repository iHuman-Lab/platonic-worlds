import torch
from torch import nn


class Readout(nn.Module):
    """Small network that reads one number, the signed distance e_y, from an embedding."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """[N, dim] embeddings -> [N] predicted e_y."""
        return self.net(z).squeeze(-1)
