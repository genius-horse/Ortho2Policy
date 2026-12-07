"""Offline counterfactual value supervision for V0 computation allocation."""

import torch
from torch import nn


class ComputationValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def decision_features(
        observation: torch.Tensor,
        proposal: torch.Tensor,
        fine_clean: torch.Tensor,
        phase: int,
        coarse_steps: int,
        logsnr: torch.Tensor) -> torch.Tensor:
    batch_size = proposal.shape[0]
    if fine_clean is None:
        fine_clean = torch.zeros_like(proposal)
    logsnr = torch.as_tensor(logsnr, device=proposal.device, dtype=proposal.dtype)
    scalars = torch.stack((
        proposal.new_full((), float(phase)),
        proposal.new_full((), float(coarse_steps)),
        logsnr.reshape(()),
    )).expand(batch_size, -1)
    return torch.cat((
        observation.reshape(batch_size, -1),
        proposal.reshape(batch_size, -1),
        fine_clean.reshape(batch_size, -1),
        scalars), dim=1)


def executed_action_risk(
        predicted: torch.Tensor, target: torch.Tensor,
        start: int, count: int) -> torch.Tensor:
    return (predicted[:, start:start + count] - target[:, start:start + count]).square().mean((1, 2))


def choose_coarse_continuation(costs: torch.Tensor, price: float) -> torch.Tensor:
    """Choose another coarse evaluation iff its predicted cost-to-go is lower."""
    switch = torch.minimum(costs[:, 0] + 2 * price, costs[:, 1] + 3 * price)
    continue_coarse = torch.minimum(costs[:, 2] + 3 * price, costs[:, 3] + 4 * price)
    return continue_coarse < switch


def choose_fine_continuation(costs: torch.Tensor, price: float) -> torch.Tensor:
    return costs[:, 1] + price < costs[:, 0]
