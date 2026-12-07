"""Observation-conditioned orthogonal coordinates and supervised halting."""

import torch
from torch import nn


class ObservationBasis(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        basis = torch.tensor([
            [-3.0 / 20 ** 0.5, 0.5, -1.0 / 20 ** 0.5],
            [-1.0 / 20 ** 0.5, -0.5, 3.0 / 20 ** 0.5],
            [1.0 / 20 ** 0.5, -0.5, -3.0 / 20 ** 0.5],
            [3.0 / 20 ** 0.5, 0.5, 1.0 / 20 ** 0.5],
        ])
        self.register_buffer("zero_mean_basis", basis)
        self.register_buffer("initial_direction", torch.tensor([1.0, 0.0, 0.0]))
        self.fixed_initial = False

    def forward(self, observation):
        if self.fixed_initial:
            shape = self.zero_mean_basis[:, 0].expand(len(observation), -1)
            return torch.stack((torch.full_like(shape, 0.5), shape), dim=-1)
        direction = self.network(observation.flatten(1)) + self.initial_direction
        length = direction.norm(dim=-1, keepdim=True)
        # Only a numerical singularity fallback, not a task-dependent gate.
        direction = torch.where(length > 1e-8, direction, self.initial_direction)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        shape = torch.einsum("tk,bk->bt", self.zero_mean_basis, direction)
        return torch.stack((torch.full_like(shape, 0.5), shape), dim=-1)


def encode_action(action, basis):
    return torch.einsum("btd,btk->bkd", action, basis)


def decode_action(coefficients, basis):
    return torch.einsum("bkd,btk->btd", coefficients, basis)


def projection_errors(action, proposal, basis):
    projected = decode_action(encode_action(action, basis), basis)
    fitting = (proposal - projected).square().mean((1, 2))
    omitted = (action - projected).square().mean((1, 2))
    return fitting, omitted


class ContinuationNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features).squeeze(-1)


def route_probabilities(coarse_logits, fine1_logits, fine2_logits):
    p, q1, q2 = (x.sigmoid() for x in (coarse_logits, fine1_logits, fine2_logits))
    return torch.stack(((1-p)*(1-q1), (1-p)*q1, p*(1-q2), p*q2), dim=-1)


def expected_route_loss(probabilities, action_risk, bridge_kl_per_dim, price, bridge_weight):
    """Expected losses, never a loss on an average of alternative actions."""
    nfe = probabilities.new_tensor([2.0, 3.0, 3.0, 4.0])
    costs = action_risk + bridge_weight * bridge_kl_per_dim + price * nfe
    return (probabilities * costs).sum(dim=-1).mean()
