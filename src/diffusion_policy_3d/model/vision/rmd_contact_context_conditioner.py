from typing import Optional

import torch
import torch.nn as nn


class RMDContactContextCoarseConditioner(nn.Module):
    """Encode local end-effector geometry and short state history for coarse RMD.

    The output is a compact residual context vector.  The policy owns the
    zero-initialized gate that decides whether this branch may affect the
    original coarse global condition.
    """

    def __init__(
            self,
            point_dim: int,
            state_dim: int,
            token_dim: int = 32,
            hidden_dim: int = 128,
            local_point_count: int = 64,
            token_set: str = "local_and_history"):
        super().__init__()
        self.point_dim = int(point_dim)
        self.state_dim = max(1, int(state_dim))
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.local_point_count = max(1, int(local_point_count))
        self.token_set = str(token_set).lower()
        if self.token_set not in {"local_and_history", "contact_geometry_lite"}:
            raise ValueError(
                "token_set must be 'local_and_history' or 'contact_geometry_lite', "
                f"got {token_set!r}")
        self.output_dim = self.token_dim * 2

        # Relative XYZ plus radial distance.  We deliberately work in the
        # end-effector frame so the token emphasizes contact geometry rather
        # than the task's absolute workspace position.
        self.local_point_mlp = nn.Sequential(
            nn.Linear(self.point_dim + 1, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.local_token = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.token_dim),
        )
        self.geometry_token = nn.Sequential(
            nn.Linear(self.hidden_dim * 2 + 4, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.token_dim),
        )
        self.state_history_token = nn.Sequential(
            nn.Linear(self.state_dim * 2, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.token_dim),
        )

    def _state_with_dim(
            self,
            state: Optional[torch.Tensor],
            batch_size: int,
            reference: torch.Tensor) -> torch.Tensor:
        if state is None:
            return reference.new_zeros((batch_size, self.state_dim))
        state = state.to(device=reference.device, dtype=reference.dtype)[..., :self.state_dim]
        if state.shape[-1] < self.state_dim:
            padding = reference.new_zeros((batch_size, self.state_dim - state.shape[-1]))
            state = torch.cat([state, padding], dim=-1)
        return state

    def forward(
            self,
            point_cloud: torch.Tensor,
            state: Optional[torch.Tensor],
            previous_state: Optional[torch.Tensor]) -> torch.Tensor:
        if point_cloud.ndim != 3:
            raise ValueError(
                f"point_cloud must have shape [B, N, C], got {tuple(point_cloud.shape)}")

        module_dtype = self.local_point_mlp[0].weight.dtype
        points = point_cloud[..., :self.point_dim].to(dtype=module_dtype)
        batch_size, point_count, _ = points.shape
        state = self._state_with_dim(state, batch_size, points)
        previous_state = self._state_with_dim(previous_state, batch_size, points)

        eef = state[:, :self.point_dim]
        if eef.shape[-1] < self.point_dim:
            padding = points.new_zeros((batch_size, self.point_dim - eef.shape[-1]))
            eef = torch.cat([eef, padding], dim=-1)
        relative_points = points - eef.unsqueeze(1)
        distances = relative_points.norm(dim=-1)
        local_count = min(self.local_point_count, point_count)
        local_indices = distances.topk(local_count, largest=False, dim=1).indices
        gather_indices = local_indices.unsqueeze(-1).expand(-1, -1, self.point_dim)
        local_relative_points = relative_points.gather(1, gather_indices)
        local_distances = distances.gather(1, local_indices).unsqueeze(-1)
        local_features = self.local_point_mlp(
            torch.cat([local_relative_points, local_distances], dim=-1))
        pooled = torch.cat([
            local_features.mean(dim=1),
            local_features.max(dim=1).values,
        ], dim=-1)
        local_token = self.local_token(pooled)

        if self.token_set == "contact_geometry_lite":
            distance_values = local_distances.squeeze(-1)
            distance_stats = torch.stack([
                distance_values.min(dim=1).values,
                distance_values.mean(dim=1),
                distance_values.std(dim=1, unbiased=False),
                distance_values.max(dim=1).values,
            ], dim=-1)
            geometry_token = self.geometry_token(torch.cat([pooled, distance_stats], dim=-1))
            return torch.cat([local_token, geometry_token], dim=-1)

        state_delta = state - previous_state
        history_token = self.state_history_token(torch.cat([state, state_delta], dim=-1))
        return torch.cat([local_token, history_token], dim=-1)
