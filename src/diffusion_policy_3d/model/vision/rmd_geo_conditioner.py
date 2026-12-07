from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMDGeoCoarseConditioner(nn.Module):
    """Lightweight geometry tokens for the RMD coarse action head.

    The module predicts two compact tokens from the latest point cloud:
    an affordance/contact token from point attention, and a keypose token
    from a low-dimensional action-anchor prediction.
    """

    def __init__(
            self,
            point_dim: int = 3,
            state_dim: int = 0,
            token_dim: int = 32,
            hidden_dim: int = 128,
            keypose_dim: int = 3):
        super().__init__()
        self.point_dim = int(point_dim)
        self.state_dim = int(state_dim)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.keypose_dim = int(keypose_dim)
        self.output_dim = self.token_dim * 2

        self.point_mlp = nn.Sequential(
            nn.Linear(self.point_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.state_mlp = nn.Sequential(
            nn.Linear(max(1, self.state_dim), self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.affordance_head = nn.Linear(self.hidden_dim, 1)
        self.affordance_token = nn.Sequential(
            nn.Linear(self.hidden_dim + self.point_dim + 1, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.token_dim),
        )
        self.keypose_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.keypose_dim),
        )
        self.keypose_token = nn.Sequential(
            nn.Linear(self.keypose_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dim, self.token_dim),
        )

    def forward(self, point_cloud: torch.Tensor, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        if point_cloud.ndim != 3:
            raise ValueError(f"point_cloud must be [B, N, C], got {tuple(point_cloud.shape)}")
        points = point_cloud[..., :self.point_dim]
        point_feat = self.point_mlp(points)
        logits = self.affordance_head(point_feat).squeeze(-1)
        weights = torch.softmax(logits, dim=-1)
        pooled_feat = torch.sum(point_feat * weights.unsqueeze(-1), dim=1)
        anchor = torch.sum(points * weights.unsqueeze(-1), dim=1)

        denom = torch.log(torch.tensor(
            max(2, points.shape[1]),
            device=points.device,
            dtype=points.dtype))
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(dim=-1, keepdim=True) / denom

        if state is None:
            state = points.new_zeros((points.shape[0], max(1, self.state_dim)))
        state = state[..., :self.state_dim]
        if state.shape[-1] == 0:
            state = points.new_zeros((points.shape[0], 1))
        elif state.shape[-1] < self.state_dim:
            pad = points.new_zeros((points.shape[0], self.state_dim - state.shape[-1]))
            state = torch.cat([state, pad], dim=-1)
        state_feat = self.state_mlp(state)

        keypose = self.keypose_head(torch.cat([pooled_feat, state_feat], dim=-1))
        aff_token = self.affordance_token(torch.cat([pooled_feat, anchor, entropy], dim=-1))
        key_token = self.keypose_token(keypose)
        tokens = torch.cat([aff_token, key_token], dim=-1)
        return {
            "tokens": tokens,
            "affordance_logits": logits,
            "affordance_anchor": anchor,
            "affordance_entropy": entropy.squeeze(-1),
            "keypose": keypose,
        }

    def auxiliary_loss(
            self,
            outputs: Dict[str, torch.Tensor],
            raw_point_cloud: torch.Tensor,
            raw_state: torch.Tensor,
            raw_action: torch.Tensor,
            lambda_affordance: float = 0.0,
            lambda_keypose: float = 0.0) -> Dict[str, torch.Tensor]:
        logits = outputs["affordance_logits"]
        keypose = outputs["keypose"]
        device = logits.device
        dtype = keypose.dtype

        aff_loss = keypose.new_tensor(0.0)
        key_loss = keypose.new_tensor(0.0)
        contact_acc = keypose.new_tensor(0.0)

        if lambda_affordance > 0.0 and raw_point_cloud is not None and raw_state is not None:
            points = raw_point_cloud[..., :3].to(device=device, dtype=dtype)
            state = raw_state[..., :3].to(device=device, dtype=dtype)
            if raw_action is not None and raw_action.shape[-1] >= 3:
                action_xyz = raw_action[..., :3].to(device=device, dtype=dtype)
                endpoint = state + action_xyz.mean(dim=1)
            else:
                endpoint = state
            dist = (points - endpoint.unsqueeze(1)).square().sum(dim=-1)
            labels = dist.argmin(dim=1)
            aff_loss = F.cross_entropy(logits, labels)
            pred = logits.argmax(dim=1)
            contact_acc = (pred == labels).to(dtype=dtype).mean()

        if lambda_keypose > 0.0 and raw_action is not None:
            target = raw_action[..., :self.keypose_dim].to(device=device, dtype=dtype).mean(dim=1)
            key_loss = F.mse_loss(keypose, target)

        return {
            "loss": lambda_affordance * aff_loss + lambda_keypose * key_loss,
            "affordance_loss": aff_loss,
            "keypose_loss": key_loss,
            "contact_acc": contact_acc,
        }
