from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmpiricalOrdinalDualGate(nn.Module):
    """Shared observation-conditioned coarse/fine allocator."""

    def __init__(self, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.coarse_head = nn.Linear(hidden_dim, 3)
        self.fine_head = nn.Linear(hidden_dim + 3, 2)

    def forward(self, features, coarse_for_fine=None):
        hidden = self.backbone(features)
        coarse_logits = self.coarse_head(hidden)
        if coarse_for_fine is None:
            coarse_for_fine = coarse_logits.argmax(dim=-1)
        coarse_onehot = F.one_hot(coarse_for_fine, num_classes=3).to(hidden.dtype)
        fine_logits = self.fine_head(torch.cat([hidden, coarse_onehot], dim=-1))
        return coarse_logits, fine_logits


class FrozenEmpiricalDualGate(nn.Module):
    def __init__(self, payload):
        super().__init__()
        mode = str(payload.get("model_mode", "nonlinear_ordinal"))
        if mode != "nonlinear_ordinal":
            raise ValueError(f"unsupported empirical dual-gate model mode: {mode}")
        feature_dim = int(payload["feature_dim"])
        hidden_dim = int(payload["hidden_dim"])
        self.formula = str(payload.get("formula", "ordinal"))
        self.model = EmpiricalOrdinalDualGate(feature_dim, hidden_dim)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.register_buffer(
            "feature_mean", payload["feature_mean"].detach().float().reshape(1, -1))
        self.register_buffer(
            "feature_std", payload["feature_std"].detach().float().reshape(1, -1).clamp_min(1e-5))
        self.requires_grad_(False)
        self.eval()

    def forward(self, features, diagnostics=False):
        normalized = (features.float() - self.feature_mean) / self.feature_std
        coarse_logits, _ = self.model(normalized)
        coarse_index = coarse_logits.mean(dim=0).argmax().reshape(1)
        repeated_coarse = coarse_index.expand(normalized.shape[0])
        _, fine_logits = self.model(normalized, repeated_coarse)
        fine_index = fine_logits.mean(dim=0).argmax().reshape(1)

        coarse_steps = int(coarse_index.item()) + 1
        fine_steps = int(fine_index.item()) + 1 if coarse_steps == 2 else 1
        info = {
            "formula": self.formula,
            "coarse_steps": float(coarse_steps),
            "fine_steps": float(fine_steps),
            "total_steps": float(coarse_steps + fine_steps),
        }
        if diagnostics:
            info["coarse_margin"] = float(
                torch.topk(coarse_logits.mean(dim=0), k=2).values.diff().abs().item())
            info["fine_margin"] = float(
                torch.topk(fine_logits.mean(dim=0), k=2).values.diff().abs().item())
        return coarse_steps, fine_steps, info


def load_frozen_empirical_dual_gate(path):
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"empirical dual-gate weights not found: {resolved}")
    payload = torch.load(str(resolved), map_location="cpu")
    return FrozenEmpiricalDualGate(payload)


def scale_free_observer_features(point_cloud, state, previous_state):
    """Tensor-only version of the V25 scale-free observer features."""
    points = point_cloud[..., :3]
    batch_size = points.shape[0]
    eps = torch.finfo(points.dtype).eps
    zero = torch.zeros(batch_size, device=points.device, dtype=points.dtype)

    centered = points - points.mean(dim=1, keepdim=True)
    point_norm = centered.norm(dim=-1)
    point_spread = point_norm.mean(dim=1).clamp_min(eps)
    point_dispersion = point_norm.std(dim=1) if point_norm.shape[1] > 1 else zero
    shape_complexity = (
        point_dispersion / (point_spread + point_dispersion + eps)
    ).clamp(0.0, 1.0)

    state_delta_score = zero
    if state is not None and previous_state is not None:
        state_delta = (state[..., :3] - previous_state[..., :3]).norm(dim=-1)
        state_delta_score = (
            state_delta / (state_delta + point_spread + eps)
        ).clamp(0.0, 1.0)
    state_accel_score = zero

    contact_score = zero
    local_density_score = zero
    contact_dist_score = zero
    if state is not None and points.numel() > 0:
        ee = state[..., :3].unsqueeze(1).to(points.dtype)
        dists = (points - ee).norm(dim=-1)
        contact_dist = dists.amin(dim=1)
        dist_mean = dists.mean(dim=1).clamp_min(eps)
        contact_score = torch.exp(-contact_dist / dist_mean).clamp(0.0, 1.0)
        local_density_score = torch.exp(
            -dists / dist_mean.unsqueeze(1)
        ).mean(dim=1).clamp(0.0, 1.0)
        contact_dist_score = (
            1.0 - contact_dist / (contact_dist + dist_mean + eps)
        ).clamp(0.0, 1.0)

    motion_score = torch.maximum(state_delta_score, state_accel_score)
    hand_score = torch.stack(
        [motion_score, contact_score, local_density_score], dim=-1
    ).amax(dim=-1).clamp(0.0, 1.0)
    return torch.stack([
        state_delta_score,
        state_accel_score,
        contact_score,
        local_density_score,
        contact_dist_score,
        shape_complexity,
        motion_score,
        hand_score,
    ], dim=-1)
