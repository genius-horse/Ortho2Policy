import math
from typing import Dict

import torch


def trajectory_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).square().mean()


def trajectory_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean()


def velocity_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    pred_vel = pred[:, 1:] - pred[:, :-1]
    target_vel = target[:, 1:] - target[:, :-1]
    return (pred_vel - target_vel).square().mean()


def jerk_mse(action: torch.Tensor) -> torch.Tensor:
    if action.shape[1] < 4:
        return action.new_tensor(0.0)
    jerk = action[:, 3:] - 3 * action[:, 2:-1] + 3 * action[:, 1:-2] - action[:, :-3]
    return jerk.square().mean()


def jerk_match_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 4:
        return pred.new_tensor(0.0)
    pred_jerk = pred[:, 3:] - 3 * pred[:, 2:-1] + 3 * pred[:, 1:-2] - pred[:, :-3]
    target_jerk = target[:, 3:] - 3 * target[:, 2:-1] + 3 * target[:, 1:-2] - target[:, :-3]
    return (pred_jerk - target_jerk).square().mean()


def frequency_band_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        low_ratio: float = 0.5) -> Dict[str, torch.Tensor]:
    """Compare low/high temporal frequency bands for [B, K, A] actions."""
    pred_fft = torch.fft.rfft(pred.float(), dim=1)
    target_fft = torch.fft.rfft(target.float(), dim=1)
    freq_bins = pred_fft.shape[1]
    cutoff = max(1, min(freq_bins, int(round(freq_bins * low_ratio))))

    low_err = (pred_fft[:, :cutoff] - target_fft[:, :cutoff]).abs().square().mean()
    if cutoff >= freq_bins:
        high_err = pred.new_tensor(0.0)
    else:
        high_err = (pred_fft[:, cutoff:] - target_fft[:, cutoff:]).abs().square().mean()
    return {
        "low_freq_mse": low_err,
        "high_freq_mse": high_err,
    }


def _dct_matrix(length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    n = torch.arange(length, device=device, dtype=dtype)
    k = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    mat = torch.cos(math.pi / length * (n + 0.5) * k)
    mat[0] *= math.sqrt(1.0 / length)
    if length > 1:
        mat[1:] *= math.sqrt(2.0 / length)
    return mat


def dct_action(action: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II over the temporal axis of [B, K, A] actions."""
    if action.ndim != 3:
        raise ValueError(f"action must be [B, K, A], got shape {tuple(action.shape)}")
    work = action.float()
    mat = _dct_matrix(work.shape[1], device=work.device, dtype=work.dtype)
    return torch.einsum("kn,bna->bka", mat, work)


def dct_frequency_band_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        low_ratio: float = 0.5) -> Dict[str, torch.Tensor]:
    """DCT low/high temporal frequency errors for [B, K, A] actions."""
    pred_dct = dct_action(pred)
    target_dct = dct_action(target)
    freq_bins = pred_dct.shape[1]
    cutoff = max(1, min(freq_bins, int(round(freq_bins * low_ratio))))

    low_err = (pred_dct[:, :cutoff] - target_dct[:, :cutoff]).square().mean()
    if cutoff >= freq_bins:
        high_err = pred.new_tensor(0.0)
    else:
        high_err = (pred_dct[:, cutoff:] - target_dct[:, cutoff:]).square().mean()
    return {
        "dct_low_freq_mse": low_err,
        "dct_high_freq_mse": high_err,
    }


def _flatten_action_features(
        action: torch.Tensor,
        include_velocity: bool = True,
        include_dct: bool = True) -> torch.Tensor:
    features = [action.float().flatten(start_dim=1)]
    if include_velocity and action.shape[1] >= 2:
        velocity = action[:, 1:] - action[:, :-1]
        features.append(velocity.float().flatten(start_dim=1))
    if include_dct:
        features.append(dct_action(action).flatten(start_dim=1))
    return torch.cat(features, dim=1)


def action_distribution_mmd(
        pred: torch.Tensor,
        target: torch.Tensor,
        include_velocity: bool = True,
        include_dct: bool = True) -> torch.Tensor:
    """Batch-level RBF-MMD between student and target action distributions."""
    if pred.shape[0] < 2 or target.shape[0] < 2:
        return pred.new_tensor(0.0)

    x = _flatten_action_features(
        pred,
        include_velocity=include_velocity,
        include_dct=include_dct)
    y = _flatten_action_features(
        target,
        include_velocity=include_velocity,
        include_dct=include_dct)

    dxx = torch.cdist(x, x).square()
    dyy = torch.cdist(y, y).square()
    dxy = torch.cdist(x, y).square()
    bandwidth_base = torch.cat([
        dxx.flatten(),
        dyy.flatten(),
        dxy.flatten(),
    ]).detach().median().clamp_min(1e-4)

    loss = x.new_tensor(0.0)
    for scale in (0.25, 1.0, 4.0):
        bandwidth = bandwidth_base * scale
        kxx = torch.exp(-dxx / (2.0 * bandwidth))
        kyy = torch.exp(-dyy / (2.0 * bandwidth))
        kxy = torch.exp(-dxy / (2.0 * bandwidth))
        loss = loss + kxx.mean() + kyy.mean() - 2.0 * kxy.mean()
    return loss / 3.0
