import math
from functools import lru_cache
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F


def compute_k_low(k_high: int, ratio: float) -> int:
    if k_high <= 0:
        raise ValueError(f"k_high must be positive, got {k_high}")
    if ratio <= 0:
        raise ValueError(f"k_low_ratio must be positive, got {ratio}")
    return max(1, min(k_high, int(round(k_high * ratio))))


@lru_cache(maxsize=32)
def _orthogonal_temporal_basis(
        k_high: int, k_low: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Orthonormal constant/trend basis for the compressed action horizon."""
    if k_low == k_high:
        return torch.eye(k_high, device=device, dtype=dtype)
    if k_low not in (1, 2) or k_high < k_low:
        raise ValueError("orthogonal temporal compression supports one or two coefficients")
    constant = torch.ones(k_high, device=device, dtype=dtype)
    constant = constant / math.sqrt(k_high)
    if k_low == 1:
        return constant[:, None]
    trend = torch.arange(k_high, device=device, dtype=dtype)
    trend = trend - trend.mean()
    trend = trend / torch.linalg.vector_norm(trend)
    return torch.stack((constant, trend), dim=1)


def orthogonal_temporal_basis(k_high: int, k_low: int, reference: torch.Tensor) -> torch.Tensor:
    return _orthogonal_temporal_basis(k_high, k_low, reference.device, reference.dtype)


def downsample_action(action: torch.Tensor, k_low: int, mode: str = "avg") -> torch.Tensor:
    """Downsample [B, K_high, A] along the temporal action-chunk axis."""
    if action.ndim != 3:
        raise ValueError(f"action must be [B, K, A], got shape {tuple(action.shape)}")
    k_high = action.shape[1]
    if k_low == k_high:
        return action
    if k_low <= 0 or k_low > k_high:
        raise ValueError(f"k_low must be in [1, {k_high}], got {k_low}")

    if mode == "orthogonal":
        basis = orthogonal_temporal_basis(k_high, k_low, action)
        return torch.einsum("bka,kl->bla", action, basis)
    if mode == "avg":
        action_t = action.transpose(1, 2)
        return F.adaptive_avg_pool1d(action_t, k_low).transpose(1, 2)
    if mode == "stride":
        idx = torch.linspace(0, k_high - 1, k_low, device=action.device)
        idx = idx.round().long()
        return action.index_select(dim=1, index=idx)
    raise ValueError(f"Unsupported downsample mode: {mode}")


def upsample_action(action_low: torch.Tensor, k_high: int, mode: str = "linear") -> torch.Tensor:
    """Restore [B, K_low, A] to the full action horizon."""
    if action_low.ndim != 3:
        raise ValueError(f"action_low must be [B, K, A], got shape {tuple(action_low.shape)}")
    if action_low.shape[1] == k_high:
        return action_low
    if k_high <= 0:
        raise ValueError(f"k_high must be positive, got {k_high}")
    if mode == "orthogonal":
        basis = orthogonal_temporal_basis(k_high, action_low.shape[1], action_low)
        return torch.einsum("bla,kl->bka", action_low, basis)
    if mode != "linear":
        raise ValueError(f"Unsupported upsample mode: {mode}")
    if action_low.shape[1] == 1:
        return action_low.expand(-1, k_high, -1)
    action_t = action_low.transpose(1, 2)
    upsampled = F.interpolate(action_t, size=k_high, mode="linear", align_corners=True)
    return upsampled.transpose(1, 2)


def temporal_smoothness_loss(action: torch.Tensor, loss_type: str = "mse") -> torch.Tensor:
    if action.shape[1] < 2:
        return action.new_tensor(0.0)
    delta = action[:, 1:] - action[:, :-1]
    if loss_type == "l1":
        return delta.abs().mean()
    if loss_type == "mse":
        return delta.square().mean()
    raise ValueError(f"Unsupported loss type: {loss_type}")


def action_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str = "mse") -> torch.Tensor:
    if loss_type == "l1":
        return F.l1_loss(pred, target)
    if loss_type == "mse":
        return F.mse_loss(pred, target)
    raise ValueError(f"Unsupported loss type: {loss_type}")


def alpha_sigma_from_scheduler(
        scheduler,
        timesteps: torch.Tensor,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    alphas_cumprod = scheduler.alphas_cumprod.to(device=timesteps.device)
    selected = alphas_cumprod[timesteps.long()]
    alpha = torch.sqrt(selected.clamp_min(1e-12))
    sigma = torch.sqrt((1.0 - selected).clamp_min(1e-12))
    if device is not None or dtype is not None:
        alpha = alpha.to(device=device, dtype=dtype)
        sigma = sigma.to(device=device, dtype=dtype)
    return alpha, sigma


def logsnr_from_scheduler(scheduler, timesteps: torch.Tensor) -> torch.Tensor:
    alpha, sigma = alpha_sigma_from_scheduler(scheduler, timesteps)
    return torch.log(alpha.square().clamp_min(1e-12) / sigma.square().clamp_min(1e-12))


def estimate_noise_from_clean(
        noisy: torch.Tensor,
        clean: torch.Tensor,
        scheduler,
        timesteps: torch.Tensor) -> torch.Tensor:
    alpha, sigma = alpha_sigma_from_scheduler(
        scheduler, timesteps, device=noisy.device, dtype=noisy.dtype)
    while alpha.ndim < noisy.ndim:
        alpha = alpha.unsqueeze(-1)
        sigma = sigma.unsqueeze(-1)
    return (noisy - alpha * clean) / sigma.clamp_min(1e-6)


def reinject_noise(
        clean_high: torch.Tensor,
        scheduler,
        timesteps: torch.Tensor,
        reinject_alpha: float = 0.2,
        predicted_noise_high: Optional[torch.Tensor] = None,
        sigma_scale: float = 1.0,
        mode: str = "additive",
        return_details: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
    """Add fine-stage noise after low-to-high temporal upsampling."""
    if not 0.0 <= reinject_alpha <= 1.0:
        raise ValueError(f"rmd_reinject_alpha must be in [0, 1], got {reinject_alpha}")
    if torch.is_tensor(sigma_scale):
        if torch.any(sigma_scale < 0.0):
            raise ValueError("rmd_reinject_sigma_scale tensor must be non-negative")
        sigma_scale_value = sigma_scale.to(device=clean_high.device, dtype=clean_high.dtype)
        while sigma_scale_value.ndim < clean_high.ndim:
            sigma_scale_value = sigma_scale_value.unsqueeze(-1)
    else:
        if sigma_scale < 0.0:
            raise ValueError(f"rmd_reinject_sigma_scale must be non-negative, got {sigma_scale}")
        sigma_scale_value = clean_high.new_tensor(float(sigma_scale))
    if timesteps.numel() == 0:
        if return_details:
            return clean_high, {
                "alpha": None,
                "sigma": None,
                "sigma_scale": sigma_scale_value,
                "gaussian": None,
                "noise_mix": None,
                "predicted_noise_high": predicted_noise_high,
            }
        return clean_high

    if timesteps.ndim == 0:
        timesteps = timesteps[None]
    if timesteps.numel() == 1:
        timesteps = timesteps.expand(clean_high.shape[0])

    alpha, sigma = alpha_sigma_from_scheduler(
        scheduler, timesteps.long(), device=clean_high.device, dtype=clean_high.dtype)
    while alpha.ndim < clean_high.ndim:
        alpha = alpha.unsqueeze(-1)
        sigma = sigma.unsqueeze(-1)

    gaussian = torch.randn_like(clean_high)
    if predicted_noise_high is None:
        noise_mix = gaussian
    else:
        beta = math.sqrt(max(0.0, 1.0 - reinject_alpha ** 2))
        noise_mix = reinject_alpha * predicted_noise_high + beta * gaussian
    if mode == "additive":
        output = clean_high + sigma_scale_value * sigma * noise_mix
    elif mode in ("forward", "forward_gaussian"):
        output = alpha * clean_high + sigma_scale_value * sigma * noise_mix
    else:
        raise ValueError(f"Unsupported rmd reinject_mode: {mode}")
    if return_details:
        return output, {
            "alpha": alpha,
            "sigma": sigma,
            "sigma_scale": sigma_scale_value,
            "gaussian": gaussian,
            "noise_mix": noise_mix,
            "predicted_noise_high": predicted_noise_high,
        }
    return output
