import math
from typing import Dict, Optional, Tuple

import torch

from diffusion_policy_3d.rmd_action.config import RMDActionConfig
from diffusion_policy_3d.rmd_action.temporal_ops import (
    alpha_sigma_from_scheduler,
    compute_k_low,
    downsample_action,
    estimate_noise_from_clean,
    logsnr_from_scheduler,
    reinject_noise,
    upsample_action,
)
from diffusion_policy_3d.rmd_action.value_of_computation import (
    ComputationValueNet, choose_coarse_continuation,
    choose_fine_continuation, decision_features,
)


class RMDActionSampler:
    def __init__(self, config: RMDActionConfig):
        self.config = config
        self._analytic_schedule_cache = {}
        self._voc_cache = None
        self._voc_cache_path = None

    def _v0_voc_model(self, device):
        path = str(self.config.voc_weights_path)
        if not path:
            raise ValueError("V0 value-of-computation inference requires voc_weights_path")
        if self._voc_cache is None or self._voc_cache_path != path:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = ComputationValueNet(payload["input_dim"])
            model.load_state_dict(payload["state_dict"])
            self._voc_cache = model.eval()
            self._voc_cache_path = path
            self._voc_risk_scale = float(payload["risk_scale"])
            self._voc_price = float(payload["price"])
            self._voc_feature_mean = payload["feature_mean"].to(device)
            self._voc_feature_std = payload["feature_std"].to(device)
        return self._voc_cache.to(device)

    def _sample_v0_voc(
            self, policy, condition_data, condition_mask,
            local_cond, global_cond, coarse_global_cond):
        scheduler = policy.noise_scheduler
        if scheduler.config.prediction_type != "sample":
            raise ValueError("V0 value-of-computation requires x0 prediction")
        device = condition_data.device
        coarse_t, fine_t, _, _, _ = self.split_timesteps(scheduler, device)
        if coarse_t.numel() != 2 or fine_t.numel() != 2:
            raise ValueError("V0 value-of-computation requires four candidates")
        batch_size, k_high, action_dim = condition_data.shape
        k_low = compute_k_low(k_high, self.config.k_low_ratio)
        mode = "orthogonal" if self.config.downsample_mode == "orthogonal" else "linear"
        model = self._v0_voc_model(device)
        low_noise = torch.randn(batch_size, k_low, action_dim, device=device, dtype=condition_data.dtype)
        next_low, first_pred, first_input, _ = self._sample_stage(
            policy.coarse_model, scheduler, low_noise, coarse_t[:1],
            None, None, prev_timesteps=coarse_t[1:2],
            local_cond=local_cond,
            global_cond=global_cond if coarse_global_cond is None else coarse_global_cond)
        first_clean = self._pred_original_from_model_output(
            scheduler, first_pred, coarse_t[0], first_input)
        first_proposal = upsample_action(first_clean, k_high, mode=mode)
        coarse_features = decision_features(
            global_cond, first_proposal, None, 0, 1,
            logsnr_from_scheduler(scheduler, coarse_t[:1])[0])
        with torch.no_grad():
            coarse_cost = model(
                (coarse_features - self._voc_feature_mean) / self._voc_feature_std
            ) * self._voc_risk_scale
            need_coarse = choose_coarse_continuation(coarse_cost, self._voc_price)

        low_clean = first_clean.clone()
        if bool(need_coarse.any()):
            selection = need_coarse
            next_clean, _, _, _ = self._sample_stage(
                policy.coarse_model, scheduler, next_low[selection], coarse_t[1:2],
                None, None, prev_timesteps=coarse_t.new_tensor([-1]),
                local_cond=None if local_cond is None else local_cond[selection],
                global_cond=(global_cond if coarse_global_cond is None else coarse_global_cond)[selection])
            low_clean[selection] = next_clean
        proposal = upsample_action(low_clean, k_high, mode=mode)
        bridged = reinject_noise(
            proposal, scheduler, fine_t[:1].expand(batch_size),
            reinject_alpha=0.0, predicted_noise_high=None,
            sigma_scale=1.0, mode="forward")
        next_high, first_fine_pred, first_fine_input, _ = self._sample_stage(
            policy.model, scheduler, bridged, fine_t[:1],
            condition_data, condition_mask, prev_timesteps=fine_t[1:2],
            local_cond=local_cond, global_cond=global_cond)
        first_fine_clean = self._pred_original_from_model_output(
            scheduler, first_fine_pred, fine_t[0], first_fine_input)
        fine_features = decision_features(
            global_cond, proposal, first_fine_clean, 1,
            1, logsnr_from_scheduler(scheduler, fine_t[:1])[0])
        fine_features[:, -2] = 1.0 + need_coarse.to(fine_features.dtype)
        with torch.no_grad():
            fine_cost = model(
                (fine_features - self._voc_feature_mean) / self._voc_feature_std
            ) * self._voc_risk_scale
            need_fine = choose_fine_continuation(fine_cost, self._voc_price)

        high = first_fine_clean.clone()
        if bool(need_fine.any()):
            selection = need_fine
            refined, _, _, _ = self._sample_stage(
                policy.model, scheduler, next_high[selection], fine_t[1:2],
                None if condition_data is None else condition_data[selection],
                None if condition_mask is None else condition_mask[selection],
                prev_timesteps=fine_t.new_tensor([-1]),
                local_cond=None if local_cond is None else local_cond[selection],
                global_cond=global_cond[selection])
            high[selection] = refined
        coarse_count = 1 + need_coarse.to(torch.float32)
        fine_count = 1 + need_fine.to(torch.float32)
        policy.last_rmd_info = {
            "coarse_steps": float(coarse_count.mean()),
            "fine_steps": float(fine_count.mean()),
            "nfe": float((coarse_count + fine_count).mean()),
            "coarse_min": float(coarse_count.min()),
            "coarse_max": float(coarse_count.max()),
            "fine_min": float(fine_count.min()),
            "fine_max": float(fine_count.max()),
            "voc_enabled": True,
            "voc_price": self._voc_price,
        }
        if hasattr(policy, "record_rmd_runtime_info"):
            policy.record_rmd_runtime_info(policy.last_rmd_info)
        return high

    @staticmethod
    def _persistent_fine_evidence_need(
            state: Optional[Dict[str, float]],
            warmup: int,
            step2_center: float,
            step3_low: float,
            step3_high: float,
            gate1_low: float,
            gate1_high: float):
        """Return a task-label-free persistent need decision and its branches."""
        if not state or int(state.get("count", 0)) < max(1, int(warmup)):
            return None, (False, False, False)
        step2_rate = float(state.get("step2_check", 0.0))
        step3_rate = float(state.get("step3_check", 0.0))
        gate1_score = float(state.get("gate1_score", 0.0))
        stable_two_coarse = (
            step2_rate <= step2_center and gate1_score <= gate1_high)
        persistent_stage3 = step3_rate > step3_high
        unresolved_handoff = (
            step3_low < step3_rate <= step3_high and
            gate1_score <= gate1_low)
        return bool(
            stable_two_coarse or persistent_stage3 or unresolved_handoff), (
                stable_two_coarse,
                persistent_stage3,
                unresolved_handoff)

    @staticmethod
    def _midband_fine_evidence_need(
            state: Optional[Dict[str, float]],
            warmup: int,
            step2_rate_low: float,
            step2_rate_high: float,
            step2_score_low: float):
        """Detect persistent refinement demand without task labels.

        The three thresholds are calibrated offline from task-aggregate
        observer statistics. Runtime decisions use only causal EMA state from
        preceding policy calls: how often Gate 2 is reached at step 2 and the
        corresponding raw refinement score.
        """
        if not state or int(state.get("count", 0)) < max(1, int(warmup)):
            return None, (False, False, False)
        step2_rate = float(state.get("step2_check", 0.0))
        step2_score = float(state.get("step2_score", 0.0))
        above_rate_floor = step2_rate > step2_rate_low
        below_rate_ceiling = step2_rate <= step2_rate_high
        above_score_floor = step2_score > step2_score_low
        return bool(
            above_rate_floor and below_rate_ceiling and above_score_floor), (
                above_rate_floor,
                below_rate_ceiling,
                above_score_floor)

    @staticmethod
    def _update_fine_evidence_state(
            state: Optional[Dict[str, float]],
            current: Dict[str, float],
            decay: float,
            conditional_step2_score: bool = False) -> Dict[str, float]:
        """Update causal evidence without mixing missing checks with zeros."""
        previous = state or {}
        previous_count = int(previous.get("count", 0))
        updated = {"count": previous_count + 1}
        regular_keys = tuple(current)
        if conditional_step2_score:
            regular_keys = tuple(
                key for key in current if key != "step2_score")
        for key in regular_keys:
            current_value = float(current[key])
            if previous_count == 0:
                updated[key] = current_value
            else:
                updated[key] = (
                    decay * float(previous.get(key, current_value)) +
                    (1.0 - decay) * current_value)

        if conditional_step2_score:
            checked = float(current.get("step2_check", 0.0))
            numerator_now = checked * float(current.get("step2_score", 0.0))
            denominator_now = checked
            if previous_count == 0:
                numerator = numerator_now
                denominator = denominator_now
            else:
                numerator = (
                    decay * float(previous.get(
                        "step2_score_numerator", 0.0)) +
                    (1.0 - decay) * numerator_now)
                denominator = (
                    decay * float(previous.get(
                        "step2_score_denominator", 0.0)) +
                    (1.0 - decay) * denominator_now)
            updated["step2_score_numerator"] = numerator
            updated["step2_score_denominator"] = denominator
            updated["step2_score"] = numerator / max(1e-12, denominator)
        return updated

    def _is_logsnr_cap_mode(self) -> bool:
        split_mode = str(getattr(self.config, "logsnr_split_mode", "steps"))
        return split_mode in ("logsnr_cap", "boundary_cap", "threshold_cap")

    def _cap_timesteps(
            self,
            values: torch.Tensor,
            max_count: int,
            single_keep: str) -> torch.Tensor:
        max_count = int(max_count)
        if max_count <= 0:
            return values[:0]
        if values.numel() <= max_count:
            return values
        if max_count == 1:
            if single_keep == "last":
                return values[-1:]
            return values[:1]
        indices = torch.linspace(
            0,
            values.numel() - 1,
            steps=max_count,
            device=values.device).round().long()
        return values.index_select(0, indices)

    def _split_by_logsnr_cap(
            self,
            timesteps: torch.Tensor,
            logsnr: torch.Tensor,
            boundary_override: Optional[float] = None,
            total_steps_override: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_low_steps = max(0, int(self.config.low_steps))
        max_high_steps = max(0, int(self.config.high_steps))
        if timesteps.numel() == 0:
            empty = timesteps[:0]
            return empty, empty, empty

        boundary = (
            float(self.config.logsnr_boundary)
            if boundary_override is None
            else float(boundary_override))
        coarse_candidates = timesteps[logsnr <= boundary]
        fine_candidates = timesteps[logsnr > boundary]

        if coarse_candidates.numel() == 0 and max_low_steps > 0:
            coarse_candidates = timesteps[:1]
            fine_candidates = timesteps[1:]
        if fine_candidates.numel() == 0 and max_high_steps > 0:
            fine_candidates = timesteps[-1:]
            coarse_candidates = timesteps[:-1]

        if bool(getattr(self.config, "self_stopping_enabled", False)):
            coarse, fine = self._split_self_stopping_candidates(
                timesteps=timesteps,
                coarse_candidates=coarse_candidates,
                fine_candidates=fine_candidates)
            selected = torch.cat([coarse, fine], dim=0)
            return coarse.long(), fine.long(), selected.long()

        if bool(getattr(self.config, "dynamic_budget_enabled", False)):
            coarse, fine = self._split_dynamic_budget(
                timesteps=timesteps,
                coarse_candidates=coarse_candidates,
                fine_candidates=fine_candidates,
                total_steps_override=total_steps_override)
            selected = torch.cat([coarse, fine], dim=0)
            return coarse.long(), fine.long(), selected.long()

        coarse = self._cap_timesteps(
            coarse_candidates,
            max_low_steps,
            single_keep="first")
        fine = self._cap_timesteps(
            fine_candidates,
            max_high_steps,
            single_keep="first")

        if coarse.numel() == 0 and max_low_steps > 0 and timesteps.numel() > 1:
            coarse = timesteps[:1]
        if fine.numel() == 0 and max_high_steps > 0 and timesteps.numel() > 1:
            fine = timesteps[-1:]

        selected = torch.cat([coarse, fine], dim=0)
        return coarse.long(), fine.long(), selected.long()

    def _split_self_stopping_candidates(
            self,
            timesteps: torch.Tensor,
            coarse_candidates: torch.Tensor,
            fine_candidates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select candidate coarse/fine pools for online self-stopping.

        The actual NFE is decided later while sampling.  This split only decides
        the logSNR handoff point: all selected timesteps before the handoff are
        coarse candidates, and all selected timesteps after it are fine
        candidates.  We keep at least one candidate from each side whenever the
        schedule makes that possible, so a 2-NFE rollout is exactly 1+1.
        """
        max_steps = max(2, int(getattr(self.config, "self_stopping_max_steps", 5)))
        max_steps = min(max_steps, int(timesteps.numel()))
        min_coarse = max(1, int(getattr(self.config, "dynamic_budget_min_coarse_steps", 1)))
        min_fine = max(
            1,
            int(getattr(self.config, "dynamic_budget_min_fine_steps", 1)),
            int(getattr(self.config, "self_stopping_min_fine_steps", 1)))

        if coarse_candidates.numel() == 0:
            coarse_candidates = timesteps[:1]
        if fine_candidates.numel() == 0 and timesteps.numel() > 1:
            fine_candidates = timesteps[-1:]
            coarse_candidates = timesteps[:-1]

        if min_coarse + min_fine > max_steps:
            min_coarse = 1 if max_steps > 1 else 0
            min_fine = 1 if max_steps - min_coarse > 0 else 0

        coarse_count = min(int(coarse_candidates.numel()), max_steps - min_fine)
        coarse_count = max(min_coarse, coarse_count)
        fine_count = max_steps - coarse_count
        fine_count = min(int(fine_candidates.numel()), max(min_fine, fine_count))

        if coarse_count + fine_count < max_steps and fine_count < fine_candidates.numel():
            extra = min(max_steps - coarse_count - fine_count,
                        int(fine_candidates.numel()) - fine_count)
            fine_count += extra
        if coarse_count + fine_count < max_steps and coarse_count < coarse_candidates.numel():
            extra = min(max_steps - coarse_count - fine_count,
                        int(coarse_candidates.numel()) - coarse_count)
            coarse_count += extra

        coarse = self._cap_timesteps(
            coarse_candidates,
            coarse_count,
            single_keep="first")
        fine = self._cap_timesteps(
            fine_candidates,
            fine_count,
            single_keep="last")
        return coarse, fine

    def _split_dynamic_budget(
            self,
            timesteps: torch.Tensor,
            coarse_candidates: torch.Tensor,
            fine_candidates: torch.Tensor,
            total_steps_override: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if total_steps_override is None:
            total = int(getattr(self.config, "dynamic_budget_max_steps", 4) or 4)
        else:
            total = int(total_steps_override)
        total = max(1, min(total, int(timesteps.numel())))
        min_coarse = max(0, int(getattr(self.config, "dynamic_budget_min_coarse_steps", 1)))
        min_fine = max(0, int(getattr(self.config, "dynamic_budget_min_fine_steps", 1)))

        if coarse_candidates.numel() == 0:
            min_coarse = 0
        if fine_candidates.numel() == 0:
            min_fine = 0
        if min_coarse + min_fine > total:
            min_coarse = 1 if coarse_candidates.numel() > 0 and total > 1 else 0
            min_fine = 1 if fine_candidates.numel() > 0 and total - min_coarse > 0 else 0

        raw_total = max(1, int(coarse_candidates.numel() + fine_candidates.numel()))
        coarse_ratio = float(coarse_candidates.numel()) / float(raw_total)
        coarse_count = int(round(total * coarse_ratio))
        coarse_count = max(min_coarse, min(total - min_fine, coarse_count))
        coarse_count = min(coarse_count, int(coarse_candidates.numel()))
        fine_count = total - coarse_count
        fine_count = max(min_fine, min(fine_count, int(fine_candidates.numel())))

        if coarse_count + fine_count < total and coarse_count < coarse_candidates.numel():
            extra = min(total - coarse_count - fine_count, int(coarse_candidates.numel()) - coarse_count)
            coarse_count += extra
        if coarse_count + fine_count < total and fine_count < fine_candidates.numel():
            extra = min(total - coarse_count - fine_count, int(fine_candidates.numel()) - fine_count)
            fine_count += extra

        coarse = self._cap_timesteps(
            coarse_candidates,
            coarse_count,
            single_keep="first")
        fine = self._cap_timesteps(
            fine_candidates,
            fine_count,
            single_keep="last")

        if coarse.numel() == 0 and min_coarse > 0 and timesteps.numel() > 1:
            coarse = timesteps[:1]
        if fine.numel() == 0 and min_fine > 0 and timesteps.numel() > 1:
            fine = timesteps[-1:]
        return coarse, fine

    def _adaptive_sigma_scale(self, clean_high: torch.Tensor):
        base_scale = float(self.config.reinject_sigma_scale)
        if not getattr(self.config, "adaptive_sigma_enabled", False):
            return base_scale
        if clean_high.shape[1] < 2:
            return clean_high.new_full((clean_high.shape[0],), base_scale)

        velocity = (clean_high[:, 1:] - clean_high[:, :-1]).abs().mean(dim=(1, 2))
        scale = base_scale * (
            1.0 + float(self.config.adaptive_sigma_velocity_scale) * velocity.detach())
        return scale.clamp(
            min=float(self.config.adaptive_sigma_min),
            max=float(self.config.adaptive_sigma_max))

    def _adaptive_reinject_sigma_scale(
            self,
            clean_high: torch.Tensor,
            scheduler,
            timesteps: torch.Tensor):
        base_scale = float(self.config.reinject_sigma_scale)
        if not getattr(self.config, "adaptive_sigma_enabled", False):
            return base_scale

        mode = str(getattr(self.config, "adaptive_sigma_mode", "velocity"))
        if mode in ("velocity", "action_velocity"):
            return self._adaptive_sigma_scale(clean_high)

        if timesteps.ndim == 0:
            timesteps = timesteps[None]
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(clean_high.shape[0])

        alpha, sigma = alpha_sigma_from_scheduler(
            scheduler,
            timesteps.long(),
            device=clean_high.device,
            dtype=clean_high.dtype)
        target_ratio = float(
            getattr(self.config, "adaptive_sigma_noise_to_clean_ratio", 0.22))
        scale = target_ratio * alpha / sigma.clamp_min(1e-6)

        if mode in ("logsnr_ratio_velocity", "ratio_velocity"):
            if clean_high.shape[1] >= 2:
                velocity = (clean_high[:, 1:] - clean_high[:, :-1]).abs().mean(dim=(1, 2))
                scale = scale * (
                    1.0 + float(self.config.adaptive_sigma_velocity_scale) * velocity.detach())
        elif mode not in ("logsnr_ratio", "noise_to_clean", "ratio"):
            raise ValueError(f"Unsupported adaptive_sigma_mode: {mode}")

        return scale.clamp(
            min=float(self.config.adaptive_sigma_min),
            max=float(self.config.adaptive_sigma_max))

    def _sigma_stats(self, sigma_scale):
        if torch.is_tensor(sigma_scale):
            flat = sigma_scale.detach().float().reshape(-1).cpu()
            return {
                "effective_reinject_sigma_scale_mean": float(flat.mean().item()),
                "effective_reinject_sigma_scale_min": float(flat.min().item()),
                "effective_reinject_sigma_scale_max": float(flat.max().item()),
            }
        value = float(sigma_scale)
        return {
            "effective_reinject_sigma_scale_mean": value,
            "effective_reinject_sigma_scale_min": value,
            "effective_reinject_sigma_scale_max": value,
        }

    def _apply_rejection_blend(
            self,
            policy,
            high: torch.Tensor,
            clean_high: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not bool(getattr(self.config, "rejection_enabled", False)):
            return high, {
                "rejection_enabled": False,
                "rejection_score_mean": 0.0,
                "rejection_blend_mean": 0.0,
            }

        delta = (high - clean_high).reshape(high.shape[0], -1)
        reference = clean_high.reshape(clean_high.shape[0], -1)
        score = delta.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-6)

        geo_weight = float(getattr(self.config, "rejection_geo_uncertainty_weight", 0.0))
        geo_info = getattr(policy, "_last_rmd_geo_info", {}) or {}
        if geo_weight > 0.0:
            score = score + geo_weight * float(geo_info.get("entropy_mean", 0.0))

        threshold = max(1e-6, float(getattr(self.config, "rejection_threshold", 0.35)))
        blend_max = max(0.0, min(1.0, float(getattr(self.config, "rejection_blend_max", 0.5))))
        blend = ((score - threshold) / threshold).clamp(0.0, 1.0) * blend_max
        blend_view = blend.reshape(high.shape[0], *([1] * (high.ndim - 1)))
        high = (1.0 - blend_view) * high + blend_view * clean_high
        return high, {
            "rejection_enabled": True,
            "rejection_score_mean": float(score.detach().mean().cpu()),
            "rejection_blend_mean": float(blend.detach().mean().cpu()),
        }

    def _warm_start_mode(self) -> str:
        return str(getattr(self.config, "warm_start_mode", "clean_blend")).lower()

    def _warm_start_uses_low_init(self) -> bool:
        mode = self._warm_start_mode()
        return mode in ("ofp", "ofp_prior", "coarse_init", "coarse_and_clean", "low_init")

    def _warm_start_uses_clean_blend(self) -> bool:
        mode = self._warm_start_mode()
        return mode in ("clean_blend", "ofp", "ofp_prior", "coarse_and_clean", "high_blend")

    def _validate_blend(self, value: float, name: str):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")

    def _candidate_step_count(self) -> int:
        cap_steps = max(1, int(self.config.low_steps) + int(self.config.high_steps))
        candidate_steps = int(getattr(self.config, "candidate_steps", 0) or 0)
        if bool(getattr(self.config, "self_stopping_enabled", False)):
            candidate_steps = max(
                candidate_steps,
                int(getattr(self.config, "self_stopping_max_steps", 5)))
        if self._is_logsnr_cap_mode():
            return max(cap_steps, candidate_steps)
        return cap_steps

    def _parse_custom_timesteps(
            self,
            scheduler,
            device: torch.device) -> Optional[torch.Tensor]:
        raw_timesteps = getattr(self.config, "custom_timesteps", None)
        timesteps = self._parse_timestep_sequence(raw_timesteps)

        if not timesteps:
            return None
        if any(timesteps[i] < timesteps[i + 1] for i in range(len(timesteps) - 1)):
            raise ValueError(
                "rmd_action.custom_timesteps must be in descending order, "
                f"got {timesteps}")

        expected_steps = self._candidate_step_count()
        if len(timesteps) != expected_steps:
            raise ValueError(
                "rmd_action.custom_timesteps length must equal "
                "candidate_steps in logsnr_cap mode, otherwise low_steps + high_steps, "
                f"got len={len(timesteps)} and expected={expected_steps}")

        max_timestep = int(getattr(scheduler.config, "num_train_timesteps", len(scheduler.alphas_cumprod))) - 1
        invalid = [timestep for timestep in timesteps if timestep < 0 or timestep > max_timestep]
        if invalid:
            raise ValueError(
                f"rmd_action.custom_timesteps must be in [0, {max_timestep}], "
                f"got invalid values {invalid}")

        return torch.tensor(timesteps, device=device, dtype=torch.long)

    def _parse_timestep_sequence(self, raw_timesteps):
        if raw_timesteps is None:
            return None
        if isinstance(raw_timesteps, str):
            text = raw_timesteps.strip()
            if not text:
                return None
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            parts = [part for part in text.replace(",", " ").split() if part]
            return [int(part) for part in parts]
        if len(raw_timesteps) == 0:
            return None
        return [int(timestep) for timestep in raw_timesteps]

    def _parse_timestep_choices(self):
        raw_choices = getattr(self.config, "train_custom_timestep_choices", None)
        if raw_choices in (None, ""):
            return []
        if isinstance(raw_choices, str):
            sequences = []
            text = raw_choices.strip()
            for chunk in text.replace("|", ";").split(";"):
                sequence = self._parse_timestep_sequence(chunk)
                if sequence:
                    sequences.append(sequence)
            return sequences
        choices = []
        for item in raw_choices:
            sequence = self._parse_timestep_sequence(item)
            if sequence:
                choices.append(sequence)
        return choices

    def _tensor_from_sequence(
            self,
            scheduler,
            device: torch.device,
            timesteps):
        expected_steps = self._candidate_step_count()
        if len(timesteps) != expected_steps:
            raise ValueError(
                "custom timestep sequence length must equal candidate_steps in "
                "logsnr_cap mode, otherwise low_steps + high_steps, "
                f"got len={len(timesteps)} and expected={expected_steps}")
        if any(timesteps[i] < timesteps[i + 1] for i in range(len(timesteps) - 1)):
            raise ValueError(f"custom timestep sequence must be descending, got {timesteps}")
        max_timestep = int(getattr(scheduler.config, "num_train_timesteps", len(scheduler.alphas_cumprod))) - 1
        invalid = [timestep for timestep in timesteps if timestep < 0 or timestep > max_timestep]
        if invalid:
            raise ValueError(
                f"custom timestep sequence must be in [0, {max_timestep}], "
                f"got invalid values {invalid}")
        return torch.tensor(timesteps, device=device, dtype=torch.long)

    def _make_prev_timesteps(self, timesteps: torch.Tensor) -> torch.Tensor:
        final_timestep = torch.full(
            (1,),
            -1,
            device=timesteps.device,
            dtype=timesteps.dtype)
        return torch.cat([timesteps[1:], final_timestep], dim=0)

    def v0_coarse_prev_timesteps(self, coarse_timesteps: torch.Tensor) -> torch.Tensor:
        if coarse_timesteps.numel() not in (1, 2):
            raise ValueError("V0 requires one or two coarse steps")
        return self._make_prev_timesteps(coarse_timesteps)

    def _split_exact_counts(
            self,
            timesteps: torch.Tensor,
            coarse_steps: int,
            fine_steps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coarse_steps = int(coarse_steps)
        fine_steps = int(fine_steps)
        if coarse_steps < 1 or fine_steps < 1:
            raise ValueError(
                "empirical dual gate requires at least one coarse and one fine step, "
                f"got {coarse_steps}+{fine_steps}")
        total = coarse_steps + fine_steps
        if total > timesteps.numel():
            raise ValueError(
                f"empirical dual gate requested {total} steps from "
                f"a {timesteps.numel()}-step candidate schedule")
        selected = self._cap_timesteps(timesteps, total, single_keep="first")
        coarse = selected[:coarse_steps]
        fine = selected[coarse_steps:coarse_steps + fine_steps]
        return coarse.long(), fine.long(), selected.long()

    def split_timesteps(
            self,
            scheduler,
            device: torch.device,
            boundary_override: Optional[float] = None,
            total_steps_override: Optional[int] = None,
            coarse_steps_override: Optional[int] = None,
            fine_steps_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        total_steps = self._candidate_step_count()
        custom_timesteps = self._parse_custom_timesteps(scheduler, device)
        if custom_timesteps is not None:
            scheduler.set_timesteps(total_steps)
            scheduler.timesteps = custom_timesteps
            timesteps = custom_timesteps
            logsnr = logsnr_from_scheduler(scheduler, timesteps).to(device=device)
            if coarse_steps_override is not None or fine_steps_override is not None:
                if coarse_steps_override is None or fine_steps_override is None:
                    raise ValueError("both empirical coarse/fine overrides are required")
                coarse, fine, selected = self._split_exact_counts(
                    timesteps, coarse_steps_override, fine_steps_override)
                scheduler.timesteps = selected
                selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
                return (
                    coarse, fine, selected, selected_logsnr,
                    self._make_prev_timesteps(selected).long())
            if self._is_logsnr_cap_mode():
                coarse, fine, selected = self._split_by_logsnr_cap(
                    timesteps,
                    logsnr,
                    boundary_override=boundary_override,
                    total_steps_override=total_steps_override)
                scheduler.timesteps = selected
                selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
                prev_timesteps = self._make_prev_timesteps(selected)
                return coarse.long(), fine.long(), selected.long(), selected_logsnr, prev_timesteps.long()
            low_steps = max(0, int(self.config.low_steps))
            high_steps = max(0, int(self.config.high_steps))
            coarse = timesteps[:low_steps]
            fine = timesteps[low_steps:low_steps + high_steps]
            prev_timesteps = self._make_prev_timesteps(timesteps)
            return coarse.long(), fine.long(), timesteps.long(), logsnr, prev_timesteps.long()

        scheduler.set_timesteps(total_steps)
        timesteps = scheduler.timesteps.to(device=device).long()
        logsnr = logsnr_from_scheduler(scheduler, timesteps).to(device=device)

        if coarse_steps_override is not None or fine_steps_override is not None:
            if coarse_steps_override is None or fine_steps_override is None:
                raise ValueError("both empirical coarse/fine overrides are required")
            coarse, fine, selected = self._split_exact_counts(
                timesteps, coarse_steps_override, fine_steps_override)
            scheduler.timesteps = selected
            selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
            return (
                coarse, fine, selected, selected_logsnr,
                self._make_prev_timesteps(selected).long())

        split_mode = getattr(self.config, "logsnr_split_mode", "steps")
        if self._is_logsnr_cap_mode():
            coarse, fine, selected = self._split_by_logsnr_cap(
                timesteps,
                logsnr,
                boundary_override=boundary_override,
                total_steps_override=total_steps_override)
            scheduler.timesteps = selected
            selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
            prev_timesteps = self._make_prev_timesteps(selected)
            return coarse.long(), fine.long(), selected.long(), selected_logsnr, prev_timesteps.long()
        if split_mode in ("steps", "count", "auto"):
            low_steps = max(0, int(self.config.low_steps))
            high_steps = max(0, int(self.config.high_steps))
            coarse = timesteps[:low_steps]
            fine = timesteps[low_steps:low_steps + high_steps]
            return coarse.long(), fine.long(), timesteps, logsnr, None
        if split_mode != "boundary":
            raise ValueError(f"Unsupported rmd logSNR split mode: {split_mode}")

        boundary = (
            float(self.config.logsnr_boundary)
            if boundary_override is None
            else float(boundary_override))
        coarse_candidates = timesteps[logsnr <= boundary]
        fine_candidates = timesteps[logsnr > boundary]

        if coarse_candidates.numel() < self.config.low_steps:
            coarse = timesteps[:self.config.low_steps]
        else:
            coarse = coarse_candidates[:self.config.low_steps]

        if fine_candidates.numel() < self.config.high_steps:
            fine = timesteps[-self.config.high_steps:] if self.config.high_steps > 0 else timesteps[:0]
        else:
            fine = fine_candidates[-self.config.high_steps:] if self.config.high_steps > 0 else timesteps[:0]

        return coarse.long(), fine.long(), timesteps, logsnr, None

    def split_training_timesteps(
            self,
            scheduler,
            device: torch.device,
            boundary_override: Optional[float] = None,
            total_steps_override: Optional[int] = None,
            coarse_steps_override: Optional[int] = None,
            fine_steps_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        choices = self._parse_timestep_choices()
        if not choices:
            return self.split_timesteps(
                scheduler,
                device,
                boundary_override=boundary_override,
                total_steps_override=total_steps_override,
                coarse_steps_override=coarse_steps_override,
                fine_steps_override=fine_steps_override)

        total_steps = self._candidate_step_count()
        idx = int(torch.randint(0, len(choices), (1,)).item())
        timesteps = self._tensor_from_sequence(scheduler, device, choices[idx])
        scheduler.set_timesteps(total_steps)
        scheduler.timesteps = timesteps
        logsnr = logsnr_from_scheduler(scheduler, timesteps).to(device=device)
        if coarse_steps_override is not None or fine_steps_override is not None:
            if coarse_steps_override is None or fine_steps_override is None:
                raise ValueError("both empirical coarse/fine overrides are required")
            coarse, fine, selected = self._split_exact_counts(
                timesteps, coarse_steps_override, fine_steps_override)
            scheduler.timesteps = selected
            selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
            return (
                coarse, fine, selected, selected_logsnr,
                self._make_prev_timesteps(selected).long())
        if self._is_logsnr_cap_mode():
            coarse, fine, selected = self._split_by_logsnr_cap(
                timesteps,
                logsnr,
                boundary_override=boundary_override,
                total_steps_override=total_steps_override)
            scheduler.timesteps = selected
            selected_logsnr = logsnr_from_scheduler(scheduler, selected).to(device=device)
            prev_timesteps = self._make_prev_timesteps(selected)
            return coarse.long(), fine.long(), selected.long(), selected_logsnr, prev_timesteps.long()
        low_steps = max(0, int(self.config.low_steps))
        high_steps = max(0, int(self.config.high_steps))
        coarse = timesteps[:low_steps]
        fine = timesteps[low_steps:low_steps + high_steps]
        prev_timesteps = self._make_prev_timesteps(timesteps)
        return coarse.long(), fine.long(), timesteps.long(), logsnr, prev_timesteps.long()

    def sample_training_timesteps(
            self,
            scheduler,
            batch_size: int,
            device: torch.device,
            segment: str) -> torch.Tensor:
        coarse, fine, _, _, _ = self.split_timesteps(scheduler, device)
        pool = coarse if segment == "coarse" else fine
        if pool.numel() == 0:
            pool = coarse if coarse.numel() > 0 else torch.zeros(1, device=device, dtype=torch.long)
        idx = torch.randint(0, pool.numel(), (batch_size,), device=device)
        return pool[idx].long()

    def _sample_stage(
            self,
            model,
            scheduler,
            sample: torch.Tensor,
            timesteps: torch.Tensor,
            condition_data: Optional[torch.Tensor],
            condition_mask: Optional[torch.Tensor],
            prev_timesteps: Optional[torch.Tensor] = None,
            local_cond=None,
            global_cond=None,
            trace_policy=None,
            trace_stage: str = "stage") -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        last_model_output = None
        last_model_input = None
        last_timestep = None
        for idx, t in enumerate(timesteps):
            if condition_data is not None and condition_mask is not None:
                sample = sample.clone()
                sample[condition_mask] = condition_data[condition_mask]
            model_input = sample
            model_output = model(
                sample=model_input,
                timestep=t,
                local_cond=local_cond,
                global_cond=global_cond)
            trace_active = bool(
                trace_policy is not None and
                getattr(trace_policy, "_rmd_paper_trace_active", False))
            clean_prediction = None
            if trace_active:
                clean_prediction = self._pred_original_from_model_output(
                    scheduler=scheduler,
                    model_output=model_output,
                    timestep=t,
                    sample=model_input)
            if prev_timesteps is None:
                sample = scheduler.step(model_output, t, sample).prev_sample
            else:
                sample = self._ddim_step_with_prev(
                    scheduler=scheduler,
                    model_output=model_output,
                    timestep=t,
                    prev_timestep=prev_timesteps[idx],
                    sample=sample)
            if trace_active:
                trace_policy._rmd_paper_trace_event(
                    f"{trace_stage}_nfe",
                    tensors={
                        "timestep": t,
                        "logsnr": logsnr_from_scheduler(scheduler, t.reshape(1)),
                        "input": model_input,
                        "model_output": model_output,
                        "clean_prediction": clean_prediction,
                        "next_state": sample,
                    },
                    metadata={"stage_step_index": idx})
            last_model_output = model_output
            last_model_input = model_input
            last_timestep = t
        if condition_data is not None and condition_mask is not None:
            sample = sample.clone()
            sample[condition_mask] = condition_data[condition_mask]
        return sample, last_model_output, last_model_input, last_timestep

    def _pred_original_from_model_output(
            self,
            scheduler,
            model_output: torch.Tensor,
            timestep: torch.Tensor,
            sample: torch.Tensor) -> torch.Tensor:
        timestep_int = int(timestep.detach().cpu().item())
        alphas_cumprod = scheduler.alphas_cumprod.to(
            device=sample.device,
            dtype=sample.dtype)
        alpha_prod_t = alphas_cumprod[timestep_int]
        beta_prod_t = 1 - alpha_prod_t
        prediction_type = scheduler.config.prediction_type
        if prediction_type == "epsilon":
            pred_original_sample = (
                sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        elif prediction_type == "sample":
            pred_original_sample = model_output
        elif prediction_type == "v_prediction":
            pred_original_sample = (
                alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output)
        else:
            raise ValueError(
                f"Unsupported scheduler prediction_type for custom timesteps: {prediction_type}")
        if getattr(scheduler.config, "thresholding", False):
            pred_original_sample = scheduler._threshold_sample(pred_original_sample)
        elif getattr(scheduler.config, "clip_sample", False):
            pred_original_sample = pred_original_sample.clamp(
                -scheduler.config.clip_sample_range,
                scheduler.config.clip_sample_range)
        return pred_original_sample

    def _high_frequency_ratio(self, action: torch.Tensor) -> torch.Tensor:
        eps = max(1e-12, float(getattr(self.config, "self_stopping_metric_eps", 1e-6)))
        if action.shape[1] < 2:
            return action.new_zeros((action.shape[0],))
        velocity = action[:, 1:] - action[:, :-1]
        velocity_energy = velocity.reshape(action.shape[0], -1).norm(dim=1)
        if action.shape[1] < 3:
            return action.new_zeros((action.shape[0],))
        accel = velocity[:, 1:] - velocity[:, :-1]
        accel_energy = accel.reshape(action.shape[0], -1).norm(dim=1)
        return accel_energy / velocity_energy.clamp_min(eps)

    def _action_delta(self, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        eps = max(1e-12, float(getattr(self.config, "self_stopping_metric_eps", 1e-6)))
        current_flat = current.reshape(current.shape[0], -1)
        previous_flat = previous.reshape(previous.shape[0], -1)
        return (current_flat - previous_flat).norm(dim=1) / previous_flat.norm(dim=1).clamp_min(eps)

    def _sample_fine_self_stopping(
            self,
            policy,
            scheduler,
            sample: torch.Tensor,
            clean_high: torch.Tensor,
            timesteps: torch.Tensor,
            condition_data: Optional[torch.Tensor],
            condition_mask: Optional[torch.Tensor],
            prev_timesteps: Optional[torch.Tensor] = None,
            local_cond=None,
            global_cond=None,
            coarse_steps: int = 0) -> Tuple[torch.Tensor, Dict[str, float]]:
        if timesteps.numel() == 0:
            return sample, {
                "self_stopping_enabled": True,
                "self_stopping_stop_reason_code": 3.0,
                "self_stopping_converged": 0.0,
                "self_stopping_fine_steps": 0.0,
                "self_stopping_total_steps": float(coarse_steps),
                "self_stopping_action_delta_last": 0.0,
                "self_stopping_action_delta_mean": 0.0,
                "self_stopping_action_delta_max": 0.0,
                "self_stopping_high_ratio_last": 0.0,
                "self_stopping_high_delta_last": 0.0,
                "self_stopping_high_delta_mean": 0.0,
                "self_stopping_high_delta_max": 0.0,
            }

        min_total = max(2, int(getattr(self.config, "self_stopping_min_steps", 2)))
        max_total = max(min_total, int(getattr(self.config, "self_stopping_max_steps", 5)))
        min_fine = max(1, int(getattr(self.config, "self_stopping_min_fine_steps", 1)))
        eps = max(1e-12, float(getattr(self.config, "self_stopping_metric_eps", 1e-6)))
        formula_mode = str(getattr(self.config, "self_stopping_formula_mode", "fixed_and")).lower()
        diagnostics_level = str(getattr(self.config, "runtime_diagnostics_level", "full")).lower()
        full_diagnostics = diagnostics_level in ("full", "debug", "verbose")

        boundary_info = getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}
        contact_score = float(boundary_info.get("contact_score_mean", 0.0))
        difficulty_score = float(boundary_info.get(
            "boundary_source_score_mean",
            boundary_info.get(
                "observer_score_mean",
                boundary_info.get("difficulty_score_mean", contact_score))))
        difficulty_score = max(0.0, min(1.0, difficulty_score))
        contact_tighten = max(0.0, float(getattr(self.config, "self_stopping_contact_tighten", 1.0)))
        tighten = 1.0 + contact_tighten * max(0.0, contact_score)
        action_threshold = (
            float(getattr(self.config, "self_stopping_action_delta_threshold", 0.035))
            / max(eps, tighten))
        high_threshold = (
            float(getattr(self.config, "self_stopping_high_delta_threshold", 0.08))
            / max(eps, tighten))

        previous_clean = clean_high.detach()
        previous_high_ratio = self._high_frequency_ratio(previous_clean)
        action_deltas = []
        high_deltas = []
        high_delta_norms = []
        high_ratios = []
        update_scores = []
        score_thresholds = []
        relative_update_scores = []
        relative_thresholds = []
        signal_to_noise_values = []
        noise_floor_values = []
        continue_gain_values = []
        stop_risk_values = []
        relative_noise_floor_values = []
        logsnr_values = []
        fine_steps = 0
        converged = False
        stop_reason_code = 2.0  # max budget or candidate list exhausted
        first_update_score = None
        first_noise_floor = None
        last_update_score = 0.0
        last_score_threshold = 0.0
        last_relative_update_score = 0.0
        last_relative_threshold = 0.0
        last_signal_to_noise = 0.0
        last_noise_floor = 0.0
        last_continue_gain = 0.0
        last_stop_risk = 0.0
        last_relative_noise_floor = 0.0
        last_logsnr = 0.0

        for idx, t in enumerate(timesteps):
            if coarse_steps + fine_steps >= max_total and fine_steps >= min_fine:
                stop_reason_code = 2.0
                break
            if condition_data is not None and condition_mask is not None:
                sample = sample.clone()
                sample[condition_mask] = condition_data[condition_mask]
            model_input = sample
            model_output = policy.model(
                sample=model_input,
                timestep=t,
                local_cond=local_cond,
                global_cond=global_cond)
            clean_pred = self._pred_original_from_model_output(
                scheduler=scheduler,
                model_output=model_output,
                timestep=t,
                sample=model_input)
            if condition_data is not None and condition_mask is not None:
                clean_pred = clean_pred.clone()
                clean_pred[condition_mask] = condition_data[condition_mask]

            if prev_timesteps is None:
                sample = scheduler.step(model_output, t, sample).prev_sample
            else:
                sample = self._ddim_step_with_prev(
                    scheduler=scheduler,
                    model_output=model_output,
                    timestep=t,
                    prev_timestep=prev_timesteps[idx],
                    sample=sample)
            fine_steps += 1

            action_delta = self._action_delta(clean_pred, previous_clean)
            high_ratio = self._high_frequency_ratio(clean_pred)
            high_delta = (high_ratio - previous_high_ratio).abs()
            high_delta_norm = high_delta / (
                high_ratio.abs() + previous_high_ratio.abs()).clamp_min(eps)
            step_logsnr = logsnr_from_scheduler(
                scheduler,
                t.reshape(1).long()).to(
                    device=sample.device,
                    dtype=sample.dtype).reshape(()).detach()
            # DDIM denoising uncertainty is proportional to sigma / alpha,
            # i.e. exp(-0.5 * logSNR).  The observer score turns that into a
            # task-adaptive tolerance: easy observations may stop once the
            # update is below the remaining noise scale, while difficult
            # contact-rich observations require a smaller update before they
            # spend fewer fine steps.
            rho = torch.exp(-0.5 * step_logsnr)
            update_score = torch.sqrt(action_delta.square() + high_delta_norm.square())
            snr_tolerance = rho * (1.0 - difficulty_score)
            if formula_mode in ("snr_power_update", "snr_scaled_update", "snr_power", "rho_power_update"):
                beta = max(0.05, float(getattr(self.config, "self_stopping_snr_beta", 0.75)))
                eta = max(0.0, float(getattr(self.config, "self_stopping_difficulty_eta", 0.35)))
                weighted_high_delta = rho * high_delta_norm
                update_score = torch.sqrt(action_delta.square() + weighted_high_delta.square())
                snr_tolerance = rho.pow(beta) * math.exp(-eta * difficulty_score)
            elif formula_mode in (
                    "v22_relative_update",
                    "relative_snr_update",
                    "calibrated_relative_update"):
                beta = max(0.05, float(getattr(self.config, "self_stopping_snr_beta", 0.75)))
                eta = max(0.0, float(getattr(self.config, "self_stopping_difficulty_eta", 0.35)))
                high_weight = max(
                    0.0,
                    float(getattr(self.config, "self_stopping_high_delta_weight", 0.25)))
                tolerance_scale = max(
                    0.0,
                    float(getattr(self.config, "self_stopping_tolerance_scale", 0.75)))
                weighted_high_delta = high_weight * rho * high_delta_norm
                update_score = torch.sqrt(action_delta.square() + weighted_high_delta.square())
                snr_tolerance = (
                    rho.pow(beta)
                    * math.exp(-eta * difficulty_score)
                    * (1.0 + tolerance_scale * (1.0 - difficulty_score))
                    / max(eps, tighten))
            elif formula_mode in (
                    "v23_marginal_utility",
                    "v23_logsnr_marginal_utility",
                    "logsnr_marginal_utility",
                    "v24_next_gain",
                    "v24_screen_next_gain",
                    "v24_light_next_gain"):
                beta = max(0.05, float(getattr(self.config, "self_stopping_snr_beta", 2.5)))
                eta = max(0.0, float(getattr(self.config, "self_stopping_difficulty_eta", 0.80)))
                high_weight = max(
                    0.0,
                    float(getattr(self.config, "self_stopping_high_delta_weight", 0.35)))
                weighted_high_delta = high_weight * high_delta_norm
                update_score = torch.sqrt(action_delta.square() + weighted_high_delta.square())
                # The only decision boundary is signal/noise = 1.  The noise
                # floor comes from the current logSNR's sigma/alpha ratio and
                # is relaxed/tightened by the observer difficulty.  Hard,
                # contact-rich observations reduce the floor and therefore
                # keep fine refinement alive longer.
                snr_tolerance = (
                    rho.pow(beta)
                    * math.exp(-eta * difficulty_score)
                    / max(eps, tighten))
            update_score_mean = update_score.detach().mean()
            if first_update_score is None:
                first_update_score = update_score_mean.clamp_min(eps)
            if first_noise_floor is None:
                first_noise_floor = snr_tolerance.detach().clamp_min(eps)
            relative_update_score = update_score_mean / first_update_score.clamp_min(eps)
            signal_to_noise = update_score_mean / snr_tolerance.detach().clamp_min(eps)
            relative_noise_floor = (
                snr_tolerance.detach().clamp_min(eps)
                / first_noise_floor.clamp_min(eps))
            continue_gain = signal_to_noise * (0.5 + 0.5 * difficulty_score)
            stop_risk = relative_noise_floor / max(eps, 0.5 + 0.5 * difficulty_score)
            rel_easy = float(getattr(
                self.config, "self_stopping_relative_threshold_easy", 0.78))
            rel_hard = float(getattr(
                self.config, "self_stopping_relative_threshold_hard", 0.42))
            if rel_easy < rel_hard:
                rel_easy, rel_hard = rel_hard, rel_easy
            relative_threshold = rel_hard + (rel_easy - rel_hard) * (1.0 - difficulty_score)
            update_mean_value = float(update_score_mean.cpu())
            snr_tolerance_value = float(snr_tolerance.detach().cpu())
            relative_update_value = float(relative_update_score.cpu())
            signal_value = float(signal_to_noise.cpu())
            relative_noise_floor_value = float(relative_noise_floor.cpu())
            last_update_score = update_mean_value
            last_score_threshold = snr_tolerance_value
            last_relative_update_score = relative_update_value
            last_relative_threshold = float(relative_threshold)
            last_signal_to_noise = signal_value
            last_noise_floor = snr_tolerance_value
            last_continue_gain = float(continue_gain.cpu()) if full_diagnostics else 0.0
            last_stop_risk = float(stop_risk.cpu()) if full_diagnostics else 0.0
            last_relative_noise_floor = relative_noise_floor_value
            last_logsnr = float(step_logsnr.cpu()) if full_diagnostics else 0.0
            if full_diagnostics:
                action_deltas.append(float(action_delta.detach().mean().cpu()))
                high_deltas.append(float(high_delta.detach().mean().cpu()))
                high_delta_norms.append(float(high_delta_norm.detach().mean().cpu()))
                high_ratios.append(float(high_ratio.detach().mean().cpu()))
                continue_gain_values.append(last_continue_gain)
                stop_risk_values.append(last_stop_risk)
                logsnr_values.append(last_logsnr)
            update_scores.append(update_mean_value)
            score_thresholds.append(snr_tolerance_value)
            relative_update_scores.append(relative_update_value)
            relative_thresholds.append(float(relative_threshold))
            signal_to_noise_values.append(signal_value)
            noise_floor_values.append(snr_tolerance_value)
            relative_noise_floor_values.append(relative_noise_floor_value)

            total_steps = coarse_steps + fine_steps
            if total_steps >= min_total and fine_steps >= min_fine:
                if formula_mode in (
                        "snr_observer_score",
                        "snr_observer",
                        "observer_snr",
                        "distribution_score",
                        "snr_power_update",
                        "snr_scaled_update",
                        "snr_power",
                        "rho_power_update"):
                    should_stop = bool(
                        float(update_score.detach().mean().cpu())
                        <= float(snr_tolerance.detach().cpu()))
                elif formula_mode in (
                        "v22_relative_update",
                        "relative_snr_update",
                        "calibrated_relative_update"):
                    update_mean = float(update_score_mean.cpu())
                    abs_tol = float(snr_tolerance.detach().cpu())
                    rel_score = float(relative_update_score.cpu())
                    should_stop = (
                        update_mean <= abs_tol
                        or (fine_steps > 1 and rel_score <= float(relative_threshold)))
                elif formula_mode in (
                        "v23_marginal_utility",
                        "v23_logsnr_marginal_utility",
                        "logsnr_marginal_utility"):
                    rel_score = relative_update_value
                    rel_floor = relative_noise_floor_value
                    # Stop when the current update no longer rises above the
                    # logSNR-derived noise floor.  After the first fine step,
                    # also stop if the update decays faster than the remaining
                    # noise floor; this is the marginal-utility check that
                    # prevents spending fine steps on vanishing corrections.
                    should_stop = (
                        signal_value <= 1.0
                        or (fine_steps > 1 and rel_score <= rel_floor))
                elif formula_mode in (
                        "v24_next_gain",
                        "v24_screen_next_gain",
                        "v24_light_next_gain"):
                    should_stop = (
                        signal_value <= 1.0
                        or (fine_steps > 1 and relative_update_value <= float(relative_threshold)))
                else:
                    should_stop = (
                        float(action_delta.detach().mean().cpu()) <= action_threshold
                        and float(high_delta.detach().mean().cpu()) <= high_threshold)
                if should_stop:
                    converged = True
                    stop_reason_code = 1.0
                    break
            previous_clean = clean_pred.detach()
            previous_high_ratio = high_ratio.detach()

        if condition_data is not None and condition_mask is not None:
            sample = sample.clone()
            sample[condition_mask] = condition_data[condition_mask]

        def stat(values, fn, default=0.0):
            if not values:
                return default
            return float(fn(values))

        return sample, {
            "self_stopping_enabled": True,
            "self_stopping_stop_reason_code": stop_reason_code,
            "self_stopping_converged": float(converged),
            "self_stopping_fine_steps": float(fine_steps),
            "self_stopping_total_steps": float(coarse_steps + fine_steps),
            "self_stopping_min_steps": float(min_total),
            "self_stopping_max_steps": float(max_total),
            "self_stopping_formula_mode": formula_mode,
            "self_stopping_action_delta_threshold": float(action_threshold),
            "self_stopping_high_delta_threshold": float(high_threshold),
            "self_stopping_score_threshold_last": stat(score_thresholds, lambda xs: xs[-1]),
            "self_stopping_score_threshold_mean": stat(score_thresholds, lambda xs: sum(xs) / len(xs)),
            "self_stopping_update_score_last": stat(update_scores, lambda xs: xs[-1]),
            "self_stopping_update_score_mean": stat(update_scores, lambda xs: sum(xs) / len(xs)),
            "self_stopping_relative_update_score_last": stat(relative_update_scores, lambda xs: xs[-1]),
            "self_stopping_relative_update_score_mean": stat(relative_update_scores, lambda xs: sum(xs) / len(xs)),
            "self_stopping_relative_threshold_last": stat(relative_thresholds, lambda xs: xs[-1]),
            "self_stopping_relative_threshold_mean": stat(relative_thresholds, lambda xs: sum(xs) / len(xs)),
            "self_stopping_signal_to_noise_last": stat(signal_to_noise_values, lambda xs: xs[-1]),
            "self_stopping_signal_to_noise_mean": stat(signal_to_noise_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_noise_floor_last": stat(noise_floor_values, lambda xs: xs[-1]),
            "self_stopping_noise_floor_mean": stat(noise_floor_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_continue_gain_last": stat(continue_gain_values, lambda xs: xs[-1]),
            "self_stopping_continue_gain_mean": stat(continue_gain_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_stop_risk_last": stat(stop_risk_values, lambda xs: xs[-1]),
            "self_stopping_stop_risk_mean": stat(stop_risk_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_relative_noise_floor_last": stat(relative_noise_floor_values, lambda xs: xs[-1]),
            "self_stopping_relative_noise_floor_mean": stat(relative_noise_floor_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_high_delta_weight": float(
                getattr(self.config, "self_stopping_high_delta_weight", 0.25)),
            "self_stopping_tolerance_scale": float(
                getattr(self.config, "self_stopping_tolerance_scale", 0.75)),
            "self_stopping_contact_score": float(contact_score),
            "self_stopping_difficulty_score": float(difficulty_score),
            "self_stopping_logsnr_last": stat(logsnr_values, lambda xs: xs[-1]),
            "self_stopping_logsnr_mean": stat(logsnr_values, lambda xs: sum(xs) / len(xs)),
            "self_stopping_action_delta_last": stat(action_deltas, lambda xs: xs[-1]),
            "self_stopping_action_delta_mean": stat(action_deltas, lambda xs: sum(xs) / len(xs)),
            "self_stopping_action_delta_max": stat(action_deltas, max),
            "self_stopping_high_ratio_last": stat(high_ratios, lambda xs: xs[-1]),
            "self_stopping_high_ratio_mean": stat(high_ratios, lambda xs: sum(xs) / len(xs)),
            "self_stopping_high_delta_last": stat(high_deltas, lambda xs: xs[-1]),
            "self_stopping_high_delta_mean": stat(high_deltas, lambda xs: sum(xs) / len(xs)),
            "self_stopping_high_delta_max": stat(high_deltas, max),
            "self_stopping_high_delta_norm_last": stat(high_delta_norms, lambda xs: xs[-1]),
            "self_stopping_high_delta_norm_mean": stat(high_delta_norms, lambda xs: sum(xs) / len(xs)),
            "self_stopping_high_delta_norm_max": stat(high_delta_norms, max),
        }

    def _ddim_step_with_prev(
            self,
            scheduler,
            model_output: torch.Tensor,
            timestep: torch.Tensor,
            prev_timestep: torch.Tensor,
            sample: torch.Tensor) -> torch.Tensor:
        """DDIM step that follows an explicit custom timestep sequence."""
        timestep_int = int(timestep.detach().cpu().item())
        prev_timestep_int = int(prev_timestep.detach().cpu().item())
        alphas_cumprod = scheduler.alphas_cumprod.to(
            device=sample.device,
            dtype=sample.dtype)
        alpha_prod_t = alphas_cumprod[timestep_int]
        if prev_timestep_int >= 0:
            alpha_prod_t_prev = alphas_cumprod[prev_timestep_int]
        else:
            final_alpha_cumprod = scheduler.final_alpha_cumprod
            if not torch.is_tensor(final_alpha_cumprod):
                final_alpha_cumprod = torch.tensor(final_alpha_cumprod)
            alpha_prod_t_prev = final_alpha_cumprod.to(
                device=sample.device,
                dtype=sample.dtype)
        beta_prod_t = 1 - alpha_prod_t

        prediction_type = scheduler.config.prediction_type
        if prediction_type == "epsilon":
            pred_original_sample = (
                sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
            pred_epsilon = model_output
        elif prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (
                sample - alpha_prod_t.sqrt() * pred_original_sample) / beta_prod_t.sqrt()
        elif prediction_type == "v_prediction":
            pred_original_sample = (
                alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output)
            pred_epsilon = (
                alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample)
        else:
            raise ValueError(
                f"Unsupported scheduler prediction_type for custom timesteps: {prediction_type}")

        if getattr(scheduler.config, "thresholding", False):
            pred_original_sample = scheduler._threshold_sample(pred_original_sample)
        elif getattr(scheduler.config, "clip_sample", False):
            pred_original_sample = pred_original_sample.clamp(
                -scheduler.config.clip_sample_range,
                scheduler.config.clip_sample_range)

        pred_sample_direction = (1 - alpha_prod_t_prev).clamp_min(0).sqrt() * pred_epsilon
        return alpha_prod_t_prev.sqrt() * pred_original_sample + pred_sample_direction

    def _analytic_rms(self, value: torch.Tensor) -> torch.Tensor:
        return value.float().square().flatten(1).mean(dim=1).clamp_min(0.0).sqrt()

    def _analytic_rho_unit(self, scheduler, timestep, reference):
        alpha, sigma = alpha_sigma_from_scheduler(
            scheduler,
            timestep.reshape(1).long(),
            device=reference.device,
            dtype=reference.dtype)
        rho = sigma / alpha.clamp_min(1e-6)
        return rho / (1.0 + rho)

    def _analytic_schedule(self, scheduler, device, dtype):
        """Cache the fixed four-step tensors used by the analytic controller."""
        custom_values = self._parse_timestep_sequence(
            getattr(self.config, "custom_timesteps", None))
        custom_key = tuple(custom_values or ())
        key = (id(scheduler), str(device), dtype, custom_key)
        cached = self._analytic_schedule_cache.get(key)
        if cached is not None:
            return cached

        scheduler.set_timesteps(4)
        if custom_values:
            timesteps = torch.tensor(custom_values, device=device, dtype=torch.long)
            scheduler.timesteps = timesteps
        else:
            timesteps = scheduler.timesteps.to(device=device).long()
        if timesteps.numel() != 4:
            raise ValueError(
                f"analytic dual gate expected four timesteps, got {timesteps.tolist()}")

        alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
        selected = alphas_cumprod.index_select(0, timesteps)
        alpha = selected.clamp_min(1e-12).sqrt()
        sigma = (1.0 - selected).clamp_min(1e-12).sqrt()
        logsnr = torch.log(
            alpha.square().clamp_min(1e-12) /
            sigma.square().clamp_min(1e-12))
        delta_logsnr = (logsnr[1:] - logsnr[:-1]).abs()
        step_scale = delta_logsnr / (1.0 + delta_logsnr)
        rho = sigma / alpha.clamp_min(1e-6)
        rho_unit = rho / (1.0 + rho)
        cached = {
            "timesteps": timesteps,
            "timestep_values": tuple(int(value) for value in timesteps.detach().cpu()),
            "alpha": alpha,
            "sigma": sigma,
            "logsnr": logsnr,
            "logsnr_values": tuple(float(value) for value in logsnr.detach().cpu()),
            "step_scale": step_scale,
            "rho_unit": rho_unit,
            "rho_unit_values": tuple(float(value) for value in rho_unit.detach().cpu()),
        }
        self._analytic_schedule_cache[key] = cached
        return cached

    def _analytic_clean_fast(self, scheduler, schedule, index, model_output, sample):
        prediction_type = str(scheduler.config.prediction_type)
        alpha = schedule["alpha"][index]
        sigma = schedule["sigma"][index]
        if prediction_type == "sample":
            clean = model_output
        elif prediction_type == "epsilon":
            clean = (sample - sigma * model_output) / alpha.clamp_min(1e-6)
        elif prediction_type == "v_prediction":
            clean = alpha * sample - sigma * model_output
        else:
            raise ValueError(
                f"Unsupported scheduler prediction_type for analytic gate: {prediction_type}")
        if getattr(scheduler.config, "thresholding", False):
            clean = scheduler._threshold_sample(clean)
        elif getattr(scheduler.config, "clip_sample", False):
            clean = clean.clamp(-scheduler.config.clip_sample_range,
                                scheduler.config.clip_sample_range)
        return clean

    def _analytic_ddim_step_fast(
            self, scheduler, schedule, index, model_output, sample):
        clean = self._analytic_clean_fast(
            scheduler, schedule, index, model_output, sample)
        alpha = schedule["alpha"][index]
        sigma = schedule["sigma"][index]
        next_alpha = schedule["alpha"][index + 1]
        next_sigma = schedule["sigma"][index + 1]
        if str(scheduler.config.prediction_type) == "sample":
            predicted_noise = (
                sample - alpha * model_output) / sigma.clamp_min(1e-6)
        else:
            predicted_noise = (
                sample - alpha * clean) / sigma.clamp_min(1e-6)
        return next_alpha * clean + next_sigma * predicted_noise

    @torch.no_grad()
    def _sample_analytic_dual_gate(
            self,
            policy,
            condition_data: torch.Tensor,
            condition_mask: torch.Tensor,
            local_cond=None,
            global_cond=None,
            coarse_global_cond=None) -> torch.Tensor:
        """Sequential label-free dual gate with no extra model forwards."""
        scheduler = policy.noise_scheduler
        device = condition_data.device
        dtype = condition_data.dtype
        batch_size, k_high, action_dim = condition_data.shape
        k_low = compute_k_low(k_high, self.config.k_low_ratio)
        candidate_steps = max(4, int(getattr(self.config, "candidate_steps", 4) or 4))
        if candidate_steps != 4:
            raise ValueError(
                "analytic dual gate currently uses the NFE2-4 four-step schedule, "
                f"got candidate_steps={candidate_steps}")
        schedule = self._analytic_schedule(scheduler, device, dtype)
        timesteps = schedule["timesteps"]
        diagnostics_level = str(
            getattr(self.config, "runtime_diagnostics_level", "light")).lower()
        full_diagnostics = diagnostics_level in {"full", "debug", "verbose"}
        ablation_mode = str(
            getattr(self.config, "ablation_mode", "none") or "none").lower()
        gate1_only_ablation = ablation_mode == "gate1_only"
        gate2_only_ablation = ablation_mode == "gate2_only"
        formula = str(
            getattr(self.config, "analytic_dual_gate_formula", "balanced")).lower()
        v32_centered_stage1_formulas = {
            "v32_centered_stage1",
            "v32_centered_persistent",
            "v32_centered_persistent_fine_ema",
            "v32_centered_persistent_fine_ema_structure",
        }
        v32_persistent_stage2_formulas = {
            "v32_centered_persistent",
            "v32_centered_persistent_fine_ema",
            "v32_centered_persistent_fine_ema_structure",
        }
        v32_fine_ema_formulas = {
            "v32_centered_persistent_fine_ema",
            "v32_centered_persistent_fine_ema_structure",
        }
        v32_fine_centered_formulas = {
            "v32_centered_persistent_fine_ema_structure",
        }
        persistent_fine_evidence_gate = formula in {
            "handoff_persistent_evidence",
            "stagecal_persistent_evidence",
            "handoff_midband_evidence",
            "stagecal_midband_evidence",
            "handoff_conditional_midband_evidence",
            "stagecal_conditional_midband_evidence",
        }
        midband_fine_evidence_gate = formula in {
            "handoff_midband_evidence",
            "stagecal_midband_evidence",
            "handoff_conditional_midband_evidence",
            "stagecal_conditional_midband_evidence",
        }
        conditional_midband_fine_evidence_gate = formula in {
            "handoff_conditional_midband_evidence",
            "stagecal_conditional_midband_evidence",
        }
        independent_fine_gate = formula in {
            "handoff_independent", "dual_gate_independent", "handoff_v29",
            "handoff_persistent", "handoff_persistence", "handoff_v30",
            "handoff_structure_coarse", "handoff_structure_fine",
            "handoff_structure_both", *v32_centered_stage1_formulas,
            "handoff_persistent_evidence", "stagecal_persistent_evidence",
            "handoff_midband_evidence", "stagecal_midband_evidence",
            "handoff_conditional_midband_evidence",
            "stagecal_conditional_midband_evidence"}
        calibrated_handoff = formula in {
            "handoff_calibrated", "handoff_light", "handoff_margin_v2",
            "handoff_independent", "dual_gate_independent", "handoff_v29",
            "handoff_persistent", "handoff_persistence", "handoff_v30",
            "handoff_structure_coarse", "handoff_structure_fine",
            "handoff_structure_both", *v32_centered_stage1_formulas,
            "handoff_persistent_evidence", "stagecal_persistent_evidence",
            "handoff_midband_evidence", "stagecal_midband_evidence",
            "handoff_conditional_midband_evidence",
            "stagecal_conditional_midband_evidence"}
        persistent_coarse_gate = formula in {
            "handoff_persistent", "handoff_persistence", "handoff_v30",
            "handoff_structure_coarse", "handoff_structure_both",
            *v32_persistent_stage2_formulas}
        structure_coarse_gate = formula in {
            "handoff_structure_coarse", "handoff_structure_both"}
        structure_fine_gate = formula in {
            "handoff_structure_fine", "handoff_structure_both"}
        centered_coarse_gate = formula in v32_centered_stage1_formulas
        inverse_structure_stage2_gate = formula in v32_persistent_stage2_formulas
        fine_ema_gate = formula in v32_fine_ema_formulas
        centered_fine_gate = formula in v32_fine_centered_formulas
        prediction_is_sample = str(scheduler.config.prediction_type) == "sample"

        observer = getattr(policy, "_last_rmd_analytic_dual_gate_observer", {}) or {}
        zero = condition_data.new_zeros((batch_size,))

        def observer_value(name):
            value = observer.get(name, zero)
            if not torch.is_tensor(value):
                value = condition_data.new_full((batch_size,), float(value))
            value = value.to(device=device, dtype=dtype).reshape(-1)
            if value.numel() == 1 and batch_size > 1:
                value = value.expand(batch_size)
            return value

        geometry = observer_value("geometry")
        precision = observer_value("precision")
        wg = float(getattr(self.config, "analytic_geometry_weight", 0.5))
        wv = float(getattr(self.config, "analytic_span_weight", 0.5))
        wp = float(getattr(self.config, "analytic_precision_weight", 0.5))
        wh = float(getattr(self.config, "analytic_high_weight", 0.5))
        wfp = float(getattr(self.config, "analytic_fine_precision_weight", 0.5))
        wfh = max(0.0, float(
            getattr(self.config, "analytic_fine_handoff_weight", 0.0)))
        wfn = max(0.0, float(
            getattr(self.config, "analytic_fine_noise_weight", 0.0)))
        kappa_c = max(1e-6, float(getattr(self.config, "analytic_coarse_kappa", 1.0)))
        configured_kappa_c_step1 = float(
            getattr(self.config, "analytic_coarse_kappa_step1", -1.0))
        configured_kappa_c_step2 = float(
            getattr(self.config, "analytic_coarse_kappa_step2", -1.0))
        kappa_c_step1 = (
            max(1e-6, configured_kappa_c_step1)
            if configured_kappa_c_step1 > 0.0 else kappa_c)
        kappa_c_step2 = (
            max(1e-6, configured_kappa_c_step2)
            if configured_kappa_c_step2 > 0.0 else kappa_c)
        coarse_stage1_ema_decay = min(0.999, max(0.0, float(
            getattr(self.config, "analytic_coarse_stage1_ema_decay", 0.0))))
        coarse_stage1_ema_weight = min(1.0, max(0.0, float(
            getattr(self.config, "analytic_coarse_stage1_ema_weight", 0.0))))
        coarse_stage2_raw_weight = max(0.0, float(
            getattr(self.config, "analytic_coarse_stage2_raw_weight", 1.0)))
        coarse_persistence_weight = max(0.0, float(
            getattr(self.config, "analytic_coarse_persistence_weight", 0.0)))
        coarse_persistence_floor = max(1e-6, float(
            getattr(self.config, "analytic_coarse_persistence_floor", 0.1)))
        coarse_persistence_raw_ceiling = max(0.0, float(
            getattr(
                self.config,
                "analytic_coarse_persistence_raw_ceiling",
                1.0)))
        coarse_persistence_temperature = max(1e-6, float(
            getattr(
                self.config,
                "analytic_coarse_persistence_temperature",
                0.1)))
        coarse_span_persistence_weight = max(0.0, float(
            getattr(
                self.config,
                "analytic_coarse_span_persistence_weight",
                0.0)))
        coarse_structure_weight = max(0.0, float(
            getattr(self.config, "analytic_coarse_structure_weight", 0.0)))
        coarse_structure_cap = min(1.0, max(0.0, float(
            getattr(self.config, "analytic_coarse_structure_cap", 0.3))))
        coarse_centered_structure_weight = float(getattr(
            self.config, "analytic_coarse_centered_structure_weight", 0.0))
        coarse_structure_center = min(0.999, max(0.0, float(getattr(
            self.config, "analytic_coarse_structure_center", 0.0982))))
        coarse_structure_scale = max(1e-6, float(getattr(
            self.config, "analytic_coarse_structure_scale", 0.0296)))
        coarse_centered_temperature = max(1e-6, float(getattr(
            self.config, "analytic_coarse_centered_temperature", 0.35)))
        coarse_inverse_structure_weight = float(getattr(
            self.config, "analytic_coarse_inverse_structure_weight", 0.0))
        kappa_f = max(1e-6, float(getattr(self.config, "analytic_fine_kappa", 1.0)))
        configured_kappa_f_step2 = float(
            getattr(self.config, "analytic_fine_kappa_step2", -1.0))
        configured_kappa_f_step3 = float(
            getattr(self.config, "analytic_fine_kappa_step3", -1.0))
        kappa_f_step2 = (
            max(1e-6, configured_kappa_f_step2)
            if configured_kappa_f_step2 > 0.0 else kappa_f)
        kappa_f_step3 = (
            max(1e-6, configured_kappa_f_step3)
            if configured_kappa_f_step3 > 0.0 else kappa_f)
        fine_structure_weight = max(0.0, float(
            getattr(self.config, "analytic_fine_structure_weight", 0.0)))
        fine_structure_cap = min(1.0, max(0.0, float(
            getattr(self.config, "analytic_fine_structure_cap", 0.3))))
        fine_ema_decay = min(0.999, max(0.0, float(getattr(
            self.config, "analytic_fine_ema_decay", 0.0))))
        fine_centered_structure_weight = float(getattr(
            self.config, "analytic_fine_centered_structure_weight", 0.0))
        fine_structure_center = min(0.999, max(0.0, float(getattr(
            self.config, "analytic_fine_structure_center", 0.1214))))
        fine_structure_scale = max(1e-6, float(getattr(
            self.config, "analytic_fine_structure_scale", 0.0321)))
        fine_centered_temperature = max(1e-6, float(getattr(
            self.config, "analytic_fine_centered_temperature", 0.5)))
        fine_evidence_decay = min(0.999, max(0.0, float(getattr(
            self.config, "analytic_fine_evidence_decay", 0.95))))
        fine_evidence_warmup = max(1, int(getattr(
            self.config, "analytic_fine_evidence_warmup", 4)))
        fine_evidence_gain = max(0.0, float(getattr(
            self.config, "analytic_fine_evidence_gain", 0.25)))
        fine_evidence_step2_center = min(1.0, max(0.0, float(getattr(
            self.config, "analytic_fine_evidence_step2_center", 0.25115))))
        fine_evidence_step3_low = min(1.0, max(0.0, float(getattr(
            self.config, "analytic_fine_evidence_step3_low", 0.58990))))
        fine_evidence_step3_high = min(1.0, max(
            fine_evidence_step3_low,
            float(getattr(
                self.config, "analytic_fine_evidence_step3_high", 0.67035))))
        fine_evidence_gate1_low = max(0.0, float(getattr(
            self.config, "analytic_fine_evidence_gate1_low", 0.50585)))
        fine_evidence_gate1_high = max(
            fine_evidence_gate1_low,
            float(getattr(
                self.config, "analytic_fine_evidence_gate1_high", 0.73030)))

        low = torch.randn((batch_size, k_low, action_dim), dtype=dtype, device=device)
        trace_active = bool(getattr(policy, "_rmd_paper_trace_active", False))
        if trace_active:
            policy._rmd_paper_trace_event(
                "coarse_initial_noise",
                tensors={"initial_coarse_noisy_action": low},
                metadata={"temporal_length": int(k_low)})
        previous_clean = None
        coarse_steps = 0
        coarse_ratio = zero
        coarse_error = zero
        coarse_span = zero
        previous_coarse_error = None
        previous_coarse_span = None
        coarse_error_persistence = zero
        coarse_span_persistence = zero
        coarse_persistence_signal = zero
        coarse_persistence_soft_gate = zero
        coarse_structure = zero
        coarse_structure_step1 = zero
        coarse_clean = None
        coarse_pred = None
        coarse_input = None
        coarse_last_index = 0
        executed_indices = []
        coarse_ratio_history = []
        coarse_error_history = []
        gate1_checks = 0
        gate1_continues = 0
        gate1_score_sum = 0.0
        gate1_raw_score_sum = 0.0
        gate1_threshold_sum = 0.0
        gate1_margin_sum = 0.0
        gate1_index_checks = [0, 0]
        gate1_index_continues = [0, 0]
        gate1_index_score_sums = [0.0, 0.0]
        gate1_index_raw_score_sums = [0.0, 0.0]
        gate1_index_threshold_sums = [0.0, 0.0]
        gate1_index_error_persistence_sums = [0.0, 0.0]
        gate1_index_span_persistence_sums = [0.0, 0.0]
        gate1_index_persistence_signal_sums = [0.0, 0.0]
        gate1_index_persistence_soft_gate_sums = [0.0, 0.0]
        gate1_index_structure_sums = [0.0, 0.0]
        coarse_handoff_score = 0.0

        for index in range(3):
            timestep = timesteps[index]
            coarse_input = low
            coarse_pred = policy.coarse_model(
                sample=coarse_input,
                timestep=timestep,
                local_cond=local_cond,
                global_cond=global_cond if coarse_global_cond is None else coarse_global_cond)
            coarse_clean = self._analytic_clean_fast(
                scheduler, schedule, index, coarse_pred, coarse_input)
            coarse_steps += 1
            coarse_last_index = index
            executed_indices.append(index)

            if trace_active:
                policy._rmd_paper_trace_event(
                    "coarse_nfe",
                    tensors={
                        "timestep": timestep,
                        "logsnr": schedule["logsnr"][index],
                        "input": coarse_input,
                        "model_output": coarse_pred,
                        "clean_prediction": coarse_clean,
                    },
                    metadata={"stage_step_index": index})

            if coarse_steps >= 3 and not full_diagnostics:
                if trace_active:
                    policy._rmd_paper_trace_event(
                        "gate1_decision",
                        metadata={
                            "stage_step_index": index,
                            "decision": "handoff",
                            "reason": "maximum_coarse_steps_reached",
                        })
                low = coarse_clean
                break

            clean_scale = self._analytic_rms(coarse_clean).clamp_min(1e-6)
            if previous_clean is None:
                predicted_noise = (
                    coarse_input - schedule["alpha"][index] * coarse_clean
                ) / schedule["sigma"][index].clamp_min(1e-6)
                noise_rms = self._analytic_rms(predicted_noise)
                coarse_error = noise_rms / (1.0 + noise_rms)
            else:
                coarse_error = self._analytic_rms(
                    coarse_clean - previous_clean) / clean_scale
            if coarse_clean.shape[1] > 1:
                coarse_span = self._analytic_rms(
                    coarse_clean[:, 1:] - coarse_clean[:, :-1]) / clean_scale
            else:
                coarse_span = zero
            coarse_structure = (
                coarse_span / (coarse_error + coarse_span + 1e-6)
            ).clamp(min=0.0, max=coarse_structure_cap)
            if index == 0:
                coarse_structure_step1 = coarse_structure.detach()
            coarse_need = schedule["step_scale"][min(index, 2)] * (
                coarse_error + wg * geometry + wv * coarse_span)
            if calibrated_handoff:
                coarse_ratio = coarse_need / schedule["rho_unit"][index].clamp_min(1e-6)
            else:
                handoff_need = schedule["rho_unit"][index] * (1.0 + wp * precision)
                coarse_ratio = coarse_need / handoff_need.clamp_min(1e-6)
            stage_kappa_c = kappa_c_step1 if index == 0 else kappa_c_step2
            coarse_decision_ratio = coarse_ratio
            coarse_decision_log_margin = None
            if structure_coarse_gate and index == 0:
                coarse_decision_ratio = coarse_ratio * (
                    1.0 + coarse_structure_weight * coarse_structure)
            if (
                    persistent_coarse_gate and index == 1 and
                    previous_coarse_error is not None and
                    previous_coarse_span is not None):
                coarse_error_persistence = coarse_error / (
                    coarse_error + previous_coarse_error + 1e-6)
                coarse_span_persistence = coarse_span / (
                    coarse_span + previous_coarse_span + 1e-6)
                coarse_persistence_signal = torch.sqrt(
                    coarse_error_persistence.clamp_min(0.0)) / (
                        coarse_ratio + coarse_persistence_floor)
                coarse_persistence_soft_gate = torch.sigmoid(
                    (coarse_persistence_raw_ceiling - coarse_ratio) /
                    coarse_persistence_temperature)
                coarse_decision_ratio = (
                    coarse_stage2_raw_weight * coarse_ratio +
                    coarse_persistence_weight * coarse_persistence_signal *
                    coarse_persistence_soft_gate +
                    coarse_span_persistence_weight *
                    (coarse_span_persistence - 0.5).abs())
            if centered_coarse_gate and index == 0:
                raw_log_margin = torch.log(
                    (coarse_ratio + 1e-6) / (stage_kappa_c + 1e-6))
                structure_z = ((
                    coarse_structure - coarse_structure_center
                ) / coarse_structure_scale).clamp(min=-2.0, max=2.0)
                coarse_decision_log_margin = (
                    raw_log_margin +
                    coarse_centered_structure_weight * structure_z *
                    torch.exp(
                        -raw_log_margin.abs() / coarse_centered_temperature))
            elif (
                    inverse_structure_stage2_gate and index == 1 and
                    previous_coarse_error is not None and
                    previous_coarse_span is not None):
                persistence_score = (
                    coarse_persistence_signal * coarse_persistence_soft_gate)
                persistence_log_margin = torch.log(
                    (persistence_score + 1e-6) /
                    (stage_kappa_c + 1e-6))
                inverse_structure = torch.log(
                    (1.0 - coarse_structure_step1 + 1e-6) /
                    (1.0 - coarse_structure_center + 1e-6))
                coarse_decision_log_margin = (
                    persistence_log_margin +
                    coarse_inverse_structure_weight * inverse_structure)
            if full_diagnostics:
                coarse_ratio_history.append(coarse_ratio.detach())
                coarse_error_history.append(coarse_error.detach())
            if coarse_decision_log_margin is not None:
                coarse_raw_score = float(coarse_ratio.mean().item())
                mean_log_margin = float(
                    coarse_decision_log_margin.mean().item())
                coarse_score = stage_kappa_c * math.exp(
                    max(-20.0, min(20.0, mean_log_margin)))
                (
                    coarse_error_persistence_score,
                    coarse_span_persistence_score,
                    coarse_persistence_signal_score,
                    coarse_persistence_soft_gate_score,
                ) = torch.stack([
                    coarse_error_persistence.mean(),
                    coarse_span_persistence.mean(),
                    coarse_persistence_signal.mean(),
                    coarse_persistence_soft_gate.mean(),
                ]).detach().cpu().tolist()
            elif coarse_decision_ratio is coarse_ratio:
                coarse_raw_score = float(coarse_ratio.mean().item())
                coarse_score = coarse_raw_score
                coarse_error_persistence_score = 0.0
                coarse_span_persistence_score = 0.0
                coarse_persistence_signal_score = 0.0
                coarse_persistence_soft_gate_score = 0.0
            else:
                (
                    coarse_raw_score,
                    coarse_score,
                    coarse_error_persistence_score,
                    coarse_span_persistence_score,
                    coarse_persistence_signal_score,
                    coarse_persistence_soft_gate_score,
                ) = torch.stack([
                    coarse_ratio.mean(),
                    coarse_decision_ratio.mean(),
                    coarse_error_persistence.mean(),
                    coarse_span_persistence.mean(),
                    coarse_persistence_signal.mean(),
                    coarse_persistence_soft_gate.mean(),
                ]).detach().cpu().tolist()
            coarse_structure_score = (
                float(coarse_structure.mean().item())
                if (
                    structure_coarse_gate or structure_fine_gate or
                    centered_coarse_gate or centered_fine_gate)
                else 0.0)
            if (
                    persistent_coarse_gate and index == 0 and
                    coarse_stage1_ema_weight > 0.0):
                previous_ema = getattr(
                    policy, "_rmd_analytic_gate1_score_ema", None)
                if previous_ema is None:
                    coarse_score_ema = coarse_score
                else:
                    coarse_score_ema = (
                        coarse_stage1_ema_decay * float(previous_ema) +
                        (1.0 - coarse_stage1_ema_decay) * coarse_score)
                policy._rmd_analytic_gate1_score_ema = coarse_score_ema
                coarse_score = (
                    (1.0 - coarse_stage1_ema_weight) * coarse_score +
                    coarse_stage1_ema_weight * coarse_score_ema)
            coarse_handoff_score = coarse_raw_score
            should_continue = bool(coarse_score > stage_kappa_c)
            if gate2_only_ablation:
                should_continue = coarse_steps < 2
            if trace_active:
                policy._rmd_paper_trace_event(
                    "gate1_decision",
                    tensors={
                        "coarse_error": coarse_error,
                        "coarse_span": coarse_span,
                        "coarse_structure": coarse_structure,
                        "coarse_ratio": coarse_ratio,
                    },
                    metadata={
                        "stage_step_index": index,
                        "evidence_score": coarse_score,
                        "raw_evidence_score": coarse_raw_score,
                        "decision_boundary": stage_kappa_c,
                        "decision": "continue_coarse" if should_continue else "handoff",
                    })
            if coarse_steps < 3:
                gate1_checks += 1
                gate1_continues += int(should_continue)
                gate1_score_sum += coarse_score
                gate1_raw_score_sum += coarse_raw_score
                gate1_threshold_sum += stage_kappa_c
                gate1_margin_sum += coarse_score - stage_kappa_c
                gate1_index_checks[index] += 1
                gate1_index_continues[index] += int(should_continue)
                gate1_index_score_sums[index] += coarse_score
                gate1_index_raw_score_sums[index] += coarse_raw_score
                gate1_index_threshold_sums[index] += stage_kappa_c
                gate1_index_error_persistence_sums[index] += (
                    coarse_error_persistence_score)
                gate1_index_span_persistence_sums[index] += (
                    coarse_span_persistence_score)
                gate1_index_persistence_signal_sums[index] += (
                    coarse_persistence_signal_score)
                gate1_index_persistence_soft_gate_sums[index] += (
                    coarse_persistence_soft_gate_score)
                gate1_index_structure_sums[index] += coarse_structure_score
            if coarse_steps >= 3 or not should_continue:
                low = coarse_clean
                break
            if prediction_is_sample:
                low = self._analytic_ddim_step_fast(
                    scheduler, schedule, index, coarse_pred, coarse_input)
            else:
                low = self._ddim_step_with_prev(
                    scheduler=scheduler,
                    model_output=coarse_pred,
                    timestep=timestep,
                    prev_timestep=timesteps[index + 1],
                    sample=coarse_input)
            if trace_active:
                policy._rmd_paper_trace_event(
                    "coarse_next_state",
                    tensors={"next_coarse_noisy_state": low},
                    metadata={"stage_step_index": index})
            previous_clean = coarse_clean.detach()
            previous_coarse_error = coarse_error.detach()
            previous_coarse_span = coarse_span.detach()

        clean_high = upsample_action(
            low, k_high, mode=self.config.downsample_mode
            if self.config.downsample_mode == "orthogonal" else "linear")
        predicted_noise_high = None
        if self.config.use_predicted_noise_reinject and coarse_input is not None:
            coarse_noise = (
                coarse_input - schedule["alpha"][coarse_last_index] * coarse_clean
            ) / schedule["sigma"][coarse_last_index].clamp_min(1e-6)
            predicted_noise_high = upsample_action(
                coarse_noise, k_high, mode=self.config.downsample_mode
                if self.config.downsample_mode == "orthogonal" else "linear")

        if independent_fine_gate:
            fine_indices = tuple(range(coarse_steps, 4))
        else:
            fine_indices = (2, 3) if coarse_steps == 2 else (3,)
        if gate1_only_ablation:
            fine_indices = fine_indices[:1]
        fine_start_index = fine_indices[0]
        fine_start = timesteps[fine_start_index].expand(batch_size)
        sigma_scale = self._adaptive_reinject_sigma_scale(
            clean_high=clean_high, scheduler=scheduler, timesteps=fine_start)
        use_fast_reinject = (
            predicted_noise_high is None and
            not bool(getattr(self.config, "adaptive_sigma_enabled", False)) and
            str(self.config.reinject_mode) in {"forward", "forward_gaussian", "additive"})
        if use_fast_reinject:
            gaussian = torch.randn_like(clean_high)
            scaled_noise = float(sigma_scale) * schedule["sigma"][fine_start_index] * gaussian
            if str(self.config.reinject_mode) in {"forward", "forward_gaussian"}:
                high = schedule["alpha"][fine_start_index] * clean_high + scaled_noise
            else:
                high = clean_high + scaled_noise
            reinject_details = (
                {
                    "alpha": schedule["alpha"][fine_start_index],
                    "sigma": schedule["sigma"][fine_start_index],
                    "sigma_scale": clean_high.new_tensor(float(sigma_scale)),
                    "gaussian": gaussian,
                    "noise_mix": gaussian,
                    "predicted_noise_high": predicted_noise_high,
                }
                if trace_active else None)
        else:
            reinject_result = reinject_noise(
                clean_high=clean_high,
                scheduler=scheduler,
                timesteps=fine_start,
                reinject_alpha=self.config.reinject_alpha,
                predicted_noise_high=predicted_noise_high,
                sigma_scale=sigma_scale,
                mode=self.config.reinject_mode,
                return_details=trace_active)
            if trace_active:
                high, reinject_details = reinject_result
            else:
                high = reinject_result
                reinject_details = None
        if trace_active:
            policy._rmd_paper_trace_event(
                "cross_resolution_bridge",
                tensors={
                    "coarse_action_skeleton": low,
                    "upsampled_clean_action": clean_high,
                    "sampled_epsilon": reinject_details["gaussian"],
                    "mixed_epsilon": reinject_details["noise_mix"],
                    "predicted_epsilon": reinject_details["predicted_noise_high"],
                    "alpha": reinject_details["alpha"],
                    "sigma": reinject_details["sigma"],
                    "sigma_scale": reinject_details["sigma_scale"],
                    "fine_initial_noisy_state": high,
                    "fine_start_timestep": fine_start,
                    "fine_start_logsnr": schedule["logsnr"][fine_start_index],
                },
                metadata={
                    "upsample_mode": (
                        "orthogonal" if self.config.downsample_mode == "orthogonal"
                        else "linear"),
                    "reinject_mode": str(self.config.reinject_mode),
                    "bridge_network_evaluations": 0,
                    "coarse_temporal_length": int(k_low),
                    "fine_temporal_length": int(k_high),
                })
        fine_steps = 0
        fine_ratio = zero
        fine_disagreement = zero
        fine_high_delta = zero
        previous_fine_clean = clean_high
        gate2_checks = 0
        gate2_continues = 0
        gate2_score_sum = 0.0
        gate2_raw_score_sum = 0.0
        gate2_threshold_sum = 0.0
        gate2_margin_sum = 0.0
        gate2_index_checks = [0, 0, 0, 0]
        gate2_index_continues = [0, 0, 0, 0]
        gate2_index_score_sums = [0.0, 0.0, 0.0, 0.0]
        gate2_index_raw_score_sums = [0.0, 0.0, 0.0, 0.0]
        gate2_index_threshold_sums = [0.0, 0.0, 0.0, 0.0]
        gate2_index_structure_sums = [0.0, 0.0, 0.0, 0.0]
        gate2_index_structure_multiplier_sums = [0.0, 0.0, 0.0, 0.0]
        fine_evidence_state = getattr(
            policy, "_rmd_analytic_gate2_evidence_state", None)
        fine_evidence_need = None
        fine_evidence_branches = (False, False, False)
        fine_evidence_confidence = 0.0
        fine_evidence_threshold_scale = 1.0
        if persistent_fine_evidence_gate:
            if midband_fine_evidence_gate:
                fine_evidence_need, fine_evidence_branches = (
                    self._midband_fine_evidence_need(
                        state=fine_evidence_state,
                        warmup=fine_evidence_warmup,
                        step2_rate_low=fine_evidence_step2_center,
                        step2_rate_high=fine_evidence_step3_low,
                        step2_score_low=fine_evidence_gate1_low))
            else:
                fine_evidence_need, fine_evidence_branches = (
                    self._persistent_fine_evidence_need(
                        state=fine_evidence_state,
                        warmup=fine_evidence_warmup,
                        step2_center=fine_evidence_step2_center,
                        step3_low=fine_evidence_step3_low,
                        step3_high=fine_evidence_step3_high,
                        gate1_low=fine_evidence_gate1_low,
                        gate1_high=fine_evidence_gate1_high))
            evidence_count = int(
                (fine_evidence_state or {}).get("count", 0))
            fine_evidence_confidence = min(
                1.0, evidence_count / float(fine_evidence_warmup))
            if fine_evidence_need is not None:
                if midband_fine_evidence_gate:
                    # The calibrated band is an additive refinement cue. Tasks
                    # outside it retain the unmodified StageCal-D threshold.
                    if fine_evidence_need:
                        fine_evidence_threshold_scale = math.exp(
                            -fine_evidence_gain * fine_evidence_confidence)
                else:
                    direction = -1.0 if fine_evidence_need else 1.0
                    fine_evidence_threshold_scale = math.exp(
                        direction * fine_evidence_gain *
                        fine_evidence_confidence)

        for fine_position, timestep_index in enumerate(fine_indices):
            timestep = timesteps[timestep_index]
            if condition_data is not None and condition_mask is not None:
                high = high.clone()
                high[condition_mask] = condition_data[condition_mask]
            model_input = high
            model_output = policy.model(
                sample=model_input,
                timestep=timestep,
                local_cond=local_cond,
                global_cond=global_cond)
            fine_clean = self._analytic_clean_fast(
                scheduler, schedule, timestep_index, model_output, model_input)
            if condition_data is not None and condition_mask is not None:
                fine_clean = fine_clean.clone()
                fine_clean[condition_mask] = condition_data[condition_mask]
            fine_steps += 1
            executed_indices.append(timestep_index)
            if trace_active:
                policy._rmd_paper_trace_event(
                    "fine_nfe",
                    tensors={
                        "timestep": timestep,
                        "logsnr": schedule["logsnr"][timestep_index],
                        "input": model_input,
                        "model_output": model_output,
                        "clean_prediction": fine_clean,
                    },
                    metadata={
                        "fine_step_index": fine_position,
                        "schedule_index": timestep_index,
                    })
            can_continue = (
                fine_position < len(fine_indices) - 1
                if independent_fine_gate
                else coarse_steps == 2 and fine_position == 0)
            if not can_continue:
                if trace_active:
                    policy._rmd_paper_trace_event(
                        "gate2_decision",
                        metadata={
                            "fine_step_index": fine_position,
                            "schedule_index": timestep_index,
                            "decision": "stop",
                            "reason": "maximum_available_fine_steps_reached",
                        })
                high = fine_clean
                break
            fine_scale = self._analytic_rms(fine_clean).clamp_min(1e-6)
            fine_disagreement = self._analytic_rms(
                fine_clean - previous_fine_clean) / fine_scale
            if fine_ema_gate:
                fine_ratio = fine_disagreement
                fine_raw_score = float(fine_ratio.mean().item())
                previous_ema = getattr(
                    policy, "_rmd_analytic_gate2_score_ema", None)
                if previous_ema is None:
                    fine_score_ema = fine_raw_score
                else:
                    fine_score_ema = (
                        fine_ema_decay * float(previous_ema) +
                        (1.0 - fine_ema_decay) * fine_raw_score)
                policy._rmd_analytic_gate2_score_ema = fine_score_ema
                fine_threshold = kappa_f
                fine_structure_score = float(
                    coarse_structure_step1.clamp(
                        max=fine_structure_cap).mean().item())
                fine_structure_multiplier = 1.0
                if centered_fine_gate:
                    raw_log_margin = math.log(
                        (fine_score_ema + 1e-6) /
                        (fine_threshold + 1e-6))
                    structure_z = max(-2.0, min(
                        2.0,
                        (fine_structure_score - fine_structure_center) /
                        fine_structure_scale))
                    corrected_log_margin = (
                        raw_log_margin +
                        fine_centered_structure_weight * structure_z *
                        math.exp(
                            -abs(raw_log_margin) /
                            fine_centered_temperature))
                    fine_score = fine_threshold * math.exp(max(
                        -20.0, min(20.0, corrected_log_margin)))
                    fine_structure_multiplier = (
                        fine_score / max(fine_score_ema, 1e-6))
                else:
                    fine_score = fine_score_ema
            elif independent_fine_gate:
                fine_ratio = fine_disagreement
                stage_kappa_f = (
                    kappa_f_step2 if timestep_index == 1 else
                    kappa_f_step3 if timestep_index == 2 else
                    kappa_f)
                handoff_pressure = max(
                    0.0, min(1.0, coarse_handoff_score / kappa_c))
                noise_excess = max(
                    0.0,
                    schedule["rho_unit_values"][timestep_index] -
                    schedule["rho_unit_values"][2])
                noise_floor = stage_kappa_f + wfn * noise_excess
                fine_threshold = noise_floor * (
                    1.0 + wfh * (1.0 - handoff_pressure))
                if persistent_fine_evidence_gate:
                    fine_threshold *= fine_evidence_threshold_scale
                fine_structure_score = 0.0
                fine_structure_multiplier = 1.0
                if structure_fine_gate and timestep_index == 2:
                    fine_structure_score = float(
                        coarse_structure_step1.clamp(
                            max=fine_structure_cap).mean().item())
                    fine_structure_multiplier = (
                        1.0 + fine_structure_weight * fine_structure_score)
                    fine_threshold = fine_threshold / fine_structure_multiplier
            elif calibrated_handoff:
                fine_ratio = fine_disagreement
                fine_threshold = kappa_f
                fine_structure_score = 0.0
                fine_structure_multiplier = 1.0
                if full_diagnostics:
                    previous_ratio = self._high_frequency_ratio(previous_fine_clean)
                    current_ratio = self._high_frequency_ratio(fine_clean)
                    fine_high_delta = (current_ratio - previous_ratio).abs() / (
                        1.0 + current_ratio.abs() + previous_ratio.abs())
            else:
                previous_ratio = self._high_frequency_ratio(previous_fine_clean)
                current_ratio = self._high_frequency_ratio(fine_clean)
                fine_high_delta = (current_ratio - previous_ratio).abs() / (
                    1.0 + current_ratio.abs() + previous_ratio.abs())
                fine_need = schedule["step_scale"][timestep_index] * torch.sqrt(
                    (fine_disagreement.square() + wh * fine_high_delta.square()).clamp_min(0.0))
                fine_need = fine_need * (1.0 + wfp * precision)
                fine_ratio = fine_need / schedule["rho_unit"][timestep_index].clamp_min(1e-6)
                fine_threshold = kappa_f
                fine_structure_score = 0.0
                fine_structure_multiplier = 1.0
            if not fine_ema_gate:
                fine_raw_score = float(fine_ratio.mean().item())
                fine_score = fine_raw_score
            should_continue = bool(fine_score > fine_threshold)
            if trace_active:
                policy._rmd_paper_trace_event(
                    "gate2_decision",
                    tensors={
                        "fine_disagreement": fine_disagreement,
                        "fine_ratio": fine_ratio,
                        "fine_high_delta": fine_high_delta,
                    },
                    metadata={
                        "fine_step_index": fine_position,
                        "schedule_index": timestep_index,
                        "evidence_score": fine_score,
                        "raw_evidence_score": fine_raw_score,
                        "decision_boundary": fine_threshold,
                        "decision": "continue_fine" if should_continue else "stop",
                    })
            gate2_checks += 1
            gate2_continues += int(should_continue)
            gate2_score_sum += fine_score
            gate2_raw_score_sum += fine_raw_score
            gate2_threshold_sum += fine_threshold
            gate2_margin_sum += fine_score - fine_threshold
            gate2_index_checks[timestep_index] += 1
            gate2_index_continues[timestep_index] += int(should_continue)
            gate2_index_score_sums[timestep_index] += fine_score
            gate2_index_raw_score_sums[timestep_index] += fine_raw_score
            gate2_index_threshold_sums[timestep_index] += fine_threshold
            gate2_index_structure_sums[timestep_index] += fine_structure_score
            gate2_index_structure_multiplier_sums[timestep_index] += (
                fine_structure_multiplier)
            if not should_continue:
                high = fine_clean
                break
            if prediction_is_sample:
                high = self._analytic_ddim_step_fast(
                    scheduler, schedule, timestep_index, model_output, model_input)
            else:
                high = self._ddim_step_with_prev(
                    scheduler=scheduler,
                    model_output=model_output,
                    timestep=timestep,
                    prev_timestep=timesteps[timestep_index + 1],
                    sample=model_input)
            if trace_active:
                policy._rmd_paper_trace_event(
                    "fine_next_state",
                    tensors={"next_fine_noisy_state": high},
                    metadata={
                        "fine_step_index": fine_position,
                        "schedule_index": timestep_index,
                    })
            previous_fine_clean = fine_clean.detach()

        if persistent_fine_evidence_gate:
            step2_checked = float(gate2_index_checks[1] > 0)
            step2_raw_score = (
                gate2_index_raw_score_sums[1] / gate2_index_checks[1]
                if gate2_index_checks[1] else 0.0)
            current_values = {
                "gate1_score": (
                    gate1_score_sum / gate1_checks
                    if gate1_checks else float(coarse_handoff_score)),
                "step2_check": step2_checked,
                "step3_check": float(gate2_index_checks[2] > 0),
                "fine_score": (
                    gate2_raw_score_sum / gate2_checks
                    if gate2_checks else 0.0),
                "step2_score": step2_raw_score,
            }
            updated_state = self._update_fine_evidence_state(
                state=fine_evidence_state,
                current=current_values,
                decay=fine_evidence_decay,
                conditional_step2_score=(
                    conditional_midband_fine_evidence_gate))
            policy._rmd_analytic_gate2_evidence_state = updated_state

        high, rejection_stats = self._apply_rejection_blend(
            policy=policy, high=high, clean_high=clean_high)
        if trace_active:
            policy._rmd_paper_trace_event(
                "post_rejection_output",
                tensors={"final_normalized_action": high},
                metadata=rejection_stats)
        total_steps = coarse_steps + fine_steps
        gate2_eligible = int(gate2_checks > 0)
        gate2_continued = int(gate2_continues > 0)
        timestep_values = schedule["timestep_values"]
        logsnr_values = schedule["logsnr_values"]
        policy.last_rmd_info = {
            "coarse_steps": int(coarse_steps),
            "fine_steps": int(fine_steps),
            "nfe": int(total_steps),
            "candidate_steps": 4,
            "k_low": int(k_low),
            "k_high": int(k_high),
            "action_dim": int(action_dim),
            "timesteps": [timestep_values[index] for index in executed_indices],
            "logsnr": [logsnr_values[index] for index in executed_indices],
            "logsnr_split_mode": "analytic_dual_gate",
            "logsnr_boundary": float(self.config.logsnr_boundary),
            "dynamic_logsnr_boundary": logsnr_values[coarse_last_index],
            "dynamic_nfe_enabled": True,
            "dynamic_nfe_selected_total_steps": int(total_steps),
            "dynamic_nfe_min_steps": 2,
            "dynamic_nfe_max_steps": 4,
            "dynamic_nfe_score_threshold": float(kappa_c),
            "dynamic_nfe_high_threshold": float(kappa_f),
            "dynamic_nfe_score_mode": f"analytic_dual_gate:{formula}",
            "analytic_dual_gate_enabled": True,
            "analytic_dual_gate_formula": formula,
            "analytic_coarse_kappa": float(kappa_c),
            "analytic_coarse_kappa_step1": float(kappa_c_step1),
            "analytic_coarse_kappa_step2": float(kappa_c_step2),
            "analytic_coarse_stage1_ema_decay": float(
                coarse_stage1_ema_decay),
            "analytic_coarse_stage1_ema_weight": float(
                coarse_stage1_ema_weight),
            "analytic_coarse_stage2_raw_weight": float(
                coarse_stage2_raw_weight),
            "analytic_coarse_persistence_weight": float(coarse_persistence_weight),
            "analytic_coarse_persistence_floor": float(coarse_persistence_floor),
            "analytic_coarse_persistence_raw_ceiling": float(
                coarse_persistence_raw_ceiling),
            "analytic_coarse_persistence_temperature": float(
                coarse_persistence_temperature),
            "analytic_coarse_span_persistence_weight": float(
                coarse_span_persistence_weight),
            "analytic_coarse_structure_weight": float(coarse_structure_weight),
            "analytic_coarse_structure_cap": float(coarse_structure_cap),
            "analytic_coarse_centered_structure_weight": float(
                coarse_centered_structure_weight),
            "analytic_coarse_structure_center": float(coarse_structure_center),
            "analytic_coarse_structure_scale": float(coarse_structure_scale),
            "analytic_coarse_centered_temperature": float(
                coarse_centered_temperature),
            "analytic_coarse_inverse_structure_weight": float(
                coarse_inverse_structure_weight),
            "analytic_fine_kappa": float(kappa_f),
            "analytic_fine_kappa_step2": float(kappa_f_step2),
            "analytic_fine_kappa_step3": float(kappa_f_step3),
            "analytic_fine_handoff_weight": float(wfh),
            "analytic_fine_noise_weight": float(wfn),
            "analytic_fine_structure_weight": float(fine_structure_weight),
            "analytic_fine_structure_cap": float(fine_structure_cap),
            "analytic_fine_ema_decay": float(fine_ema_decay),
            "analytic_fine_centered_structure_weight": float(
                fine_centered_structure_weight),
            "analytic_fine_structure_center": float(fine_structure_center),
            "analytic_fine_structure_scale": float(fine_structure_scale),
            "analytic_fine_centered_temperature": float(
                fine_centered_temperature),
            "analytic_fine_evidence_decay": float(fine_evidence_decay),
            "analytic_fine_evidence_warmup": int(fine_evidence_warmup),
            "analytic_fine_evidence_gain": float(fine_evidence_gain),
            "analytic_fine_evidence_step2_center": float(
                fine_evidence_step2_center),
            "analytic_fine_evidence_step3_low": float(
                fine_evidence_step3_low),
            "analytic_fine_evidence_step3_high": float(
                fine_evidence_step3_high),
            "analytic_fine_evidence_gate1_low": float(
                fine_evidence_gate1_low),
            "analytic_fine_evidence_gate1_high": float(
                fine_evidence_gate1_high),
            "analytic_fine_evidence_count": int(
                (fine_evidence_state or {}).get("count", 0)),
            "analytic_fine_evidence_gate1_score": float(
                (fine_evidence_state or {}).get("gate1_score", 0.0)),
            "analytic_fine_evidence_step2_rate": float(
                (fine_evidence_state or {}).get("step2_check", 0.0)),
            "analytic_fine_evidence_step3_rate": float(
                (fine_evidence_state or {}).get("step3_check", 0.0)),
            "analytic_fine_evidence_score": float(
                (fine_evidence_state or {}).get("fine_score", 0.0)),
            "analytic_fine_evidence_step2_conditional_score": float(
                (fine_evidence_state or {}).get("step2_score", 0.0)),
            "analytic_fine_evidence_step2_score_support": float(
                (fine_evidence_state or {}).get(
                    "step2_score_denominator", 0.0)),
            "analytic_fine_evidence_need": float(
                fine_evidence_need if fine_evidence_need is not None else 0.0),
            "analytic_fine_evidence_ready": int(
                fine_evidence_need is not None),
            "analytic_fine_evidence_confidence": float(
                fine_evidence_confidence),
            "analytic_fine_evidence_threshold_scale": float(
                fine_evidence_threshold_scale),
            "analytic_fine_evidence_branch_two_coarse": int(
                fine_evidence_branches[0]),
            "analytic_fine_evidence_branch_stage3": int(
                fine_evidence_branches[1]),
            "analytic_fine_evidence_branch_unresolved": int(
                fine_evidence_branches[2]),
            "analytic_rho_step2": float(schedule["rho_unit_values"][1]),
            "analytic_rho_step3": float(schedule["rho_unit_values"][2]),
            "analytic_gate1_checks": int(gate1_checks),
            "analytic_gate1_continues": int(gate1_continues),
            "analytic_gate1_score_mean": (
                gate1_score_sum / gate1_checks if gate1_checks else 0.0),
            "analytic_gate1_raw_score_mean": (
                gate1_raw_score_sum / gate1_checks if gate1_checks else 0.0),
            "analytic_gate1_threshold_mean": (
                gate1_threshold_sum / gate1_checks if gate1_checks else 0.0),
            "analytic_gate1_margin_mean": (
                gate1_margin_sum / gate1_checks if gate1_checks else 0.0),
            **{
                f"analytic_gate1_step{index + 1}_check": int(
                    gate1_index_checks[index] > 0)
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_continued": int(
                    gate1_index_continues[index] > 0)
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_score": (
                    gate1_index_score_sums[index] / gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_raw_score": (
                    gate1_index_raw_score_sums[index] / gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_threshold": (
                    gate1_index_threshold_sums[index] / gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_error_persistence": (
                    gate1_index_error_persistence_sums[index] /
                    gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_span_persistence": (
                    gate1_index_span_persistence_sums[index] /
                    gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_persistence_signal": (
                    gate1_index_persistence_signal_sums[index] /
                    gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_persistence_soft_gate": (
                    gate1_index_persistence_soft_gate_sums[index] /
                    gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            **{
                f"analytic_gate1_step{index + 1}_structure": (
                    gate1_index_structure_sums[index] /
                    gate1_index_checks[index]
                    if gate1_index_checks[index] else float("nan"))
                for index in (0, 1)
            },
            "analytic_gate2_eligible": gate2_eligible,
            "analytic_gate2_continued": gate2_continued,
            "analytic_gate2_checks": int(gate2_checks),
            "analytic_gate2_continues": int(gate2_continues),
            "analytic_gate2_score_mean": (
                gate2_score_sum / gate2_checks if gate2_checks else 0.0),
            "analytic_gate2_raw_score_mean": (
                gate2_raw_score_sum / gate2_checks if gate2_checks else 0.0),
            "analytic_gate2_threshold_mean": (
                gate2_threshold_sum / gate2_checks if gate2_checks else 0.0),
            "analytic_gate2_margin_mean": (
                gate2_margin_sum / gate2_checks if gate2_checks else 0.0),
            **{
                f"analytic_gate2_step{index + 1}_check": int(
                    gate2_index_checks[index] > 0)
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_continued": int(
                    gate2_index_continues[index] > 0)
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_score": (
                    gate2_index_score_sums[index] / gate2_index_checks[index]
                    if gate2_index_checks[index] else float("nan"))
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_raw_score": (
                    gate2_index_raw_score_sums[index] /
                    gate2_index_checks[index]
                    if gate2_index_checks[index] else float("nan"))
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_threshold": (
                    gate2_index_threshold_sums[index] / gate2_index_checks[index]
                    if gate2_index_checks[index] else float("nan"))
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_structure": (
                    gate2_index_structure_sums[index] /
                    gate2_index_checks[index]
                    if gate2_index_checks[index] else float("nan"))
                for index in (1, 2)
            },
            **{
                f"analytic_gate2_step{index + 1}_structure_multiplier": (
                    gate2_index_structure_multiplier_sums[index] /
                    gate2_index_checks[index]
                    if gate2_index_checks[index] else float("nan"))
                for index in (1, 2)
            },
            "runtime_diagnostics_level": diagnostics_level,
            "reinject_alpha": float(self.config.reinject_alpha),
            "reinject_sigma_scale": float(self.config.reinject_sigma_scale),
            "reinject_mode": str(self.config.reinject_mode),
            "use_predicted_noise_reinject": bool(self.config.use_predicted_noise_reinject),
            "adaptive_sigma_enabled": bool(getattr(self.config, "adaptive_sigma_enabled", False)),
            **self._sigma_stats(sigma_scale),
            **rejection_stats,
            "self_stopping_enabled": False,
            "self_stopping_converged": 0.0,
            "self_stopping_stop_reason_code": 0.0,
            "warm_start_enabled": False,
            "warm_start_used": False,
            "contact_context_configured_scale": 0.0,
            "geo_condition_enabled": False,
            "difficulty_allocator_enabled": False,
        }
        if full_diagnostics:
            coarse_ratio_steps = [
                float(value.mean().item()) for value in coarse_ratio_history]
            coarse_error_steps = [
                float(value.mean().item()) for value in coarse_error_history]
            while len(coarse_ratio_steps) < 3:
                coarse_ratio_steps.append(float("nan"))
                coarse_error_steps.append(float("nan"))
            policy.last_rmd_info.update({
                "dynamic_nfe_score": float(coarse_ratio.mean().item()),
                "analytic_coarse_ratio": float(coarse_ratio.mean().item()),
                "analytic_coarse_ratio_step1": coarse_ratio_steps[0],
                "analytic_coarse_ratio_step2": coarse_ratio_steps[1],
                "analytic_coarse_ratio_step3": coarse_ratio_steps[2],
                "analytic_fine_ratio": float(fine_ratio.mean().item()),
                "analytic_coarse_error": float(coarse_error.mean().item()),
                "analytic_coarse_error_step1": coarse_error_steps[0],
                "analytic_coarse_error_step2": coarse_error_steps[1],
                "analytic_coarse_error_step3": coarse_error_steps[2],
                "analytic_coarse_span": float(coarse_span.mean().item()),
                "analytic_fine_disagreement": float(fine_disagreement.mean().item()),
                "analytic_fine_high_delta": float(fine_high_delta.mean().item()),
                "analytic_geometry": float(geometry.mean().item()),
                "analytic_precision": float(precision.mean().item()),
            })
        if hasattr(policy, "record_rmd_runtime_info"):
            policy.record_rmd_runtime_info(policy.last_rmd_info)
        return high

    @torch.no_grad()
    def sample(
            self,
            policy,
            condition_data: torch.Tensor,
            condition_mask: torch.Tensor,
            local_cond=None,
            global_cond=None,
            coarse_global_cond=None,
            boundary_override: Optional[float] = None,
            total_steps_override: Optional[int] = None,
            coarse_steps_override: Optional[int] = None,
            fine_steps_override: Optional[int] = None) -> torch.Tensor:
        if not policy.obs_as_global_cond:
            raise NotImplementedError("RMDActionSampler currently expects obs_as_global_cond=True")

        if bool(getattr(self.config, "voc_enabled", False)):
            if not bool(getattr(self.config, "v0_consistent_bridge_enabled", False)):
                raise ValueError("value-of-computation routing requires the V0 bridge")
            return self._sample_v0_voc(
                policy, condition_data, condition_mask, local_cond,
                global_cond, coarse_global_cond)

        has_path_override = (
            coarse_steps_override is not None or fine_steps_override is not None)
        if bool(getattr(self.config, "analytic_dual_gate_enabled", False)) and not has_path_override:
            return self._sample_analytic_dual_gate(
                policy=policy,
                condition_data=condition_data,
                condition_mask=condition_mask,
                local_cond=local_cond,
                global_cond=global_cond,
                coarse_global_cond=coarse_global_cond)

        scheduler = policy.noise_scheduler
        device = condition_data.device
        dtype = condition_data.dtype
        batch_size, k_high, action_dim = condition_data.shape
        k_low = compute_k_low(k_high, self.config.k_low_ratio)

        (
            coarse_timesteps,
            fine_timesteps,
            all_timesteps,
            all_logsnr,
            prev_timesteps,
        ) = self.split_timesteps(
            scheduler,
            device,
            boundary_override=boundary_override,
            total_steps_override=total_steps_override,
            coarse_steps_override=coarse_steps_override,
            fine_steps_override=fine_steps_override)
        coarse_prev_timesteps = None
        fine_prev_timesteps = None
        if self._is_logsnr_cap_mode():
            if coarse_timesteps.numel() > 0:
                coarse_prev_timesteps = self._make_prev_timesteps(coarse_timesteps)
            if fine_timesteps.numel() > 0:
                fine_prev_timesteps = self._make_prev_timesteps(fine_timesteps)
        elif prev_timesteps is not None:
            coarse_prev_timesteps = prev_timesteps[:coarse_timesteps.numel()]
            fine_start_idx = coarse_timesteps.numel()
            fine_end_idx = fine_start_idx + fine_timesteps.numel()
            fine_prev_timesteps = prev_timesteps[fine_start_idx:fine_end_idx]

        if bool(getattr(self.config, "v0_consistent_bridge_enabled", False)):
            if fine_timesteps.numel() != 2 or bool(getattr(self.config, "self_stopping_enabled", False)):
                raise ValueError("V0 requires a fixed two-step fine stage")
            if self.config.reinject_mode not in ("forward", "forward_gaussian"):
                raise ValueError("V0 requires forward Gaussian re-noising")
            if self.config.use_predicted_noise_reinject or self.config.adaptive_sigma_enabled:
                raise ValueError("V0 requires independent unit-scale Gaussian bridge noise")
            if float(self.config.reinject_sigma_scale) != 1.0:
                raise ValueError("V0 requires reinject_sigma_scale=1")
            # Complete the coarse chain to x0 before interpreting it as a clean proposal.
            coarse_prev_timesteps = self.v0_coarse_prev_timesteps(coarse_timesteps)

        warm_prior = None
        warm_start_low_used = False
        warm_start_clean_used = False
        warm_start_mse = None
        warm_start_overlap_mse = None
        if getattr(self.config, "warm_start_enabled", False) and hasattr(policy, "get_rmd_warm_start_prior"):
            reference = torch.empty(
                (batch_size, k_high, action_dim),
                dtype=dtype,
                device=device)
            warm_prior = policy.get_rmd_warm_start_prior(reference)

        low = torch.randn(
            (batch_size, k_low, action_dim),
            dtype=dtype,
            device=device)
        if getattr(policy, "_rmd_paper_trace_active", False):
            policy._rmd_paper_trace_event(
                "coarse_initial_noise",
                tensors={"initial_coarse_noisy_action": low})
        if (
                warm_prior is not None
                and self._warm_start_uses_low_init()
                and coarse_timesteps.numel() > 0):
            low_blend = float(getattr(self.config, "warm_start_low_blend", 0.0))
            self._validate_blend(low_blend, "rmd warm_start_low_blend")
            if low_blend > 0.0:
                warm_low = downsample_action(
                    warm_prior,
                    k_low=k_low,
                    mode=getattr(self.config, "downsample_mode", "avg"))
                warm_low_noisy = reinject_noise(
                    clean_high=warm_low,
                    scheduler=scheduler,
                    timesteps=coarse_timesteps[:1].expand(batch_size),
                    reinject_alpha=0.0,
                    predicted_noise_high=None,
                    sigma_scale=1.0,
                    mode="forward")
                low = (1.0 - low_blend) * low + low_blend * warm_low_noisy
                warm_start_low_used = True
        low, coarse_pred, coarse_input, coarse_last_t = self._sample_stage(
            model=policy.coarse_model,
            scheduler=scheduler,
            sample=low,
            timesteps=coarse_timesteps,
            prev_timesteps=coarse_prev_timesteps,
            condition_data=None,
            condition_mask=None,
            local_cond=local_cond,
            global_cond=global_cond if coarse_global_cond is None else coarse_global_cond,
            trace_policy=policy,
            trace_stage="coarse")

        clean_high = upsample_action(
            low, k_high, mode=self.config.downsample_mode
            if self.config.downsample_mode == "orthogonal" else "linear")
        if warm_prior is not None:
            warm_start_mse = (clean_high - warm_prior).square().mean()
            overlap_steps = max(1, min(k_high, int(getattr(self.config, "warm_start_overlap_steps", 1))))
            warm_start_overlap_mse = (
                clean_high[:, :overlap_steps] - warm_prior[:, :overlap_steps]
            ).square().mean()
            if self._warm_start_uses_clean_blend():
                blend = float(getattr(self.config, "warm_start_blend", 0.0))
                self._validate_blend(blend, "rmd warm_start_blend")
                if blend > 0.0:
                    clean_high = (1.0 - blend) * clean_high + blend * warm_prior
                    warm_start_clean_used = True

        predicted_noise_high = None
        if self.config.use_predicted_noise_reinject and coarse_pred is not None and coarse_input is not None:
            pred_type = scheduler.config.prediction_type
            if pred_type == "epsilon":
                predicted_noise_low = coarse_pred
            elif pred_type == "sample" and coarse_last_t is not None:
                coarse_t = coarse_last_t.expand(batch_size).long()
                predicted_noise_low = estimate_noise_from_clean(
                    noisy=coarse_input,
                    clean=coarse_pred,
                    scheduler=scheduler,
                    timesteps=coarse_t)
            else:
                predicted_noise_low = None
            if predicted_noise_low is not None:
                predicted_noise_high = upsample_action(
                    predicted_noise_low, k_high, mode=self.config.downsample_mode
                    if self.config.downsample_mode == "orthogonal" else "linear")

        if fine_timesteps.numel() > 0:
            fine_start = fine_timesteps[0].expand(batch_size)
            sigma_scale = self._adaptive_reinject_sigma_scale(
                clean_high=clean_high,
                scheduler=scheduler,
                timesteps=fine_start)
            sigma_stats = self._sigma_stats(sigma_scale)
            trace_active = bool(getattr(policy, "_rmd_paper_trace_active", False))
            reinject_result = reinject_noise(
                clean_high=clean_high,
                scheduler=scheduler,
                timesteps=fine_start,
                reinject_alpha=self.config.reinject_alpha,
                predicted_noise_high=predicted_noise_high,
                sigma_scale=sigma_scale,
                mode=self.config.reinject_mode,
                return_details=trace_active)
            if trace_active:
                high, reinject_details = reinject_result
                policy._rmd_paper_trace_event(
                    "cross_resolution_bridge",
                    tensors={
                        "coarse_action_skeleton": low,
                        "upsampled_clean_action": clean_high,
                        "sampled_epsilon": reinject_details["gaussian"],
                        "mixed_epsilon": reinject_details["noise_mix"],
                        "predicted_epsilon": reinject_details["predicted_noise_high"],
                        "alpha": reinject_details["alpha"],
                        "sigma": reinject_details["sigma"],
                        "sigma_scale": reinject_details["sigma_scale"],
                        "fine_initial_noisy_state": high,
                        "fine_start_timestep": fine_start,
                        "fine_start_logsnr": logsnr_from_scheduler(
                            scheduler, fine_start[:1]),
                    },
                    metadata={
                        "upsample_mode": (
                            "orthogonal" if self.config.downsample_mode == "orthogonal"
                            else "linear"),
                        "reinject_mode": str(self.config.reinject_mode),
                        "bridge_network_evaluations": 0,
                    })
            else:
                high = reinject_result
            if bool(getattr(self.config, "self_stopping_enabled", False)):
                high, self_stopping_stats = self._sample_fine_self_stopping(
                    policy=policy,
                    scheduler=scheduler,
                    sample=high,
                    clean_high=clean_high,
                    timesteps=fine_timesteps,
                    prev_timesteps=fine_prev_timesteps,
                    condition_data=condition_data,
                    condition_mask=condition_mask,
                    local_cond=local_cond,
                    global_cond=global_cond,
                    coarse_steps=int(coarse_timesteps.numel()))
            else:
                high, _, _, _ = self._sample_stage(
                    model=policy.model,
                    scheduler=scheduler,
                    sample=high,
                    timesteps=fine_timesteps,
                    prev_timesteps=fine_prev_timesteps,
                    condition_data=condition_data,
                    condition_mask=condition_mask,
                    local_cond=local_cond,
                    global_cond=global_cond,
                    trace_policy=policy,
                    trace_stage="fine")
                self_stopping_stats = {
                    "self_stopping_enabled": False,
                    "self_stopping_stop_reason_code": 0.0,
                    "self_stopping_converged": 0.0,
                    "self_stopping_fine_steps": float(fine_timesteps.numel()),
                    "self_stopping_total_steps": float(coarse_timesteps.numel() + fine_timesteps.numel()),
                    "self_stopping_action_delta_last": 0.0,
                    "self_stopping_action_delta_mean": 0.0,
                    "self_stopping_action_delta_max": 0.0,
                    "self_stopping_high_ratio_last": 0.0,
                    "self_stopping_high_ratio_mean": 0.0,
                    "self_stopping_high_delta_last": 0.0,
                    "self_stopping_high_delta_mean": 0.0,
                    "self_stopping_high_delta_max": 0.0,
                }
            high, rejection_stats = self._apply_rejection_blend(
                policy=policy,
                high=high,
                clean_high=clean_high)
            if trace_active:
                policy._rmd_paper_trace_event(
                    "post_rejection_output",
                    tensors={"final_normalized_action": high},
                    metadata=rejection_stats)
        else:
            high = clean_high
            sigma_stats = self._sigma_stats(self.config.reinject_sigma_scale)
            self_stopping_stats = {
                "self_stopping_enabled": bool(getattr(self.config, "self_stopping_enabled", False)),
                "self_stopping_stop_reason_code": 3.0,
                "self_stopping_converged": 0.0,
                "self_stopping_fine_steps": 0.0,
                "self_stopping_total_steps": float(coarse_timesteps.numel()),
                "self_stopping_action_delta_last": 0.0,
                "self_stopping_action_delta_mean": 0.0,
                "self_stopping_action_delta_max": 0.0,
                "self_stopping_high_ratio_last": 0.0,
                "self_stopping_high_ratio_mean": 0.0,
                "self_stopping_high_delta_last": 0.0,
                "self_stopping_high_delta_mean": 0.0,
                "self_stopping_high_delta_max": 0.0,
            }
            rejection_stats = {
                "rejection_enabled": bool(getattr(self.config, "rejection_enabled", False)),
                "rejection_score_mean": 0.0,
                "rejection_blend_mean": 0.0,
            }

        display_split_mode = str(getattr(self.config, "logsnr_split_mode", "steps"))
        if prev_timesteps is not None and not self._is_logsnr_cap_mode():
            display_split_mode = "custom"

        context_info = getattr(policy, "_last_rmd_contact_context_info", {}) or {}
        dynamic_boundary_info = getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}
        dynamic_nfe_info = getattr(policy, "_last_rmd_dynamic_nfe_info", {}) or {}
        difficulty_info = getattr(policy, "_last_rmd_difficulty_info", {}) or {}
        empirical_gate_info = getattr(policy, "_last_rmd_empirical_dual_gate_info", {}) or {}
        executed_fine_steps = int(round(float(self_stopping_stats.get(
            "self_stopping_fine_steps",
            float(fine_timesteps.numel())))))
        executed_total_steps = int(round(float(self_stopping_stats.get(
            "self_stopping_total_steps",
            float(coarse_timesteps.numel() + fine_timesteps.numel())))))
        policy.last_rmd_info = {
            "coarse_steps": int(coarse_timesteps.numel()),
            "fine_steps": int(executed_fine_steps),
            "nfe": int(executed_total_steps),
            "candidate_fine_steps": int(fine_timesteps.numel()),
            "candidate_total_steps": int(coarse_timesteps.numel() + fine_timesteps.numel()),
            "candidate_steps": int(getattr(self.config, "candidate_steps", 0)),
            "empirical_dual_gate_enabled": bool(
                getattr(self.config, "empirical_dual_gate_enabled", False)),
            "empirical_dual_gate_formula": str(
                empirical_gate_info.get(
                    "formula", getattr(self.config, "empirical_dual_gate_formula", "disabled"))),
            "empirical_dual_gate_coarse_steps": int(
                empirical_gate_info.get("coarse_steps", coarse_timesteps.numel())),
            "empirical_dual_gate_fine_steps": int(
                empirical_gate_info.get("fine_steps", fine_timesteps.numel())),
            "runtime_diagnostics_level": str(getattr(self.config, "runtime_diagnostics_level", "full")),
            "k_low": int(k_low),
            "k_high": int(k_high),
            "action_dim": int(action_dim),
            "timesteps": [int(x) for x in all_timesteps.detach().cpu()],
            "logsnr": [float(x) for x in all_logsnr.detach().cpu()],
            "logsnr_split_mode": display_split_mode,
            "logsnr_boundary": float(self.config.logsnr_boundary),
            "dynamic_logsnr_boundary": (
                float(boundary_override)
                if boundary_override is not None
                else float(self.config.logsnr_boundary)),
            "dynamic_budget_enabled": bool(getattr(self.config, "dynamic_budget_enabled", False)),
            "dynamic_budget_max_steps": int(getattr(self.config, "dynamic_budget_max_steps", 4)),
            "dynamic_nfe_enabled": bool(getattr(self.config, "dynamic_nfe_enabled", False)),
            "dynamic_nfe_selected_total_steps": (
                int(executed_total_steps)
                if bool(getattr(self.config, "self_stopping_enabled", False))
                else int(dynamic_nfe_info.get(
                    "selected_total_steps",
                    int(coarse_timesteps.numel() + fine_timesteps.numel())))),
            "dynamic_nfe_min_steps": int(dynamic_nfe_info.get(
                "min_steps", getattr(self.config, "dynamic_nfe_min_steps", 0))),
            "dynamic_nfe_max_steps": int(dynamic_nfe_info.get(
                "max_steps", getattr(self.config, "dynamic_nfe_max_steps", 0))),
            "dynamic_nfe_score": float(dynamic_nfe_info.get("score", 0.0)),
            "dynamic_nfe_score_threshold": float(dynamic_nfe_info.get(
                "threshold", getattr(self.config, "dynamic_nfe_score_threshold", 0.0))),
            "dynamic_nfe_high_threshold": float(dynamic_nfe_info.get(
                "high_threshold", getattr(self.config, "dynamic_nfe_high_threshold", 0.0))),
            "dynamic_nfe_score_mode": str(dynamic_nfe_info.get(
                "mode", getattr(self.config, "dynamic_nfe_score_mode", "disabled"))),
            "dynamic_boundary_mode": str(dynamic_boundary_info.get("mode", "disabled")),
            "dynamic_boundary_observer_score_mean": float(
                dynamic_boundary_info.get("observer_score_mean", 0.0)),
            "dynamic_boundary_source_score_mean": float(
                dynamic_boundary_info.get("boundary_source_score_mean", 0.0)),
            "dynamic_boundary_raw_source_score_mean": float(
                dynamic_boundary_info.get("boundary_raw_source_score_mean", 0.0)),
            "dynamic_boundary_formula_min": float(
                dynamic_boundary_info.get("boundary_formula_min", 0.0)),
            "dynamic_boundary_formula_max": float(
                dynamic_boundary_info.get("boundary_formula_max", 0.0)),
            "v23_gate1_motion_need": float(
                dynamic_boundary_info.get("v23_gate1_motion_need", 0.0)),
            "v23_gate1_contact_need": float(
                dynamic_boundary_info.get("v23_gate1_contact_need", 0.0)),
            "v23_gate1_global_need": float(
                dynamic_boundary_info.get("v23_gate1_global_need", 0.0)),
            "v23_gate1_coarse_need": float(
                dynamic_boundary_info.get("v23_gate1_coarse_need", 0.0)),
            "v23_gate1_fine_need": float(
                dynamic_boundary_info.get("v23_gate1_fine_need", 0.0)),
            "v23_gate1_chosen_coarse_steps": float(
                dynamic_boundary_info.get("v23_gate1_chosen_coarse_steps", 0.0)),
            "v23_gate1_chosen_fine_candidates": float(
                dynamic_boundary_info.get("v23_gate1_chosen_fine_candidates", 0.0)),
            "v23_gate1_chosen_utility": float(
                dynamic_boundary_info.get("v23_gate1_chosen_utility", 0.0)),
            "v23_gate1_chosen_coarse_gain": float(
                dynamic_boundary_info.get("v23_gate1_chosen_coarse_gain", 0.0)),
            "v23_gate1_chosen_fine_gain": float(
                dynamic_boundary_info.get("v23_gate1_chosen_fine_gain", 0.0)),
            "v23_gate1_handoff_risk": float(
                dynamic_boundary_info.get("v23_gate1_handoff_risk", 0.0)),
            "v23_gate1_chosen_coarse_coverage": float(
                dynamic_boundary_info.get("v23_gate1_chosen_coarse_coverage", 0.0)),
            "v23_gate1_chosen_fine_coverage": float(
                dynamic_boundary_info.get("v23_gate1_chosen_fine_coverage", 0.0)),
            "v23_gate1_chosen_coarse_phase_fit": float(
                dynamic_boundary_info.get("v23_gate1_chosen_coarse_phase_fit", 0.0)),
            "v23_gate1_chosen_fine_phase_fit": float(
                dynamic_boundary_info.get("v23_gate1_chosen_fine_phase_fit", 0.0)),
            "v23_gate1_chosen_under_refine_risk": float(
                dynamic_boundary_info.get("v23_gate1_chosen_under_refine_risk", 0.0)),
            "v23_gate1_utility_k1": float(
                dynamic_boundary_info.get("v23_gate1_utility_k1", 0.0)),
            "v23_gate1_utility_k2": float(
                dynamic_boundary_info.get("v23_gate1_utility_k2", 0.0)),
            "v23_gate1_utility_k3": float(
                dynamic_boundary_info.get("v23_gate1_utility_k3", 0.0)),
            "difficulty_allocator_enabled": bool(
                getattr(self.config, "difficulty_allocator_enabled", False)),
            "difficulty_mode": str(difficulty_info.get("mode", "disabled")),
            "difficulty_score_mean": float(difficulty_info.get("score_mean", 0.0)),
            "difficulty_score_min": float(difficulty_info.get("score_min", 0.0)),
            "difficulty_score_max": float(difficulty_info.get("score_max", 0.0)),
            "difficulty_hand_score_mean": float(difficulty_info.get("hand_score_mean", 0.0)),
            "difficulty_boundary_delta_mean": float(
                difficulty_info.get("boundary_delta_mean", 0.0)),
            "difficulty_rejection_delta_mean": float(
                difficulty_info.get("rejection_delta_mean", 0.0)),
            "difficulty_local_density_score_mean": float(
                difficulty_info.get("local_density_score_mean", 0.0)),
            "difficulty_point_spread_mean": float(
                difficulty_info.get("point_spread_mean", 0.0)),
            "dynamic_boundary_state_delta_mean": float(
                dynamic_boundary_info.get("state_delta_mean", 0.0)),
            "dynamic_boundary_state_delta_score_mean": float(
                dynamic_boundary_info.get("state_delta_score_mean", 0.0)),
            "dynamic_boundary_state_accel_mean": float(
                dynamic_boundary_info.get("state_accel_mean", 0.0)),
            "dynamic_boundary_state_accel_score_mean": float(
                dynamic_boundary_info.get("state_accel_score_mean", 0.0)),
            "dynamic_boundary_contact_dist_mean": float(
                dynamic_boundary_info.get("contact_dist_mean", 0.0)),
            "dynamic_boundary_contact_score_mean": float(
                dynamic_boundary_info.get("contact_score_mean", 0.0)),
            "reinject_alpha": float(self.config.reinject_alpha),
            "reinject_sigma_scale": float(self.config.reinject_sigma_scale),
            "reinject_mode": str(self.config.reinject_mode),
            "use_predicted_noise_reinject": bool(self.config.use_predicted_noise_reinject),
            "custom_timesteps": bool(prev_timesteps is not None and not self._is_logsnr_cap_mode()),
            "warm_start_enabled": bool(getattr(self.config, "warm_start_enabled", False)),
            "warm_start_used": bool(warm_start_low_used or warm_start_clean_used),
            "warm_start_low_used": bool(warm_start_low_used),
            "warm_start_clean_used": bool(warm_start_clean_used),
            "warm_start_mode": self._warm_start_mode(),
            "warm_start_blend": float(getattr(self.config, "warm_start_blend", 0.0)),
            "warm_start_low_blend": float(getattr(self.config, "warm_start_low_blend", 0.0)),
            "contact_context_mode": str(context_info.get("mode", "disabled")),
            "contact_context_configured_scale": float(context_info.get("configured_scale", 0.0)),
            "contact_context_residual_ratio_mean": float(
                context_info.get("residual_ratio_mean", 0.0)),
            "contact_context_residual_norm_mean": float(
                context_info.get("residual_norm_mean", 0.0)),
            "warm_start_mse": (
                float(warm_start_mse.detach().cpu()) if warm_start_mse is not None else 0.0),
            "warm_start_overlap_mse": (
                float(warm_start_overlap_mse.detach().cpu()) if warm_start_overlap_mse is not None else 0.0),
            "adaptive_sigma_enabled": bool(getattr(self.config, "adaptive_sigma_enabled", False)),
            "adaptive_sigma_mode": str(getattr(self.config, "adaptive_sigma_mode", "velocity")),
            "adaptive_sigma_noise_to_clean_ratio": float(
                getattr(self.config, "adaptive_sigma_noise_to_clean_ratio", 0.22)),
            "geo_condition_enabled": bool(getattr(self.config, "geo_condition_enabled", False)),
            "geo_entropy_mean": float((getattr(policy, "_last_rmd_geo_info", {}) or {}).get("entropy_mean", 0.0)),
            "geo_confidence_mean": float((getattr(policy, "_last_rmd_geo_info", {}) or {}).get("confidence_mean", 0.0)),
            **rejection_stats,
            **sigma_stats,
            **self_stopping_stats,
        }
        if hasattr(policy, "record_rmd_runtime_info"):
            policy.record_rmd_runtime_info(policy.last_rmd_info)
        return high
