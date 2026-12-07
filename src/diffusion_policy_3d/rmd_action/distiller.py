from typing import Dict, Optional, Tuple

import torch

from diffusion_policy_3d.rmd_action.config import RMDActionConfig
from diffusion_policy_3d.rmd_action.action_metrics import (
    action_distribution_mmd,
    dct_frequency_band_mse,
    frequency_band_mse,
    jerk_match_mse,
    jerk_mse,
    trajectory_l1,
    trajectory_mse,
    velocity_mse,
)
from diffusion_policy_3d.rmd_action.sampler import RMDActionSampler
from diffusion_policy_3d.rmd_action.temporal_ops import (
    action_loss,
    alpha_sigma_from_scheduler,
    downsample_action,
    estimate_noise_from_clean,
    logsnr_from_scheduler,
    reinject_noise,
    temporal_smoothness_loss,
    upsample_action,
)


class RMDActionDistiller:
    def __init__(self, config: RMDActionConfig):
        self.config = config
        self.sampler = RMDActionSampler(config)

    def _overlap_boundary_gate(self, target_high: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = str(getattr(self.config, "overlap_boundary_gate_mode", "none")).lower()
        batch_size = target_high.shape[0]
        gate = target_high.new_ones(batch_size)
        jerk = target_high.new_zeros(batch_size)
        if mode in ("none", "off", "false", "0"):
            return gate, jerk
        if mode not in ("teacher_jerk", "target_jerk", "demo_jerk"):
            raise ValueError(f"Unsupported overlap boundary gate mode: {mode}")
        if target_high.shape[1] >= 3:
            second_delta = target_high[:, 2:] - 2.0 * target_high[:, 1:-1] + target_high[:, :-2]
            jerk = second_delta.square().mean(dim=(1, 2))
        gamma = max(0.0, float(getattr(self.config, "overlap_boundary_gate_gamma", 0.0)))
        floor = float(getattr(self.config, "overlap_boundary_gate_floor", 0.0))
        floor = max(0.0, min(1.0, floor))
        if gamma > 0.0:
            gate = torch.exp(-gamma * jerk).clamp(0.0, 1.0)
            gate = floor + (1.0 - floor) * gate
        return gate, jerk

    def _weighted_action_loss(
            self,
            pred: torch.Tensor,
            target: torch.Tensor,
            weight: torch.Tensor) -> torch.Tensor:
        while weight.ndim < pred.ndim:
            weight = weight.unsqueeze(-1)
        if self.config.loss_type == "l1":
            loss = (pred - target).abs()
        elif self.config.loss_type == "mse":
            loss = (pred - target).square()
        else:
            raise ValueError(f"Unsupported loss type: {self.config.loss_type}")
        return (loss * weight).mean()

    def _pseudo_warm_start_prior(self, target_high: torch.Tensor) -> torch.Tensor:
        """Approximate the shifted suffix from the previous action chunk."""
        return target_high[:, :1].expand_as(target_high)

    def _prediction_to_clean(
            self,
            scheduler,
            noisy: torch.Tensor,
            pred: torch.Tensor,
            target_clean: torch.Tensor,
            target_noise: torch.Tensor,
            timesteps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_type = scheduler.config.prediction_type
        if pred_type == "sample":
            return pred, target_clean
        if pred_type == "epsilon":
            return target_clean, target_noise
        return pred, target_clean

    @torch.no_grad()
    def _teacher_action_target(self, teacher_policy, batch, student_policy) -> torch.Tensor:
        teacher_result = teacher_policy.predict_action(batch["obs"], use_consistency_model=False)
        teacher_action = teacher_result["action_pred"]
        return student_policy.normalizer["action"].normalize(teacher_action)

    def _demo_action_target(self, policy, batch) -> torch.Tensor:
        return policy.normalizer["action"].normalize(batch["action"])

    def _hybrid_weights(self, epoch: Optional[int]) -> Tuple[float, float, float]:
        start_epoch = int(self.config.hybrid_transition_start_epoch)
        end_epoch = int(self.config.hybrid_transition_end_epoch)
        current_epoch = 0 if epoch is None else int(epoch)

        if end_epoch <= start_epoch:
            progress = 1.0 if current_epoch >= start_epoch else 0.0
        else:
            progress = (current_epoch - start_epoch) / float(end_epoch - start_epoch)
            progress = max(0.0, min(1.0, progress))

        teacher_weight = (
            float(self.config.hybrid_teacher_weight_start)
            + progress * (
                float(self.config.hybrid_teacher_weight_end)
                - float(self.config.hybrid_teacher_weight_start)))
        demo_weight = (
            float(self.config.hybrid_demo_weight_start)
            + progress * (
                float(self.config.hybrid_demo_weight_end)
                - float(self.config.hybrid_demo_weight_start)))
        teacher_weight = max(0.0, teacher_weight)
        demo_weight = max(0.0, demo_weight)
        if teacher_weight + demo_weight <= 0.0:
            demo_weight = 1.0
        return teacher_weight, demo_weight, progress

    def _get_target_actions(
            self,
            policy,
            batch,
            teacher_policy=None,
            epoch: Optional[int] = None) -> Dict[str, Optional[torch.Tensor]]:
        target_source = self.config.target_source
        if target_source == "demo":
            target = self._demo_action_target(policy, batch)
            return {
                "target": target,
                "demo": target,
                "teacher": None,
                "teacher_weight": 0.0,
                "demo_weight": 1.0,
                "hybrid_progress": 1.0,
            }
        if target_source == "teacher":
            if teacher_policy is None:
                raise ValueError("rmd_target_source=teacher requires a frozen teacher_policy")
            target = self._teacher_action_target(teacher_policy, batch, policy)
            return {
                "target": target,
                "demo": None,
                "teacher": target,
                "teacher_weight": 1.0,
                "demo_weight": 0.0,
                "hybrid_progress": 0.0,
            }
        if target_source == "hybrid":
            if teacher_policy is None:
                raise ValueError("rmd_target_source=hybrid requires a frozen teacher_policy")
            teacher_target = self._teacher_action_target(teacher_policy, batch, policy)
            demo_target = self._demo_action_target(policy, batch)
            teacher_weight, demo_weight, progress = self._hybrid_weights(epoch)
            weight_sum = teacher_weight + demo_weight
            target = (
                teacher_weight * teacher_target
                + demo_weight * demo_target) / weight_sum
            return {
                "target": target,
                "demo": demo_target,
                "teacher": teacher_target,
                "teacher_weight": teacher_weight,
                "demo_weight": demo_weight,
                "hybrid_progress": progress,
            }
        raise ValueError(f"Unsupported rmd target_source: {target_source}")

    @torch.no_grad()
    def _v0_fine_training_input(
            self, policy, scheduler, target_high, target_low, coarse_pool,
            fine_pool, fine_idx, local_cond, coarse_global_cond, global_cond):
        if coarse_pool.numel() != 2 or fine_pool.numel() != 2:
            raise ValueError("V0 requires the 2+2 candidate schedule")
        if self.config.target_source != "demo":
            raise ValueError("V0 currently requires demonstration targets")
        if self.config.reinject_mode not in ("forward", "forward_gaussian"):
            raise ValueError("V0 requires a forward Gaussian bridge")
        if float(self.config.reinject_sigma_scale) != 1.0:
            raise ValueError("V0 requires unit-scale bridge noise")
        if self.config.use_predicted_noise_reinject or self.config.adaptive_sigma_enabled:
            raise ValueError("V0 requires independent bridge noise")

        # Cover both legal handoff states while retaining the same fine timestamps.
        chosen_coarse = coarse_pool[:int(torch.randint(1, 3, ()).item())]
        coarse_noise = torch.randn_like(target_low)
        coarse_clean, _, _, _ = self.sampler._sample_stage(
            model=policy.coarse_model,
            scheduler=scheduler,
            sample=coarse_noise,
            timesteps=chosen_coarse,
            prev_timesteps=self.sampler.v0_coarse_prev_timesteps(chosen_coarse),
            condition_data=None,
            condition_mask=None,
            local_cond=local_cond,
            global_cond=coarse_global_cond)
        proposal = upsample_action(
            coarse_clean, target_high.shape[1], mode=self.config.downsample_mode
            if self.config.downsample_mode == "orthogonal" else "linear")
        first_fine_t = fine_pool[:1].expand(target_high.shape[0])
        bridged = reinject_noise(
            clean_high=proposal,
            scheduler=scheduler,
            timesteps=first_fine_t,
            reinject_alpha=0.0,
            predicted_noise_high=None,
            sigma_scale=1.0,
            mode="forward")
        if bool((fine_idx == 1).any()):
            second_fine_input, _, _, _ = self.sampler._sample_stage(
                model=policy.model,
                scheduler=scheduler,
                sample=bridged,
                timesteps=fine_pool[:1],
                prev_timesteps=fine_pool[1:2],
                condition_data=None,
                condition_mask=None,
                local_cond=local_cond,
                global_cond=global_cond)
            fine_input = torch.where(
                (fine_idx == 0).view(-1, 1, 1), bridged, second_fine_input)
        else:
            fine_input = bridged

        alpha, sigma = alpha_sigma_from_scheduler(
            scheduler, first_fine_t, device=proposal.device, dtype=proposal.dtype)
        sq_error = (target_high - proposal).square().flatten(1).sum(dim=1)
        bridge_kl = (0.5 * alpha.square() / sigma.square().clamp_min(1e-12) * sq_error).mean()
        bridge_mse = (target_high - proposal).square().mean()
        return fine_input, proposal, bridge_kl, bridge_mse

    def compute_loss(self, policy, batch, teacher_policy=None, global_step=None, epoch=None):
        if hasattr(policy, "compute_v4_loss"):
            return policy.compute_v4_loss(batch, epoch=0 if epoch is None else epoch)
        if hasattr(policy, "compute_v3_loss"):
            return policy.compute_v3_loss(batch)
        if hasattr(policy, "compute_v2_loss"):
            return policy.compute_v2_loss(batch, teacher_policy)
        if hasattr(policy, "compute_v1_loss"):
            return policy.compute_v1_loss(batch)
        scheduler = policy.noise_scheduler
        targets = self._get_target_actions(
            policy,
            batch,
            teacher_policy=teacher_policy,
            epoch=epoch)
        target_high = targets["target"]
        target_demo = targets["demo"]
        target_teacher = targets["teacher"]
        teacher_weight = float(targets["teacher_weight"])
        demo_weight = float(targets["demo_weight"])
        hybrid_progress = float(targets["hybrid_progress"])
        batch_size, k_high, action_dim = target_high.shape
        k_low = policy.rmd_sampler.config.k_low_ratio
        k_low = max(1, min(k_high, int(round(k_high * k_low))))

        cond_data, cond_mask, local_cond, global_cond = policy.build_conditioning(batch["obs"])
        if cond_mask.any():
            raise NotImplementedError("RMDActionDistiller currently expects obs_as_global_cond=True")
        if hasattr(policy, "build_rmd_coarse_global_cond"):
            coarse_global_cond = policy.build_rmd_coarse_global_cond(batch["obs"], global_cond)
        else:
            coarse_global_cond = global_cond
        if hasattr(policy, "build_rmd_contact_context_global_cond"):
            coarse_global_cond = policy.build_rmd_contact_context_global_cond(
                batch["obs"], coarse_global_cond)
        empirical_allocation = None
        if hasattr(policy, "rmd_empirical_dual_gate_allocation"):
            empirical_allocation = policy.rmd_empirical_dual_gate_allocation(batch["obs"])
        if empirical_allocation is not None:
            coarse_steps_override, fine_steps_override = empirical_allocation
            boundary_override = None
            total_steps_override = coarse_steps_override + fine_steps_override
        elif hasattr(policy, "rmd_dynamic_logsnr_boundary"):
            boundary_override = policy.rmd_dynamic_logsnr_boundary(batch["obs"])
        else:
            boundary_override = None
        if empirical_allocation is None and hasattr(policy, "rmd_dynamic_total_steps"):
            total_steps_override = policy.rmd_dynamic_total_steps()
        elif empirical_allocation is None:
            total_steps_override = None
        if empirical_allocation is None:
            coarse_steps_override = None
            fine_steps_override = None

        target_low = downsample_action(
            target_high,
            k_low=k_low,
            mode=self.config.downsample_mode)
        target_demo_low = None
        target_teacher_low = None
        if target_demo is not None:
            target_demo_low = downsample_action(
                target_demo,
                k_low=k_low,
                mode=self.config.downsample_mode)
        if target_teacher is not None:
            target_teacher_low = downsample_action(
                target_teacher,
                k_low=k_low,
                mode=self.config.downsample_mode)

        if bool(getattr(self.config, "analytic_dual_gate_enabled", False)):
            scheduler.set_timesteps(4)
            train_timesteps = scheduler.timesteps.to(device=target_high.device).long()
            train_logsnr = logsnr_from_scheduler(
                scheduler, train_timesteps).to(device=target_high.device)
            # Label-free path coverage: every allowed runtime combination uses
            # coarse {75,50,25} and fine {25,0} subsets of this schedule.
            coarse_pool = train_timesteps[:3]
            fine_pool = train_timesteps[-2:]
        else:
            coarse_pool, fine_pool, train_timesteps, train_logsnr, _ = self.sampler.split_training_timesteps(
                scheduler=scheduler,
                device=target_high.device,
                boundary_override=boundary_override,
                total_steps_override=total_steps_override,
                coarse_steps_override=coarse_steps_override,
                fine_steps_override=fine_steps_override)
        if coarse_pool.numel() == 0:
            coarse_pool = torch.zeros(1, device=target_high.device, dtype=torch.long)
        if fine_pool.numel() == 0:
            fine_pool = coarse_pool

        coarse_idx = torch.randint(0, coarse_pool.numel(), (batch_size,), device=target_high.device)
        fine_idx = torch.randint(0, fine_pool.numel(), (batch_size,), device=target_high.device)
        coarse_t = coarse_pool[coarse_idx].long()
        fine_t = fine_pool[fine_idx].long()

        low_noise = torch.randn_like(target_low)
        noisy_low = scheduler.add_noise(target_low, low_noise, coarse_t)
        if getattr(self.config, "warm_start_enabled", False):
            warm_start_mode = str(getattr(self.config, "warm_start_mode", "clean_blend")).lower()
            low_blend = float(getattr(self.config, "warm_start_low_blend", 0.0))
            if not 0.0 <= low_blend <= 1.0:
                raise ValueError(f"rmd warm_start_low_blend must be in [0, 1], got {low_blend}")
            if (
                    low_blend > 0.0
                    and scheduler.config.prediction_type == "sample"
                    and warm_start_mode in (
                    "ofp", "ofp_prior", "coarse_init", "coarse_and_clean", "low_init")):
                warm_prior = self._pseudo_warm_start_prior(target_high)
                warm_low = downsample_action(
                    warm_prior,
                    k_low=k_low,
                    mode=self.config.downsample_mode)
                warm_low_noise = torch.randn_like(warm_low)
                noisy_warm_low = scheduler.add_noise(warm_low, warm_low_noise, coarse_t)
                noisy_low = (1.0 - low_blend) * noisy_low + low_blend * noisy_warm_low
        pred_low = policy.coarse_model(
            sample=noisy_low,
            timestep=coarse_t,
            local_cond=local_cond,
            global_cond=coarse_global_cond)
        clean_low, low_loss_target = self._prediction_to_clean(
            scheduler=scheduler,
            noisy=noisy_low,
            pred=pred_low,
            target_clean=target_low,
            target_noise=low_noise,
            timesteps=coarse_t)
        low_teacher_loss = target_high.new_tensor(0.0)
        low_demo_loss = target_high.new_tensor(0.0)
        if self.config.target_source == "hybrid" and scheduler.config.prediction_type == "sample":
            low_teacher_loss = action_loss(
                pred_low,
                target_teacher_low,
                loss_type=self.config.loss_type)
            low_demo_loss = action_loss(
                pred_low,
                target_demo_low,
                loss_type=self.config.loss_type)
            low_loss = teacher_weight * low_teacher_loss + demo_weight * low_demo_loss
        else:
            low_loss = action_loss(pred_low, low_loss_target, loss_type=self.config.loss_type)

        clean_high_init = upsample_action(
            clean_low, k_high, mode=self.config.downsample_mode
            if self.config.downsample_mode == "orthogonal" else "linear")
        v0_bridge_kl = target_high.new_tensor(0.0)
        v0_bridge_mse = target_high.new_tensor(0.0)
        if bool(getattr(self.config, "v0_consistent_bridge_enabled", False)):
            fine_init, clean_high_init, v0_bridge_kl, v0_bridge_mse = self._v0_fine_training_input(
                policy=policy,
                scheduler=scheduler,
                target_high=target_high,
                target_low=target_low,
                coarse_pool=coarse_pool,
                fine_pool=fine_pool,
                fine_idx=fine_idx,
                local_cond=local_cond,
                coarse_global_cond=coarse_global_cond,
                global_cond=global_cond)
        warm_start_overlap_loss = target_high.new_tensor(0.0)
        if getattr(self.config, "warm_start_enabled", False):
            warm_prior = self._pseudo_warm_start_prior(target_high)
            blend = float(self.config.warm_start_blend)
            if not 0.0 <= blend <= 1.0:
                raise ValueError(f"rmd warm_start_blend must be in [0, 1], got {blend}")
            warm_start_mode = str(getattr(self.config, "warm_start_mode", "clean_blend")).lower()
            if blend > 0.0 and warm_start_mode in (
                    "clean_blend", "ofp", "ofp_prior", "coarse_and_clean", "high_blend"):
                clean_high_init = (1.0 - blend) * clean_high_init + blend * warm_prior

        predicted_noise_high = None
        if self.config.use_predicted_noise_reinject:
            predicted_noise_low = estimate_noise_from_clean(noisy_low, clean_low, scheduler, coarse_t)
            predicted_noise_high = upsample_action(
                predicted_noise_low, k_high, mode=self.config.downsample_mode
                if self.config.downsample_mode == "orthogonal" else "linear")

        if self.config.detach_coarse_for_fine:
            clean_high_init = clean_high_init.detach()
            if predicted_noise_high is not None:
                predicted_noise_high = predicted_noise_high.detach()

        if not bool(getattr(self.config, "v0_consistent_bridge_enabled", False)):
            fine_init = reinject_noise(
                clean_high=clean_high_init,
                scheduler=scheduler,
                timesteps=fine_t,
                reinject_alpha=self.config.reinject_alpha,
                predicted_noise_high=predicted_noise_high,
                sigma_scale=self.sampler._adaptive_sigma_scale(clean_high_init),
                mode=self.config.reinject_mode)
        pred_high = policy.model(
            sample=fine_init,
            timestep=fine_t,
            local_cond=local_cond,
            global_cond=global_cond)

        action_teacher_loss = target_high.new_tensor(0.0)
        action_demo_loss = target_high.new_tensor(0.0)
        if self.config.target_source == "hybrid":
            action_teacher_loss = action_loss(
                pred_high,
                target_teacher,
                loss_type=self.config.loss_type)
            action_demo_loss = action_loss(
                pred_high,
                target_demo,
                loss_type=self.config.loss_type)
            action_loss_value = (
                teacher_weight * action_teacher_loss
                + demo_weight * action_demo_loss)
        else:
            action_loss_value = action_loss(
                pred_high,
                target_high,
                loss_type=self.config.loss_type)

        overlap_boundary_loss = target_high.new_tensor(0.0)
        overlap_boundary_gate = target_high.new_ones(batch_size)
        overlap_boundary_target_jerk = target_high.new_zeros(batch_size)
        boundary_steps = int(getattr(self.config, "overlap_boundary_steps", 1))
        boundary_steps = max(1, min(k_high, boundary_steps))
        if float(getattr(self.config, "lambda_overlap_boundary", 0.0)) > 0.0:
            boundary_anchor = clean_high_init
            if bool(getattr(self.config, "overlap_boundary_detach_coarse", True)):
                boundary_anchor = boundary_anchor.detach()
            overlap_boundary_gate, overlap_boundary_target_jerk = self._overlap_boundary_gate(target_high)
            overlap_boundary_loss = self._weighted_action_loss(
                pred_high[:, -boundary_steps:],
                boundary_anchor[:, -boundary_steps:],
                overlap_boundary_gate)

        prefix_steps = int(getattr(self.config, "executed_prefix_steps", 3))
        prefix_steps = max(1, min(k_high, prefix_steps))
        pred_prefix = pred_high[:, :prefix_steps]
        target_prefix = target_high[:, :prefix_steps]
        executed_smooth_loss = temporal_smoothness_loss(
            pred_prefix,
            loss_type=self.config.loss_type)
        executed_velocity_loss = velocity_mse(pred_prefix, target_prefix)

        smooth_loss = temporal_smoothness_loss(pred_high, loss_type=self.config.loss_type)
        velocity_loss = velocity_mse(pred_high, target_high)
        jerk_loss = jerk_match_mse(pred_high, target_high)
        freq_metrics = frequency_band_mse(
            pred_high,
            target_high,
            low_ratio=self.config.k_low_ratio)
        high_freq_loss = freq_metrics["high_freq_mse"]
        dct_freq_metrics = dct_frequency_band_mse(
            pred_high,
            target_high,
            low_ratio=self.config.k_low_ratio)
        dct_low_freq_loss = dct_freq_metrics["dct_low_freq_mse"]
        dct_high_freq_loss = dct_freq_metrics["dct_high_freq_mse"]
        distribution_loss = action_distribution_mmd(
            pred_high,
            target_high,
            include_velocity=True,
            include_dct=True)
        difficulty_loss = target_high.new_tensor(0.0)
        difficulty_target_mean = 0.0
        difficulty_pred_mean = 0.0
        difficulty_error_score_mean = 0.0
        difficulty_low_error_score_mean = 0.0
        difficulty_freq_score_mean = 0.0
        difficulty_obs_score_mean = 0.0
        if (
                bool(getattr(self.config, "difficulty_allocator_enabled", False))
                and float(getattr(self.config, "difficulty_lambda", 0.0)) > 0.0
                and getattr(policy, "_last_rmd_difficulty_score_tensor", None) is not None):
            pred_score = policy._last_rmd_difficulty_score_tensor
            if pred_score is not None:
                pred_score = pred_score.to(device=target_high.device, dtype=target_high.dtype)
                action_err = (pred_high.detach() - target_high.detach()).square().mean(dim=(1, 2))
                low_err = (pred_low.detach() - target_low.detach()).square().mean(dim=(1, 2))

                def normalize_score(value: torch.Tensor) -> torch.Tensor:
                    denom = value.detach().mean().clamp_min(1e-8)
                    return (value / (2.0 * denom)).clamp(0.0, 1.0)

                error_score = normalize_score(action_err)
                low_error_score = normalize_score(low_err)
                if target_high.shape[1] >= 2:
                    velocity = target_high.detach()[:, 1:] - target_high.detach()[:, :-1]
                    velocity_energy = velocity.square().mean(dim=(1, 2))
                    if target_high.shape[1] >= 3:
                        accel = velocity[:, 1:] - velocity[:, :-1]
                        high_energy = accel.square().mean(dim=(1, 2))
                    else:
                        high_energy = velocity_energy
                    freq_score = normalize_score(high_energy / velocity_energy.detach().clamp_min(1e-8))
                else:
                    freq_score = torch.zeros_like(error_score)
                obs_score = getattr(policy, "_last_rmd_difficulty_hand_score_tensor", None)
                if obs_score is None:
                    obs_score = torch.zeros_like(error_score)
                else:
                    obs_score = obs_score.to(device=target_high.device, dtype=target_high.dtype)
                    if obs_score.shape[0] != error_score.shape[0]:
                        obs_score = obs_score.mean().expand_as(error_score)
                    obs_score = obs_score.clamp(0.0, 1.0)

                target = (
                    float(getattr(self.config, "difficulty_target_error_weight", 0.45)) * error_score
                    + float(getattr(self.config, "difficulty_target_low_error_weight", 0.15)) * low_error_score
                    + float(getattr(self.config, "difficulty_target_freq_weight", 0.20)) * freq_score
                    + float(getattr(self.config, "difficulty_target_obs_weight", 0.20)) * obs_score
                ).clamp(0.0, 1.0).detach()
                difficulty_loss = torch.nn.functional.mse_loss(pred_score, target)
                difficulty_target_mean = float(target.mean().detach().cpu())
                difficulty_pred_mean = float(pred_score.detach().mean().cpu())
                difficulty_error_score_mean = float(error_score.mean().detach().cpu())
                difficulty_low_error_score_mean = float(low_error_score.mean().detach().cpu())
                difficulty_freq_score_mean = float(freq_score.mean().detach().cpu())
                difficulty_obs_score_mean = float(obs_score.mean().detach().cpu())
        if hasattr(policy, "rmd_geo_auxiliary_loss"):
            geo_aux = policy.rmd_geo_auxiliary_loss(batch["obs"], batch["action"])
        else:
            zero = target_high.new_tensor(0.0)
            geo_aux = {
                "loss": zero,
                "affordance_loss": zero,
                "keypose_loss": zero,
                "contact_acc": zero,
            }
        if getattr(self.config, "warm_start_enabled", False):
            overlap_steps = max(1, min(k_high, int(self.config.warm_start_overlap_steps)))
            warm_prior = self._pseudo_warm_start_prior(target_high)
            warm_start_overlap_loss = action_loss(
                pred_high[:, :overlap_steps],
                warm_prior[:, :overlap_steps],
                loss_type=self.config.loss_type)
        total_loss = (
            action_loss_value
            + self.config.lambda_low * low_loss
            + self.config.lambda_smooth * smooth_loss
            + self.config.lambda_velocity * velocity_loss
            + self.config.lambda_jerk * jerk_loss
            + self.config.lambda_high_freq * high_freq_loss
            + self.config.lambda_dct_low_freq * dct_low_freq_loss
            + self.config.lambda_dct_high_freq * dct_high_freq_loss
            + self.config.lambda_distribution * distribution_loss
            + self.config.lambda_warm_start_overlap * warm_start_overlap_loss
            + self.config.lambda_overlap_boundary * overlap_boundary_loss
            + self.config.lambda_executed_smooth * executed_smooth_loss
            + self.config.lambda_executed_velocity * executed_velocity_loss
            + float(getattr(self.config, "difficulty_lambda", 0.0)) * difficulty_loss
            + geo_aux["loss"])
        last_rmd_info = getattr(policy, "last_rmd_info", {}) or {}
        self_stopping_runtime_available = bool(
            last_rmd_info.get("self_stopping_enabled", False))
        metrics = {
            "rmd_total_loss": float(total_loss.detach().cpu()),
            "rmd_action_loss": float(action_loss_value.detach().cpu()),
            "rmd_action_teacher_loss": float(action_teacher_loss.detach().cpu()),
            "rmd_action_demo_loss": float(action_demo_loss.detach().cpu()),
            "rmd_low_loss": float(low_loss.detach().cpu()),
            "rmd_v0_bridge_kl": float(v0_bridge_kl.detach().cpu()),
            "rmd_v0_bridge_mse": float(v0_bridge_mse.detach().cpu()),
            "rmd_low_teacher_loss": float(low_teacher_loss.detach().cpu()),
            "rmd_low_demo_loss": float(low_demo_loss.detach().cpu()),
            "rmd_smooth_loss": float(smooth_loss.detach().cpu()),
            "rmd_velocity_loss": float(velocity_loss.detach().cpu()),
            "rmd_jerk_loss": float(jerk_loss.detach().cpu()),
            "rmd_high_freq_loss": float(high_freq_loss.detach().cpu()),
            "rmd_dct_low_freq_loss": float(dct_low_freq_loss.detach().cpu()),
            "rmd_dct_high_freq_loss": float(dct_high_freq_loss.detach().cpu()),
            "rmd_distribution_loss": float(distribution_loss.detach().cpu()),
            "rmd_difficulty_loss": float(difficulty_loss.detach().cpu()),
            "rmd_difficulty_lambda": float(getattr(self.config, "difficulty_lambda", 0.0)),
            "rmd_difficulty_target_mean": difficulty_target_mean,
            "rmd_difficulty_pred_mean": difficulty_pred_mean,
            "rmd_difficulty_error_score_mean": difficulty_error_score_mean,
            "rmd_difficulty_low_error_score_mean": difficulty_low_error_score_mean,
            "rmd_difficulty_freq_score_mean": difficulty_freq_score_mean,
            "rmd_difficulty_obs_score_mean": difficulty_obs_score_mean,
            "rmd_warm_start_overlap_loss": float(warm_start_overlap_loss.detach().cpu()),
            "rmd_overlap_boundary_loss": float(overlap_boundary_loss.detach().cpu()),
            "rmd_overlap_boundary_gate_mean": float(overlap_boundary_gate.detach().mean().cpu()),
            "rmd_overlap_boundary_gate_min": float(overlap_boundary_gate.detach().min().cpu()),
            "rmd_overlap_boundary_gate_max": float(overlap_boundary_gate.detach().max().cpu()),
            "rmd_overlap_boundary_target_jerk_mean": float(overlap_boundary_target_jerk.detach().mean().cpu()),
            "rmd_executed_smooth_loss": float(executed_smooth_loss.detach().cpu()),
            "rmd_executed_velocity_loss": float(executed_velocity_loss.detach().cpu()),
            "rmd_geo_aux_loss": float(geo_aux["loss"].detach().cpu()),
            "rmd_geo_affordance_loss": float(geo_aux["affordance_loss"].detach().cpu()),
            "rmd_geo_keypose_loss": float(geo_aux["keypose_loss"].detach().cpu()),
            "rmd_geo_contact_acc": float(geo_aux["contact_acc"].detach().cpu()),
            "rmd_traj_mse": float(trajectory_mse(pred_high, target_high).detach().cpu()),
            "rmd_traj_l1": float(trajectory_l1(pred_high, target_high).detach().cpu()),
            "rmd_velocity_mse": float(velocity_mse(pred_high, target_high).detach().cpu()),
            "rmd_jerk_mse": float(jerk_mse(pred_high).detach().cpu()),
            "rmd_low_freq_mse": float(freq_metrics["low_freq_mse"].detach().cpu()),
            "rmd_high_freq_mse": float(freq_metrics["high_freq_mse"].detach().cpu()),
            "rmd_dct_low_freq_mse": float(dct_freq_metrics["dct_low_freq_mse"].detach().cpu()),
            "rmd_dct_high_freq_mse": float(dct_freq_metrics["dct_high_freq_mse"].detach().cpu()),
            "rmd_coarse_steps": int(coarse_pool.numel()),
            "rmd_fine_steps": int(fine_pool.numel()),
            "rmd_empirical_dual_gate_enabled": int(
                getattr(self.config, "empirical_dual_gate_enabled", False)),
            "rmd_empirical_dual_gate_formula": str(
                getattr(self.config, "empirical_dual_gate_formula", "disabled")),
            "rmd_analytic_dual_gate_enabled": int(
                getattr(self.config, "analytic_dual_gate_enabled", False)),
            "rmd_analytic_dual_gate_formula": str(
                getattr(self.config, "analytic_dual_gate_formula", "disabled")),
            "rmd_candidate_steps": int(getattr(self.config, "candidate_steps", 0)),
            "rmd_logsnr_split_mode": str(self.config.logsnr_split_mode),
            "rmd_logsnr_boundary": float(self.config.logsnr_boundary),
            "rmd_dynamic_logsnr_boundary": (
                float(boundary_override)
                if boundary_override is not None
                else float(self.config.logsnr_boundary)),
            "rmd_reinject_alpha": float(self.config.reinject_alpha),
            "rmd_reinject_sigma_scale": float(self.config.reinject_sigma_scale),
            "rmd_reinject_mode": str(self.config.reinject_mode),
            "rmd_target_source": str(self.config.target_source),
            "rmd_hybrid_teacher_weight": float(teacher_weight),
            "rmd_hybrid_demo_weight": float(demo_weight),
            "rmd_hybrid_progress": float(hybrid_progress),
            "rmd_use_predicted_noise_reinject": int(self.config.use_predicted_noise_reinject),
            "rmd_lambda_velocity": float(self.config.lambda_velocity),
            "rmd_lambda_jerk": float(self.config.lambda_jerk),
            "rmd_lambda_high_freq": float(self.config.lambda_high_freq),
            "rmd_lambda_dct_low_freq": float(self.config.lambda_dct_low_freq),
            "rmd_lambda_dct_high_freq": float(self.config.lambda_dct_high_freq),
            "rmd_lambda_distribution": float(self.config.lambda_distribution),
            "rmd_lambda_warm_start_overlap": float(self.config.lambda_warm_start_overlap),
            "rmd_lambda_overlap_boundary": float(getattr(self.config, "lambda_overlap_boundary", 0.0)),
            "rmd_overlap_boundary_gate_mode": str(getattr(self.config, "overlap_boundary_gate_mode", "none")),
            "rmd_overlap_boundary_gate_gamma": float(getattr(self.config, "overlap_boundary_gate_gamma", 0.0)),
            "rmd_overlap_boundary_gate_floor": float(getattr(self.config, "overlap_boundary_gate_floor", 0.0)),
            "rmd_lambda_executed_smooth": float(getattr(self.config, "lambda_executed_smooth", 0.0)),
            "rmd_lambda_executed_velocity": float(getattr(self.config, "lambda_executed_velocity", 0.0)),
            "rmd_overlap_boundary_steps": int(boundary_steps),
            "rmd_executed_prefix_steps": int(prefix_steps),
            "rmd_warm_start_enabled": int(getattr(self.config, "warm_start_enabled", False)),
            "rmd_warm_start_mode": str(getattr(self.config, "warm_start_mode", "clean_blend")),
            "rmd_warm_start_blend": float(getattr(self.config, "warm_start_blend", 0.0)),
            "rmd_warm_start_low_blend": float(getattr(self.config, "warm_start_low_blend", 0.0)),
            "rmd_adaptive_sigma_enabled": int(getattr(self.config, "adaptive_sigma_enabled", False)),
            "rmd_geo_condition_enabled": int(getattr(self.config, "geo_condition_enabled", False)),
            "rmd_geo_lambda_affordance": float(getattr(self.config, "geo_lambda_affordance", 0.0)),
            "rmd_geo_lambda_keypose": float(getattr(self.config, "geo_lambda_keypose", 0.0)),
            "rmd_geo_entropy_mean": float((getattr(policy, "_last_rmd_geo_info", {}) or {}).get("entropy_mean", 0.0)),
            "rmd_geo_confidence_mean": float((getattr(policy, "_last_rmd_geo_info", {}) or {}).get("confidence_mean", 0.0)),
            "rmd_dynamic_boundary_enabled": int(getattr(self.config, "dynamic_boundary_enabled", False)),
            "rmd_dynamic_boundary_mode": str(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("mode", "disabled")),
            "rmd_v23_gate1_motion_need": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_motion_need", 0.0)),
            "rmd_v23_gate1_contact_need": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_contact_need", 0.0)),
            "rmd_v23_gate1_global_need": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_global_need", 0.0)),
            "rmd_v23_gate1_coarse_need": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_coarse_need", 0.0)),
            "rmd_v23_gate1_fine_need": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_fine_need", 0.0)),
            "rmd_v23_gate1_chosen_coarse_steps": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_coarse_steps", 0.0)),
            "rmd_v23_gate1_chosen_fine_candidates": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_fine_candidates", 0.0)),
            "rmd_v23_gate1_chosen_utility": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_utility", 0.0)),
            "rmd_v23_gate1_chosen_coarse_gain": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_coarse_gain", 0.0)),
            "rmd_v23_gate1_chosen_fine_gain": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_fine_gain", 0.0)),
            "rmd_v23_gate1_handoff_risk": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_handoff_risk", 0.0)),
            "rmd_v23_gate1_chosen_coarse_coverage": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_coarse_coverage", 0.0)),
            "rmd_v23_gate1_chosen_fine_coverage": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_fine_coverage", 0.0)),
            "rmd_v23_gate1_chosen_coarse_phase_fit": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_coarse_phase_fit", 0.0)),
            "rmd_v23_gate1_chosen_fine_phase_fit": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_fine_phase_fit", 0.0)),
            "rmd_v23_gate1_chosen_under_refine_risk": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_chosen_under_refine_risk", 0.0)),
            "rmd_v23_gate1_utility_k1": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_utility_k1", 0.0)),
            "rmd_v23_gate1_utility_k2": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_utility_k2", 0.0)),
            "rmd_v23_gate1_utility_k3": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("v23_gate1_utility_k3", 0.0)),
            "rmd_dynamic_budget_enabled": int(getattr(self.config, "dynamic_budget_enabled", False)),
            "rmd_dynamic_budget_max_steps": int(getattr(self.config, "dynamic_budget_max_steps", 4)),
            "rmd_dynamic_nfe_enabled": int(getattr(self.config, "dynamic_nfe_enabled", False)),
            "rmd_dynamic_nfe_selected_total_steps": int(
                (getattr(policy, "_last_rmd_dynamic_nfe_info", {}) or {}).get(
                    "selected_total_steps", 0)),
            "rmd_dynamic_nfe_score": float(
                (getattr(policy, "_last_rmd_dynamic_nfe_info", {}) or {}).get("score", 0.0)),
            "rmd_dynamic_nfe_score_threshold": float(
                getattr(self.config, "dynamic_nfe_score_threshold", 0.0)),
            "rmd_dynamic_nfe_high_threshold": float(
                getattr(self.config, "dynamic_nfe_high_threshold", 0.0)),
            "rmd_self_stopping_enabled": int(
                getattr(self.config, "self_stopping_enabled", False)),
            "rmd_self_stopping_runtime_available": int(self_stopping_runtime_available),
            "rmd_self_stopping_min_steps": int(
                getattr(self.config, "self_stopping_min_steps", 2)),
            "rmd_self_stopping_max_steps": int(
                getattr(self.config, "self_stopping_max_steps", 5)),
            "rmd_self_stopping_min_fine_steps": int(
                getattr(self.config, "self_stopping_min_fine_steps", 1)),
            "rmd_self_stopping_action_delta_threshold": float(
                getattr(self.config, "self_stopping_action_delta_threshold", 0.0)),
            "rmd_self_stopping_high_delta_threshold": float(
                getattr(self.config, "self_stopping_high_delta_threshold", 0.0)),
            "rmd_self_stopping_contact_tighten": float(
                getattr(self.config, "self_stopping_contact_tighten", 0.0)),
            "rmd_self_stopping_converged": float(
                last_rmd_info.get("self_stopping_converged", 0.0)),
            "rmd_self_stopping_stop_reason_code": float(
                last_rmd_info.get("self_stopping_stop_reason_code", 0.0)),
            "rmd_self_stopping_total_steps": float(
                last_rmd_info.get("self_stopping_total_steps", 0.0)),
            "rmd_self_stopping_fine_steps": float(
                last_rmd_info.get("self_stopping_fine_steps", 0.0)),
            "rmd_self_stopping_action_delta_mean": float(
                last_rmd_info.get("self_stopping_action_delta_mean", 0.0)),
            "rmd_self_stopping_action_delta_max": float(
                last_rmd_info.get("self_stopping_action_delta_max", 0.0)),
            "rmd_self_stopping_high_delta_mean": float(
                last_rmd_info.get("self_stopping_high_delta_mean", 0.0)),
            "rmd_self_stopping_high_delta_max": float(
                last_rmd_info.get("self_stopping_high_delta_max", 0.0)),
            "rmd_self_stopping_high_ratio_mean": float(
                last_rmd_info.get("self_stopping_high_ratio_mean", 0.0)),
            "rmd_self_stopping_signal_to_noise_mean": float(
                last_rmd_info.get("self_stopping_signal_to_noise_mean", 0.0)),
            "rmd_self_stopping_noise_floor_mean": float(
                last_rmd_info.get("self_stopping_noise_floor_mean", 0.0)),
            "rmd_self_stopping_continue_gain_mean": float(
                last_rmd_info.get("self_stopping_continue_gain_mean", 0.0)),
            "rmd_self_stopping_stop_risk_mean": float(
                last_rmd_info.get("self_stopping_stop_risk_mean", 0.0)),
            "rmd_self_stopping_relative_noise_floor_mean": float(
                last_rmd_info.get("self_stopping_relative_noise_floor_mean", 0.0)),
            "rmd_self_stopping_contact_score": float(
                last_rmd_info.get("self_stopping_contact_score", 0.0)),
            "rmd_dynamic_boundary_state_delta_mean": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("state_delta_mean", 0.0)),
            "rmd_dynamic_boundary_state_accel_mean": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("state_accel_mean", 0.0)),
            "rmd_dynamic_boundary_state_accel_score_mean": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("state_accel_score_mean", 0.0)),
            "rmd_dynamic_boundary_contact_dist_mean": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("contact_dist_mean", 0.0)),
            "rmd_dynamic_boundary_contact_score_mean": float(
                (getattr(policy, "_last_rmd_dynamic_boundary_info", {}) or {}).get("contact_score_mean", 0.0)),
            "rmd_difficulty_allocator_enabled": int(
                getattr(self.config, "difficulty_allocator_enabled", False)),
            "rmd_difficulty_mode": str(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("mode", "disabled")),
            "rmd_difficulty_score_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("score_mean", 0.0)),
            "rmd_difficulty_hand_score_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("hand_score_mean", 0.0)),
            "rmd_difficulty_boundary_delta_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("boundary_delta_mean", 0.0)),
            "rmd_difficulty_rejection_delta_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("rejection_delta_mean", 0.0)),
            "rmd_difficulty_local_density_score_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("local_density_score_mean", 0.0)),
            "rmd_difficulty_point_spread_mean": float(
                (getattr(policy, "_last_rmd_difficulty_info", {}) or {}).get("point_spread_mean", 0.0)),
            "rmd_rejection_enabled": int(getattr(self.config, "rejection_enabled", False)),
            "rmd_k_low": int(k_low),
            "rmd_k_high": int(k_high),
            "rmd_action_dim": int(action_dim),
            "rmd_teacher_action_shape": str(tuple(target_high.shape)),
            "rmd_student_action_shape": str(tuple(pred_high.shape)),
            "rmd_timestep_min": int(train_timesteps.min().detach().cpu()),
            "rmd_timestep_max": int(train_timesteps.max().detach().cpu()),
            "rmd_logsnr_min": float(train_logsnr.min().detach().cpu()),
            "rmd_logsnr_max": float(train_logsnr.max().detach().cpu()),
        }
        if getattr(policy, "rmd_contact_context_gate", None) is not None:
            metrics["rmd_contact_context_gate"] = float(
                torch.tanh(policy.rmd_contact_context_gate.detach()).cpu())
        context_info = getattr(policy, "_last_rmd_contact_context_info", {}) or {}
        metrics["rmd_contact_context_mode"] = str(context_info.get("mode", "disabled"))
        metrics["rmd_contact_context_configured_scale"] = float(
            context_info.get("configured_scale", 0.0))
        metrics["rmd_contact_context_norm_mean"] = float(
            context_info.get("context_norm_mean", 0.0))
        metrics["rmd_contact_context_delta_norm_mean"] = float(
            context_info.get("delta_norm_mean", 0.0))
        metrics["rmd_contact_context_base_cond_norm_mean"] = float(
            context_info.get("base_cond_norm_mean", 0.0))
        metrics["rmd_contact_context_residual_norm_mean"] = float(
            context_info.get("residual_norm_mean", 0.0))
        metrics["rmd_contact_context_residual_ratio_mean"] = float(
            context_info.get("residual_ratio_mean", 0.0))
        metrics["rmd_contact_context_adaptive_gate_mean"] = float(
            context_info.get("adaptive_gate_mean") or 0.0)
        metrics["rmd_contact_context_adaptive_gate_min"] = float(
            context_info.get("adaptive_gate_min") or 0.0)
        metrics["rmd_contact_context_adaptive_gate_max"] = float(
            context_info.get("adaptive_gate_max") or 0.0)
        return total_loss, metrics
