import json
import math
import os
import random
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy_3d.model.vision.rmd_contact_context_conditioner import (
    RMDContactContextCoarseConditioner,
)
from diffusion_policy_3d.model.vision.rmd_geo_conditioner import RMDGeoCoarseConditioner
from diffusion_policy_3d.policy.dp3 import DP3
from diffusion_policy_3d.rmd_action.config import RMDActionConfig
from diffusion_policy_3d.rmd_action.empirical_dual_gate import (
    load_frozen_empirical_dual_gate,
    scale_free_observer_features,
)
from diffusion_policy_3d.rmd_action.paper_asset_trace import RMDPaperAssetTrace
from diffusion_policy_3d.rmd_action.sampler import RMDActionSampler
from diffusion_policy_3d.rmd_action.temporal_ops import compute_k_low, logsnr_from_scheduler


class RMDActionDP3(DP3):
    """DP3 policy with a temporal coarse-to-fine RMDAction sampling branch."""

    def __init__(
            self,
            *args,
            rmd_enabled: bool = True,
            rmd_logsnr_boundary: float = -2.5,
            rmd_logsnr_split_mode: str = "steps",
            rmd_custom_timesteps: Optional[Any] = None,
            rmd_train_custom_timestep_choices: Optional[Any] = None,
            rmd_candidate_steps: int = 0,
            rmd_low_steps: int = 2,
            rmd_high_steps: int = 2,
            rmd_k_low_ratio: float = 0.5,
            rmd_reinject_alpha: float = 0.2,
            rmd_reinject_sigma_scale: float = 1.0,
            rmd_reinject_mode: str = "additive",
            rmd_lambda_low: float = 1.0,
            rmd_lambda_smooth: float = 0.01,
            rmd_lambda_velocity: float = 0.0,
            rmd_lambda_jerk: float = 0.0,
            rmd_lambda_high_freq: float = 0.0,
            rmd_lambda_dct_low_freq: float = 0.0,
            rmd_lambda_dct_high_freq: float = 0.0,
            rmd_lambda_distribution: float = 0.0,
            rmd_lambda_warm_start_overlap: float = 0.0,
            rmd_lambda_overlap_boundary: float = 0.0,
            rmd_overlap_boundary_steps: int = 1,
            rmd_overlap_boundary_detach_coarse: bool = True,
            rmd_overlap_boundary_gate_mode: str = "none",
            rmd_overlap_boundary_gate_gamma: float = 0.0,
            rmd_overlap_boundary_gate_floor: float = 0.0,
            rmd_lambda_executed_smooth: float = 0.0,
            rmd_lambda_executed_velocity: float = 0.0,
            rmd_executed_prefix_steps: int = 3,
            rmd_warm_start_enabled: bool = False,
            rmd_warm_start_mode: str = "clean_blend",
            rmd_warm_start_blend: float = 0.2,
            rmd_warm_start_low_blend: float = 0.0,
            rmd_warm_start_shift: int = -1,
            rmd_warm_start_overlap_steps: int = 1,
            rmd_adaptive_sigma_enabled: bool = False,
            rmd_adaptive_sigma_mode: str = "velocity",
            rmd_adaptive_sigma_noise_to_clean_ratio: float = 0.22,
            rmd_adaptive_sigma_velocity_scale: float = 0.5,
            rmd_adaptive_sigma_min: float = 0.25,
            rmd_adaptive_sigma_max: float = 1.0,
            rmd_loss_type: str = "mse",
            rmd_downsample_mode: str = "avg",
            rmd_target_source: str = "demo",
            rmd_hybrid_teacher_weight_start: float = 1.0,
            rmd_hybrid_teacher_weight_end: float = 0.0,
            rmd_hybrid_demo_weight_start: float = 0.0,
            rmd_hybrid_demo_weight_end: float = 1.0,
            rmd_hybrid_transition_start_epoch: int = 300,
            rmd_hybrid_transition_end_epoch: int = 1800,
            rmd_detach_coarse_for_fine: bool = False,
            rmd_train_obs_encoder: bool = False,
            rmd_use_predicted_noise_reinject: bool = False,
            rmd_log_every_steps: int = 1,
            rmd_refresh_normalizer_from_dataset: bool = False,
            rmd_runtime_diagnostics_level: str = "full",
            rmd_v0_consistent_bridge_enabled: bool = False,
            rmd_voc_enabled: bool = False,
            rmd_voc_weights_path: str = "",
            rmd_ablation_mode: str = "none",
            rmd_ablation_force_path: str = "",
            rmd_ablation_matched_path_pool_path: str = "",
            rmd_ablation_matched_scheduler_seed: int = 0,
            rmd_geo_condition_enabled: bool = False,
            rmd_geo_token_dim: int = 32,
            rmd_geo_hidden_dim: int = 128,
            rmd_geo_keypose_dim: int = 3,
            rmd_geo_token_scale: float = 1.0,
            rmd_geo_detach_tokens: bool = False,
            rmd_geo_lambda_affordance: float = 0.0,
            rmd_geo_lambda_keypose: float = 0.0,
            rmd_dynamic_boundary_enabled: bool = False,
            rmd_dynamic_boundary_mode: str = "geo",
            rmd_dynamic_boundary_base: float = 2.0,
            rmd_dynamic_boundary_confidence_scale: float = 0.5,
            rmd_dynamic_boundary_uncertainty_scale: float = 0.5,
            rmd_dynamic_boundary_min: float = 0.5,
            rmd_dynamic_boundary_max: float = 2.5,
            rmd_dynamic_boundary_state_delta_ref: float = 0.06,
            rmd_dynamic_boundary_state_delta_scale: float = 0.45,
            rmd_dynamic_boundary_state_accel_ref: float = 0.03,
            rmd_dynamic_boundary_state_accel_scale: float = 0.25,
            rmd_dynamic_boundary_contact_ref: float = 0.08,
            rmd_dynamic_boundary_contact_scale: float = 0.45,
            rmd_dynamic_boundary_quantile_gamma: float = 1.0,
            rmd_dynamic_boundary_source_offset: float = 0.25,
            rmd_dynamic_boundary_source_scale: float = 0.50,
            rmd_dynamic_budget_enabled: bool = False,
            rmd_dynamic_budget_max_steps: int = 4,
            rmd_dynamic_budget_min_coarse_steps: int = 1,
            rmd_dynamic_budget_min_fine_steps: int = 1,
            rmd_dynamic_nfe_enabled: bool = False,
            rmd_dynamic_nfe_min_steps: int = 3,
            rmd_dynamic_nfe_max_steps: int = 4,
            rmd_dynamic_nfe_score_threshold: float = 0.55,
            rmd_dynamic_nfe_high_threshold: float = 0.75,
            rmd_dynamic_nfe_score_mode: str = "obs_proxy_max",
            rmd_self_stopping_enabled: bool = False,
            rmd_self_stopping_min_steps: int = 2,
            rmd_self_stopping_max_steps: int = 5,
            rmd_self_stopping_action_delta_threshold: float = 0.035,
            rmd_self_stopping_high_delta_threshold: float = 0.08,
            rmd_self_stopping_contact_tighten: float = 1.0,
            rmd_self_stopping_min_fine_steps: int = 1,
            rmd_self_stopping_metric_eps: float = 1.0e-6,
            rmd_self_stopping_formula_mode: str = "fixed_and",
            rmd_self_stopping_snr_beta: float = 0.75,
            rmd_self_stopping_difficulty_eta: float = 0.35,
            rmd_self_stopping_high_delta_weight: float = 0.25,
            rmd_self_stopping_tolerance_scale: float = 0.75,
            rmd_self_stopping_relative_threshold_easy: float = 0.78,
            rmd_self_stopping_relative_threshold_hard: float = 0.42,
            rmd_difficulty_allocator_enabled: bool = False,
            rmd_difficulty_feature_dim: int = 8,
            rmd_difficulty_feature_formula_mode: str = "legacy_refs",
            rmd_difficulty_hidden_dim: int = 64,
            rmd_difficulty_init_score: float = 0.45,
            rmd_difficulty_boundary_delta_scale: float = 0.35,
            rmd_difficulty_rejection_delta_scale: float = 0.25,
            rmd_difficulty_lambda: float = 0.05,
            rmd_difficulty_target_error_weight: float = 0.45,
            rmd_difficulty_target_low_error_weight: float = 0.15,
            rmd_difficulty_target_freq_weight: float = 0.20,
            rmd_difficulty_target_obs_weight: float = 0.20,
            rmd_empirical_dual_gate_enabled: bool = False,
            rmd_empirical_dual_gate_formula: str = "ordinal_h32",
            rmd_empirical_dual_gate_weights_path: str = "",
            rmd_analytic_dual_gate_enabled: bool = False,
            rmd_analytic_dual_gate_formula: str = "balanced",
            rmd_analytic_coarse_kappa: float = 1.0,
            rmd_analytic_coarse_kappa_step1: float = -1.0,
            rmd_analytic_coarse_kappa_step2: float = -1.0,
            rmd_analytic_coarse_stage1_ema_decay: float = 0.0,
            rmd_analytic_coarse_stage1_ema_weight: float = 0.0,
            rmd_analytic_coarse_stage2_raw_weight: float = 1.0,
            rmd_analytic_coarse_persistence_weight: float = 0.0,
            rmd_analytic_coarse_persistence_floor: float = 0.1,
            rmd_analytic_coarse_persistence_raw_ceiling: float = 1.0,
            rmd_analytic_coarse_persistence_temperature: float = 0.1,
            rmd_analytic_coarse_span_persistence_weight: float = 0.0,
            rmd_analytic_coarse_structure_weight: float = 0.0,
            rmd_analytic_coarse_structure_cap: float = 0.3,
            rmd_analytic_coarse_centered_structure_weight: float = 0.0,
            rmd_analytic_coarse_structure_center: float = 0.0982,
            rmd_analytic_coarse_structure_scale: float = 0.0296,
            rmd_analytic_coarse_centered_temperature: float = 0.35,
            rmd_analytic_coarse_inverse_structure_weight: float = 0.0,
            rmd_analytic_fine_kappa: float = 1.0,
            rmd_analytic_fine_kappa_step2: float = -1.0,
            rmd_analytic_fine_kappa_step3: float = -1.0,
            rmd_analytic_geometry_weight: float = 0.5,
            rmd_analytic_span_weight: float = 0.5,
            rmd_analytic_precision_weight: float = 0.5,
            rmd_analytic_high_weight: float = 0.5,
            rmd_analytic_fine_precision_weight: float = 0.5,
            rmd_analytic_fine_handoff_weight: float = 0.0,
            rmd_analytic_fine_noise_weight: float = 0.0,
            rmd_analytic_fine_structure_weight: float = 0.0,
            rmd_analytic_fine_structure_cap: float = 0.3,
            rmd_analytic_fine_ema_decay: float = 0.0,
            rmd_analytic_fine_centered_structure_weight: float = 0.0,
            rmd_analytic_fine_structure_center: float = 0.1214,
            rmd_analytic_fine_structure_scale: float = 0.0321,
            rmd_analytic_fine_centered_temperature: float = 0.5,
            rmd_analytic_fine_evidence_decay: float = 0.95,
            rmd_analytic_fine_evidence_warmup: int = 4,
            rmd_analytic_fine_evidence_gain: float = 0.25,
            rmd_analytic_fine_evidence_step2_center: float = 0.25115,
            rmd_analytic_fine_evidence_step3_low: float = 0.58990,
            rmd_analytic_fine_evidence_step3_high: float = 0.67035,
            rmd_analytic_fine_evidence_gate1_low: float = 0.50585,
            rmd_analytic_fine_evidence_gate1_high: float = 0.73030,
            rmd_rejection_enabled: bool = False,
            rmd_rejection_threshold: float = 0.35,
            rmd_rejection_blend_max: float = 0.5,
            rmd_rejection_geo_uncertainty_weight: float = 0.2,
            rmd_contact_context_enabled: bool = False,
            rmd_contact_context_token_dim: int = 32,
            rmd_contact_context_hidden_dim: int = 128,
            rmd_contact_context_local_point_count: int = 64,
            rmd_contact_context_token_set: str = "local_and_history",
            rmd_contact_context_injection_mode: str = "gated",
            rmd_contact_context_residual_scale: float = 0.05,
            rmd_contact_context_projection_init_std: float = 0.02,
            rmd_contact_context_adaptive_gate_hidden_dim: int = 64,
            rmd_contact_context_adaptive_gate_init_bias: float = -3.0,
            rmd_coarse_down_dims: Optional[list] = None,
            **kwargs):
        super().__init__(*args, **kwargs)
        self._ensure_unet_config(kwargs)

        self.rmd_config = RMDActionConfig(
            enabled=rmd_enabled,
            logsnr_boundary=rmd_logsnr_boundary,
            logsnr_split_mode=rmd_logsnr_split_mode,
            custom_timesteps=rmd_custom_timesteps,
            train_custom_timestep_choices=rmd_train_custom_timestep_choices,
            candidate_steps=rmd_candidate_steps,
            low_steps=rmd_low_steps,
            high_steps=rmd_high_steps,
            k_low_ratio=rmd_k_low_ratio,
            reinject_alpha=rmd_reinject_alpha,
            reinject_sigma_scale=rmd_reinject_sigma_scale,
            reinject_mode=rmd_reinject_mode,
            lambda_low=rmd_lambda_low,
            lambda_smooth=rmd_lambda_smooth,
            lambda_velocity=rmd_lambda_velocity,
            lambda_jerk=rmd_lambda_jerk,
            lambda_high_freq=rmd_lambda_high_freq,
            lambda_dct_low_freq=rmd_lambda_dct_low_freq,
            lambda_dct_high_freq=rmd_lambda_dct_high_freq,
            lambda_distribution=rmd_lambda_distribution,
            lambda_warm_start_overlap=rmd_lambda_warm_start_overlap,
            lambda_overlap_boundary=rmd_lambda_overlap_boundary,
            overlap_boundary_steps=rmd_overlap_boundary_steps,
            overlap_boundary_detach_coarse=rmd_overlap_boundary_detach_coarse,
            overlap_boundary_gate_mode=rmd_overlap_boundary_gate_mode,
            overlap_boundary_gate_gamma=rmd_overlap_boundary_gate_gamma,
            overlap_boundary_gate_floor=rmd_overlap_boundary_gate_floor,
            lambda_executed_smooth=rmd_lambda_executed_smooth,
            lambda_executed_velocity=rmd_lambda_executed_velocity,
            executed_prefix_steps=rmd_executed_prefix_steps,
            warm_start_enabled=rmd_warm_start_enabled,
            warm_start_mode=rmd_warm_start_mode,
            warm_start_blend=rmd_warm_start_blend,
            warm_start_low_blend=rmd_warm_start_low_blend,
            warm_start_shift=rmd_warm_start_shift,
            warm_start_overlap_steps=rmd_warm_start_overlap_steps,
            adaptive_sigma_enabled=rmd_adaptive_sigma_enabled,
            adaptive_sigma_mode=rmd_adaptive_sigma_mode,
            adaptive_sigma_noise_to_clean_ratio=rmd_adaptive_sigma_noise_to_clean_ratio,
            adaptive_sigma_velocity_scale=rmd_adaptive_sigma_velocity_scale,
            adaptive_sigma_min=rmd_adaptive_sigma_min,
            adaptive_sigma_max=rmd_adaptive_sigma_max,
            loss_type=rmd_loss_type,
            downsample_mode=rmd_downsample_mode,
            target_source=rmd_target_source,
            hybrid_teacher_weight_start=rmd_hybrid_teacher_weight_start,
            hybrid_teacher_weight_end=rmd_hybrid_teacher_weight_end,
            hybrid_demo_weight_start=rmd_hybrid_demo_weight_start,
            hybrid_demo_weight_end=rmd_hybrid_demo_weight_end,
            hybrid_transition_start_epoch=rmd_hybrid_transition_start_epoch,
            hybrid_transition_end_epoch=rmd_hybrid_transition_end_epoch,
            detach_coarse_for_fine=rmd_detach_coarse_for_fine,
            train_obs_encoder=rmd_train_obs_encoder,
            use_predicted_noise_reinject=rmd_use_predicted_noise_reinject,
            log_every_steps=rmd_log_every_steps,
            refresh_normalizer_from_dataset=rmd_refresh_normalizer_from_dataset,
            runtime_diagnostics_level=rmd_runtime_diagnostics_level,
            v0_consistent_bridge_enabled=rmd_v0_consistent_bridge_enabled,
            voc_enabled=rmd_voc_enabled,
            voc_weights_path=rmd_voc_weights_path,
            ablation_mode=rmd_ablation_mode,
            ablation_force_path=rmd_ablation_force_path,
            ablation_matched_path_pool_path=rmd_ablation_matched_path_pool_path,
            ablation_matched_scheduler_seed=rmd_ablation_matched_scheduler_seed,
            geo_condition_enabled=rmd_geo_condition_enabled,
            geo_token_dim=rmd_geo_token_dim,
            geo_hidden_dim=rmd_geo_hidden_dim,
            geo_keypose_dim=rmd_geo_keypose_dim,
            geo_token_scale=rmd_geo_token_scale,
            geo_detach_tokens=rmd_geo_detach_tokens,
            geo_lambda_affordance=rmd_geo_lambda_affordance,
            geo_lambda_keypose=rmd_geo_lambda_keypose,
            dynamic_boundary_enabled=rmd_dynamic_boundary_enabled,
            dynamic_boundary_mode=rmd_dynamic_boundary_mode,
            dynamic_boundary_base=rmd_dynamic_boundary_base,
            dynamic_boundary_confidence_scale=rmd_dynamic_boundary_confidence_scale,
            dynamic_boundary_uncertainty_scale=rmd_dynamic_boundary_uncertainty_scale,
            dynamic_boundary_min=rmd_dynamic_boundary_min,
            dynamic_boundary_max=rmd_dynamic_boundary_max,
            dynamic_boundary_state_delta_ref=rmd_dynamic_boundary_state_delta_ref,
            dynamic_boundary_state_delta_scale=rmd_dynamic_boundary_state_delta_scale,
            dynamic_boundary_state_accel_ref=rmd_dynamic_boundary_state_accel_ref,
            dynamic_boundary_state_accel_scale=rmd_dynamic_boundary_state_accel_scale,
            dynamic_boundary_contact_ref=rmd_dynamic_boundary_contact_ref,
            dynamic_boundary_contact_scale=rmd_dynamic_boundary_contact_scale,
            dynamic_boundary_quantile_gamma=rmd_dynamic_boundary_quantile_gamma,
            dynamic_boundary_source_offset=rmd_dynamic_boundary_source_offset,
            dynamic_boundary_source_scale=rmd_dynamic_boundary_source_scale,
            dynamic_budget_enabled=rmd_dynamic_budget_enabled,
            dynamic_budget_max_steps=rmd_dynamic_budget_max_steps,
            dynamic_budget_min_coarse_steps=rmd_dynamic_budget_min_coarse_steps,
            dynamic_budget_min_fine_steps=rmd_dynamic_budget_min_fine_steps,
            dynamic_nfe_enabled=rmd_dynamic_nfe_enabled,
            dynamic_nfe_min_steps=rmd_dynamic_nfe_min_steps,
            dynamic_nfe_max_steps=rmd_dynamic_nfe_max_steps,
            dynamic_nfe_score_threshold=rmd_dynamic_nfe_score_threshold,
            dynamic_nfe_high_threshold=rmd_dynamic_nfe_high_threshold,
            dynamic_nfe_score_mode=rmd_dynamic_nfe_score_mode,
            self_stopping_enabled=rmd_self_stopping_enabled,
            self_stopping_min_steps=rmd_self_stopping_min_steps,
            self_stopping_max_steps=rmd_self_stopping_max_steps,
            self_stopping_action_delta_threshold=rmd_self_stopping_action_delta_threshold,
            self_stopping_high_delta_threshold=rmd_self_stopping_high_delta_threshold,
            self_stopping_contact_tighten=rmd_self_stopping_contact_tighten,
            self_stopping_min_fine_steps=rmd_self_stopping_min_fine_steps,
            self_stopping_metric_eps=rmd_self_stopping_metric_eps,
            self_stopping_formula_mode=rmd_self_stopping_formula_mode,
            self_stopping_snr_beta=rmd_self_stopping_snr_beta,
            self_stopping_difficulty_eta=rmd_self_stopping_difficulty_eta,
            self_stopping_high_delta_weight=rmd_self_stopping_high_delta_weight,
            self_stopping_tolerance_scale=rmd_self_stopping_tolerance_scale,
            self_stopping_relative_threshold_easy=rmd_self_stopping_relative_threshold_easy,
            self_stopping_relative_threshold_hard=rmd_self_stopping_relative_threshold_hard,
            difficulty_allocator_enabled=rmd_difficulty_allocator_enabled,
            difficulty_feature_dim=rmd_difficulty_feature_dim,
            difficulty_feature_formula_mode=rmd_difficulty_feature_formula_mode,
            difficulty_hidden_dim=rmd_difficulty_hidden_dim,
            difficulty_init_score=rmd_difficulty_init_score,
            difficulty_boundary_delta_scale=rmd_difficulty_boundary_delta_scale,
            difficulty_rejection_delta_scale=rmd_difficulty_rejection_delta_scale,
            difficulty_lambda=rmd_difficulty_lambda,
            difficulty_target_error_weight=rmd_difficulty_target_error_weight,
            difficulty_target_low_error_weight=rmd_difficulty_target_low_error_weight,
            difficulty_target_freq_weight=rmd_difficulty_target_freq_weight,
            difficulty_target_obs_weight=rmd_difficulty_target_obs_weight,
            empirical_dual_gate_enabled=rmd_empirical_dual_gate_enabled,
            empirical_dual_gate_formula=rmd_empirical_dual_gate_formula,
            empirical_dual_gate_weights_path=rmd_empirical_dual_gate_weights_path,
            analytic_dual_gate_enabled=rmd_analytic_dual_gate_enabled,
            analytic_dual_gate_formula=rmd_analytic_dual_gate_formula,
            analytic_coarse_kappa=rmd_analytic_coarse_kappa,
            analytic_coarse_kappa_step1=rmd_analytic_coarse_kappa_step1,
            analytic_coarse_kappa_step2=rmd_analytic_coarse_kappa_step2,
            analytic_coarse_stage1_ema_decay=(
                rmd_analytic_coarse_stage1_ema_decay),
            analytic_coarse_stage1_ema_weight=(
                rmd_analytic_coarse_stage1_ema_weight),
            analytic_coarse_stage2_raw_weight=(
                rmd_analytic_coarse_stage2_raw_weight),
            analytic_coarse_persistence_weight=rmd_analytic_coarse_persistence_weight,
            analytic_coarse_persistence_floor=rmd_analytic_coarse_persistence_floor,
            analytic_coarse_persistence_raw_ceiling=(
                rmd_analytic_coarse_persistence_raw_ceiling),
            analytic_coarse_persistence_temperature=(
                rmd_analytic_coarse_persistence_temperature),
            analytic_coarse_span_persistence_weight=(
                rmd_analytic_coarse_span_persistence_weight),
            analytic_coarse_structure_weight=(
                rmd_analytic_coarse_structure_weight),
            analytic_coarse_structure_cap=rmd_analytic_coarse_structure_cap,
            analytic_coarse_centered_structure_weight=(
                rmd_analytic_coarse_centered_structure_weight),
            analytic_coarse_structure_center=(
                rmd_analytic_coarse_structure_center),
            analytic_coarse_structure_scale=(
                rmd_analytic_coarse_structure_scale),
            analytic_coarse_centered_temperature=(
                rmd_analytic_coarse_centered_temperature),
            analytic_coarse_inverse_structure_weight=(
                rmd_analytic_coarse_inverse_structure_weight),
            analytic_fine_kappa=rmd_analytic_fine_kappa,
            analytic_fine_kappa_step2=rmd_analytic_fine_kappa_step2,
            analytic_fine_kappa_step3=rmd_analytic_fine_kappa_step3,
            analytic_geometry_weight=rmd_analytic_geometry_weight,
            analytic_span_weight=rmd_analytic_span_weight,
            analytic_precision_weight=rmd_analytic_precision_weight,
            analytic_high_weight=rmd_analytic_high_weight,
            analytic_fine_precision_weight=rmd_analytic_fine_precision_weight,
            analytic_fine_handoff_weight=rmd_analytic_fine_handoff_weight,
            analytic_fine_noise_weight=rmd_analytic_fine_noise_weight,
            analytic_fine_structure_weight=rmd_analytic_fine_structure_weight,
            analytic_fine_structure_cap=rmd_analytic_fine_structure_cap,
            analytic_fine_ema_decay=rmd_analytic_fine_ema_decay,
            analytic_fine_centered_structure_weight=(
                rmd_analytic_fine_centered_structure_weight),
            analytic_fine_structure_center=rmd_analytic_fine_structure_center,
            analytic_fine_structure_scale=rmd_analytic_fine_structure_scale,
            analytic_fine_centered_temperature=(
                rmd_analytic_fine_centered_temperature),
            analytic_fine_evidence_decay=rmd_analytic_fine_evidence_decay,
            analytic_fine_evidence_warmup=rmd_analytic_fine_evidence_warmup,
            analytic_fine_evidence_gain=rmd_analytic_fine_evidence_gain,
            analytic_fine_evidence_step2_center=(
                rmd_analytic_fine_evidence_step2_center),
            analytic_fine_evidence_step3_low=(
                rmd_analytic_fine_evidence_step3_low),
            analytic_fine_evidence_step3_high=(
                rmd_analytic_fine_evidence_step3_high),
            analytic_fine_evidence_gate1_low=(
                rmd_analytic_fine_evidence_gate1_low),
            analytic_fine_evidence_gate1_high=(
                rmd_analytic_fine_evidence_gate1_high),
            rejection_enabled=rmd_rejection_enabled,
            rejection_threshold=rmd_rejection_threshold,
            rejection_blend_max=rmd_rejection_blend_max,
            rejection_geo_uncertainty_weight=rmd_rejection_geo_uncertainty_weight,
            contact_context_enabled=rmd_contact_context_enabled,
            contact_context_token_dim=rmd_contact_context_token_dim,
            contact_context_hidden_dim=rmd_contact_context_hidden_dim,
            contact_context_local_point_count=rmd_contact_context_local_point_count,
            contact_context_token_set=rmd_contact_context_token_set,
            contact_context_injection_mode=rmd_contact_context_injection_mode,
            contact_context_residual_scale=rmd_contact_context_residual_scale,
            contact_context_projection_init_std=rmd_contact_context_projection_init_std,
            contact_context_adaptive_gate_hidden_dim=rmd_contact_context_adaptive_gate_hidden_dim,
            contact_context_adaptive_gate_init_bias=rmd_contact_context_adaptive_gate_init_bias,
        )
        self.rmd_sampler = RMDActionSampler(self.rmd_config)
        self.last_rmd_info = {}
        self._rmd_prev_nsample = None
        self._last_rmd_geo_info = {}
        self._last_rmd_dynamic_boundary_info = {}
        self._last_rmd_dynamic_nfe_info = {}
        self._last_rmd_difficulty_info = {}
        self._last_rmd_difficulty_score_tensor = None
        self._last_rmd_difficulty_hand_score_tensor = None
        self._rmd_analytic_gate1_score_ema = None
        self._rmd_analytic_gate2_score_ema = None
        self._rmd_analytic_gate2_evidence_state = None
        self._last_rmd_empirical_dual_gate_info = {}
        self._last_rmd_analytic_dual_gate_observer = {}
        self._rmd_runtime_stats = {}
        self._last_rmd_contact_context_info = {}
        self._rmd_paper_trace = None
        self._rmd_paper_trace_root = None
        self._rmd_paper_trace_active = False
        self._rmd_paper_trace_context = {}
        self._rmd_paper_trace_requested = bool(
            os.environ.get("RMD_PAPER_TRACE_DIR", "").strip())
        self.rmd_geo_conditioner = self._make_geo_conditioner()
        self.rmd_contact_context_conditioner = self._make_contact_context_conditioner()
        self.rmd_contact_context_projection = self._make_contact_context_projection()
        self.rmd_difficulty_allocator = self._make_difficulty_allocator()
        # This frozen allocator is an external calibration artifact. Keep it
        # out of the policy state_dict so old V6 checkpoints remain loadable
        # and resumes continue to use the explicitly configured formula file.
        self.__dict__["rmd_empirical_dual_gate"] = self._make_empirical_dual_gate()
        contact_context_mode = str(
            getattr(self.rmd_config, "contact_context_injection_mode", "gated")).lower()
        self.rmd_contact_context_gate = (
            nn.Parameter(torch.zeros((), dtype=torch.float32))
            if self.rmd_contact_context_conditioner is not None and contact_context_mode == "gated"
            else None)
        self.rmd_contact_context_adaptive_gate = self._make_contact_context_adaptive_gate()

        coarse_down_dims = self._resolve_coarse_down_dims(rmd_coarse_down_dims)
        self.coarse_unet_config = self._make_coarse_unet_config(coarse_down_dims)
        self.coarse_model = ConditionalUnet1D(*self.coarse_unet_config)

    def _ensure_unet_config(self, init_kwargs: Dict[str, Any]):
        if hasattr(self, "unet_config"):
            return

        action_dim = self.action_dim
        obs_feature_dim = self.obs_feature_dim
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if self.obs_as_global_cond:
            input_dim = action_dim
            if "cross_attention" in self.condition_type:
                global_cond_dim = obs_feature_dim
            else:
                global_cond_dim = obs_feature_dim * self.n_obs_steps

        self.unet_config = (
            input_dim,
            None,
            global_cond_dim,
            init_kwargs.get("diffusion_step_embed_dim", 256),
            init_kwargs.get("down_dims", (256, 512, 1024)),
            init_kwargs.get("kernel_size", 5),
            init_kwargs.get("n_groups", 8),
            self.condition_type,
            init_kwargs.get("use_down_condition", True),
            init_kwargs.get("use_mid_condition", True),
            init_kwargs.get("use_up_condition", True),
        )

    def reset(self):
        super().reset()
        self._rmd_prev_nsample = None
        self._rmd_analytic_gate1_score_ema = None
        self._rmd_analytic_gate2_score_ema = None
        self._rmd_analytic_gate2_evidence_state = None
        self._last_rmd_geo_info = {}
        self._last_rmd_contact_context_info = {}
        self._last_rmd_difficulty_info = {}
        self._last_rmd_difficulty_score_tensor = None
        self._last_rmd_difficulty_hand_score_tensor = None

    def _make_geo_conditioner(self):
        if not bool(getattr(self.rmd_config, "geo_condition_enabled", False)):
            return None
        if "cross_attention" in self.condition_type:
            raise NotImplementedError(
                "RMD geo coarse conditioning currently supports film/global conditioning only")
        state_shape = getattr(self.obs_encoder, "state_shape", None)
        if state_shape is None:
            state_dim = 0
        else:
            state_dim = int(state_shape[0])
        keypose_dim = max(1, min(int(getattr(self.rmd_config, "geo_keypose_dim", 3)), self.action_dim))
        return RMDGeoCoarseConditioner(
            point_dim=3,
            state_dim=state_dim,
            token_dim=int(getattr(self.rmd_config, "geo_token_dim", 32)),
            hidden_dim=int(getattr(self.rmd_config, "geo_hidden_dim", 128)),
            keypose_dim=keypose_dim)

    def _rmd_global_condition_dim(self) -> Optional[int]:
        if not self.obs_as_global_cond or "cross_attention" in self.condition_type:
            return None
        return int(self.obs_feature_dim * self.n_obs_steps)

    def _make_contact_context_conditioner(self):
        if not bool(getattr(self.rmd_config, "contact_context_enabled", False)):
            return None
        global_cond_dim = self._rmd_global_condition_dim()
        if global_cond_dim is None:
            raise NotImplementedError(
                "RMD contact-context conditioning requires film/global observation conditioning")
        state_shape = getattr(self.obs_encoder, "state_shape", None)
        state_dim = 0 if state_shape is None else int(state_shape[0])
        return RMDContactContextCoarseConditioner(
            point_dim=3,
            state_dim=state_dim,
            token_dim=int(getattr(self.rmd_config, "contact_context_token_dim", 32)),
            hidden_dim=int(getattr(self.rmd_config, "contact_context_hidden_dim", 128)),
            local_point_count=int(
                getattr(self.rmd_config, "contact_context_local_point_count", 64)),
            token_set=str(getattr(
                self.rmd_config, "contact_context_token_set", "local_and_history")),
        )

    def _make_contact_context_projection(self):
        if self.rmd_contact_context_conditioner is None:
            return None
        global_cond_dim = self._rmd_global_condition_dim()
        projection = nn.Linear(self.rmd_contact_context_conditioner.output_dim, global_cond_dim)
        if str(getattr(self.rmd_config, "contact_context_injection_mode", "gated")).lower() in {
                "fixed_normalized_residual", "adaptive_normalized_residual"}:
            nn.init.normal_(
                projection.weight,
                mean=0.0,
                std=float(getattr(self.rmd_config, "contact_context_projection_init_std", 0.02)))
            nn.init.zeros_(projection.bias)
        return projection

    def _make_contact_context_adaptive_gate(self):
        if self.rmd_contact_context_conditioner is None:
            return None
        mode = str(getattr(self.rmd_config, "contact_context_injection_mode", "gated")).lower()
        if mode != "adaptive_normalized_residual":
            return None
        context_dim = self.rmd_contact_context_conditioner.output_dim
        hidden_dim = int(getattr(
            self.rmd_config, "contact_context_adaptive_gate_hidden_dim", 64))
        gate = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(gate[-1].weight)
        nn.init.constant_(
            gate[-1].bias,
            float(getattr(self.rmd_config, "contact_context_adaptive_gate_init_bias", -3.0)))
        return gate

    def _make_difficulty_allocator(self):
        if not bool(getattr(self.rmd_config, "difficulty_allocator_enabled", False)):
            return None
        feature_dim = int(getattr(self.rmd_config, "difficulty_feature_dim", 8))
        hidden_dim = int(getattr(self.rmd_config, "difficulty_hidden_dim", 64))
        allocator = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        init_score = float(getattr(self.rmd_config, "difficulty_init_score", 0.45))
        init_score = max(1e-4, min(1.0 - 1e-4, init_score))
        with torch.no_grad():
            nn.init.zeros_(allocator[-1].weight)
            allocator[-1].bias.zero_()
            allocator[-1].bias[0] = math.log(init_score / (1.0 - init_score))
        return allocator

    def _make_empirical_dual_gate(self):
        if not bool(getattr(self.rmd_config, "empirical_dual_gate_enabled", False)):
            return None
        path = str(getattr(self.rmd_config, "empirical_dual_gate_weights_path", "")).strip()
        if not path:
            raise ValueError(
                "rmd empirical dual gate is enabled but no weights path was configured")
        gate = load_frozen_empirical_dual_gate(path)
        configured_formula = str(getattr(
            self.rmd_config, "empirical_dual_gate_formula", gate.formula))
        if configured_formula != gate.formula:
            raise ValueError(
                "empirical dual-gate formula mismatch: "
                f"config={configured_formula!r}, checkpoint={gate.formula!r}")
        return gate

    def rmd_empirical_dual_gate_allocation(self, obs_dict):
        if self.rmd_empirical_dual_gate is None:
            self._last_rmd_empirical_dual_gate_info = {}
            return None
        point_cloud, state, previous_state = self._contact_context_inputs(obs_dict)
        features = scale_free_observer_features(
            point_cloud[..., :3], state, previous_state)
        gate = self.rmd_empirical_dual_gate
        gate_device = gate.feature_mean.device
        if gate_device != features.device:
            gate = gate.to(features.device)
            self.__dict__["rmd_empirical_dual_gate"] = gate
        diagnostics = str(getattr(
            self.rmd_config, "runtime_diagnostics_level", "light")).lower() in {
                "full", "debug", "verbose"}
        coarse_steps, fine_steps, info = gate(
            features, diagnostics=diagnostics)
        self._last_rmd_empirical_dual_gate_info = info
        return coarse_steps, fine_steps

    def rmd_prepare_analytic_dual_gate_observer(self, obs_dict):
        if not bool(getattr(self.rmd_config, "analytic_dual_gate_enabled", False)):
            self._last_rmd_analytic_dual_gate_observer = {}
            return None
        point_cloud, state, previous_state = self._contact_context_inputs(obs_dict)
        features = scale_free_observer_features(
            point_cloud[..., :3], state, previous_state)
        motion = features[..., 0]
        accel = features[..., 1]
        contact = torch.maximum(features[..., 2], features[..., 4])
        density = features[..., 3]
        shape = features[..., 5]
        geometry = torch.sqrt((shape.square() + motion.square()).clamp_min(0.0))
        precision = torch.sqrt(
            (contact.square() + density.square() + accel.square()).clamp_min(0.0))
        observer = {
            "geometry": geometry,
            "precision": precision,
            "motion": motion,
            "contact": contact,
            "shape": shape,
        }
        self._last_rmd_analytic_dual_gate_observer = observer
        return observer

    def _resolve_warm_start_shift(self, horizon: int) -> int:
        configured_shift = int(getattr(self.rmd_config, "warm_start_shift", -1))
        if configured_shift >= 0:
            return min(horizon, configured_shift)
        start = max(0, int(self.n_obs_steps) - 1)
        executed_steps = max(1, horizon - start)
        return min(max(1, executed_steps), max(1, horizon - 1))

    def get_rmd_warm_start_prior(self, reference: torch.Tensor):
        prev = self._rmd_prev_nsample
        if prev is None:
            return None
        if prev.ndim != reference.ndim:
            return None
        if prev.shape[0] != reference.shape[0] or prev.shape[-1] != reference.shape[-1]:
            return None

        horizon = reference.shape[1]
        prev = prev.to(device=reference.device, dtype=reference.dtype)
        if prev.shape[1] != horizon:
            return None

        shift = self._resolve_warm_start_shift(horizon)
        if shift <= 0:
            return prev
        if shift >= horizon:
            return prev[:, -1:].expand(-1, horizon, -1)

        tail = prev[:, shift:]
        pad = prev[:, -1:].expand(-1, shift, -1)
        return torch.cat([tail, pad], dim=1)

    def _resolve_coarse_down_dims(self, requested_dims):
        if requested_dims is not None:
            return list(requested_dims)

        down_dims = list(self.unet_config[4])
        k_low = compute_k_low(self.horizon, self.rmd_config.k_low_ratio)
        max_downsamples = int(math.floor(math.log2(max(1, k_low))))
        max_dims = max(1, max_downsamples + 1)
        return down_dims[:min(len(down_dims), max_dims)]

    def _make_coarse_unet_config(self, coarse_down_dims):
        (
            input_dim,
            local_cond_dim,
            global_cond_dim,
            diffusion_step_embed_dim,
            _down_dims,
            kernel_size,
            n_groups,
            condition_type,
            use_down_condition,
            use_mid_condition,
            use_up_condition,
        ) = self.unet_config
        if self.rmd_geo_conditioner is not None:
            geo_dim = int(self.rmd_geo_conditioner.output_dim)
            global_cond_dim = geo_dim if global_cond_dim is None else global_cond_dim + geo_dim
        return (
            input_dim,
            local_cond_dim,
            global_cond_dim,
            diffusion_step_embed_dim,
            coarse_down_dims,
            kernel_size,
            n_groups,
            condition_type,
            use_down_condition,
            use_mid_condition,
            use_up_condition,
        )

    def initialize_coarse_from_fine(self) -> int:
        fine_state = self.model.state_dict()
        coarse_state = self.coarse_model.state_dict()
        compatible = {
            key: value
            for key, value in fine_state.items()
            if key in coarse_state and tuple(coarse_state[key].shape) == tuple(value.shape)
        }
        coarse_state.update(compatible)
        self.coarse_model.load_state_dict(coarse_state)
        return len(compatible)

    def build_conditioning(self, obs_dict: Dict[str, torch.Tensor]):
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]

        value = next(iter(nobs.values()))
        batch_size = value.shape[0]
        horizon = self.horizon
        action_dim = self.action_dim
        obs_feature_dim = self.obs_feature_dim
        n_obs_steps = self.n_obs_steps

        device = self.device
        dtype = self.dtype
        local_cond = None
        global_cond = None

        if self.obs_as_global_cond:
            this_nobs = dict_apply(
                nobs,
                lambda x: x[:, :n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            if "cross_attention" in self.condition_type:
                global_cond = nobs_features.reshape(batch_size, self.n_obs_steps, -1)
            else:
                global_cond = nobs_features.reshape(batch_size, -1)
            cond_data = torch.zeros(
                size=(batch_size, horizon, action_dim),
                device=device,
                dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            this_nobs = dict_apply(
                nobs,
                lambda x: x[:, :n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(batch_size, n_obs_steps, -1)
            cond_data = torch.zeros(
                size=(batch_size, horizon, action_dim + obs_feature_dim),
                device=device,
                dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :n_obs_steps, action_dim:] = nobs_features
            cond_mask[:, :n_obs_steps, action_dim:] = True

        return cond_data, cond_mask, local_cond, global_cond

    def _latest_point_state(self, obs_dict: Dict[str, torch.Tensor], normalize: bool = True):
        obs = self.normalizer.normalize(obs_dict) if normalize else obs_dict
        point_cloud = obs["point_cloud"]
        if not self.use_pc_color:
            point_cloud = point_cloud[..., :3]
        if point_cloud.ndim == 4:
            step = min(max(0, int(self.n_obs_steps) - 1), point_cloud.shape[1] - 1)
            point_cloud = point_cloud[:, step]
        elif point_cloud.ndim != 3:
            raise ValueError(f"point_cloud must be [B,T,N,C] or [B,N,C], got {tuple(point_cloud.shape)}")

        state = obs.get("agent_pos", None)
        if state is not None and state.ndim == 3:
            step = min(max(0, int(self.n_obs_steps) - 1), state.shape[1] - 1)
            state = state[:, step]
        return point_cloud, state

    def _contact_context_inputs(self, obs_dict: Dict[str, torch.Tensor]):
        point_cloud, state = self._latest_point_state(obs_dict, normalize=False)
        previous_state = state
        raw_state = obs_dict.get("agent_pos", None)
        if raw_state is not None and raw_state.ndim == 3:
            latest_step = min(max(0, int(self.n_obs_steps) - 1), raw_state.shape[1] - 1)
            previous_step = max(0, latest_step - 1)
            previous_state = raw_state[:, previous_step]
        return point_cloud, state, previous_state

    def _compute_contact_context(self, obs_dict: Dict[str, torch.Tensor]):
        if self.rmd_contact_context_conditioner is None:
            return None
        point_cloud, state, previous_state = self._contact_context_inputs(obs_dict)
        return self.rmd_contact_context_conditioner(point_cloud, state, previous_state)

    def _compute_rmd_geo_outputs(self, obs_dict: Dict[str, torch.Tensor]):
        if self.rmd_geo_conditioner is None:
            self._last_rmd_geo_info = {}
            return None
        point_cloud, state = self._latest_point_state(obs_dict, normalize=True)
        outputs = self.rmd_geo_conditioner(point_cloud, state)
        entropy = outputs["affordance_entropy"].detach()
        confidence = (1.0 - entropy).clamp(0.0, 1.0)
        self._last_rmd_geo_info = {
            "entropy_mean": float(entropy.mean().detach().cpu()),
            "confidence_mean": float(confidence.mean().detach().cpu()),
            "anchor_norm_mean": float(outputs["affordance_anchor"].detach().norm(dim=-1).mean().cpu()),
        }
        return outputs

    def build_rmd_coarse_global_cond(self, obs_dict: Dict[str, torch.Tensor], global_cond):
        outputs = self._compute_rmd_geo_outputs(obs_dict)
        if outputs is None:
            return global_cond
        tokens = outputs["tokens"]
        if bool(getattr(self.rmd_config, "geo_detach_tokens", False)):
            tokens = tokens.detach()
        token_scale = float(getattr(self.rmd_config, "geo_token_scale", 1.0))
        tokens = tokens * token_scale
        if global_cond is None:
            return tokens
        return torch.cat([global_cond, tokens.to(global_cond.dtype)], dim=-1)

    def build_rmd_contact_context_global_cond(
            self,
            obs_dict: Dict[str, torch.Tensor],
            global_cond: Optional[torch.Tensor]):
        if self.rmd_contact_context_conditioner is None:
            return global_cond
        if global_cond is None:
            raise RuntimeError("contact-context conditioning requires a global observation condition")
        context = self._compute_contact_context(obs_dict).to(global_cond.dtype)
        delta = self.rmd_contact_context_projection(context)
        mode = str(getattr(self.rmd_config, "contact_context_injection_mode", "gated")).lower()
        adaptive_gate = None
        if mode == "gated":
            # V13 compatibility path: it starts exactly at V6.
            residual = torch.tanh(self.rmd_contact_context_gate).to(global_cond.dtype) * delta
            configured_scale = float(torch.tanh(self.rmd_contact_context_gate.detach()).cpu())
        elif mode == "fixed_normalized_residual":
            # V14a: keep the context direction learnable but make its relative
            # magnitude explicit.  This avoids a zero gate silently disabling
            # the branch and prevents context scale from perturbing the sampler.
            configured_scale = float(getattr(self.rmd_config, "contact_context_residual_scale", 0.05))
            eps = torch.finfo(delta.dtype).eps
            base_norm = global_cond.norm(dim=-1, keepdim=True).clamp_min(eps)
            delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(eps)
            residual = delta * (configured_scale * base_norm / delta_norm)
        elif mode == "adaptive_normalized_residual":
            if self.rmd_contact_context_adaptive_gate is None:
                raise RuntimeError("adaptive contact-context gate was not initialized")
            configured_scale = float(getattr(self.rmd_config, "contact_context_residual_scale", 0.05))
            adaptive_gate = configured_scale * torch.sigmoid(
                self.rmd_contact_context_adaptive_gate(context)).to(global_cond.dtype)
            eps = torch.finfo(delta.dtype).eps
            base_norm = global_cond.norm(dim=-1, keepdim=True).clamp_min(eps)
            delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(eps)
            residual = delta * (adaptive_gate * base_norm / delta_norm)
        else:
            raise ValueError(
                "unsupported contact_context_injection_mode: "
                f"{self.rmd_config.contact_context_injection_mode!r}")

        base_norm = global_cond.detach().norm(dim=-1)
        delta_norm = delta.detach().norm(dim=-1)
        residual_norm = residual.detach().norm(dim=-1)
        self._last_rmd_contact_context_info = {
            "mode": mode,
            "token_set": str(getattr(
                self.rmd_config, "contact_context_token_set", "local_and_history")),
            "configured_scale": configured_scale,
            "context_norm_mean": float(context.detach().norm(dim=-1).mean().cpu()),
            "delta_norm_mean": float(delta_norm.mean().cpu()),
            "base_cond_norm_mean": float(base_norm.mean().cpu()),
            "residual_norm_mean": float(residual_norm.mean().cpu()),
            "residual_ratio_mean": float((residual_norm / base_norm.clamp_min(1e-12)).mean().cpu()),
            "adaptive_gate_mean": (
                None if adaptive_gate is None else float(adaptive_gate.detach().mean().cpu())),
            "adaptive_gate_min": (
                None if adaptive_gate is None else float(adaptive_gate.detach().min().cpu())),
            "adaptive_gate_max": (
                None if adaptive_gate is None else float(adaptive_gate.detach().max().cpu())),
        }
        return global_cond + residual

    def _difficulty_feature_vector(self, obs_dict: Optional[Dict[str, torch.Tensor]]):
        if obs_dict is None:
            device = self.device
            features = torch.zeros(
                (1, int(getattr(self.rmd_config, "difficulty_feature_dim", 8))),
                device=device,
                dtype=self.dtype)
            info = {
                "state_delta_mean": 0.0,
                "state_delta_score_mean": 0.0,
                "state_accel_mean": 0.0,
                "state_accel_score_mean": 0.0,
                "contact_dist_mean": 0.0,
                "contact_score_mean": 0.0,
                "local_density_score_mean": 0.0,
                "point_spread_mean": 0.0,
                "hand_score_mean": 0.0,
            }
            return features, features[:, 0], info

        point_cloud, state, previous_state = self._contact_context_inputs(obs_dict)
        point_cloud = point_cloud[..., :3]
        batch_size = point_cloud.shape[0]
        device = point_cloud.device
        dtype = point_cloud.dtype
        zero = torch.zeros(batch_size, device=device, dtype=dtype)
        feature_mode = str(getattr(
            self.rmd_config,
            "difficulty_feature_formula_mode",
            "legacy_refs")).lower()

        if feature_mode in (
                "scale_free",
                "scale_free_observer",
                "observer_scale_free",
                "distribution_scale_free"):
            eps = torch.finfo(dtype).eps
            points = point_cloud[..., :3]
            centered = points - points.mean(dim=1, keepdim=True)
            point_norm = centered.norm(dim=-1)
            point_spread = point_norm.mean(dim=1).clamp_min(eps)
            if point_norm.shape[1] > 1:
                point_dispersion = point_norm.std(dim=1)
            else:
                point_dispersion = zero
            shape_complexity = (
                point_dispersion / (point_spread + point_dispersion + eps)
            ).clamp(0.0, 1.0)

            state_delta = zero
            state_delta_score = zero
            velocity_now_norm = zero
            velocity_prev_norm = zero
            state_accel = zero
            state_accel_score = zero
            if state is not None and previous_state is not None and state.shape[-1] >= 3 and previous_state.shape[-1] >= 3:
                state_delta = (
                    state[..., :3] - previous_state[..., :3]
                ).norm(dim=-1).to(device=device, dtype=dtype)
                # Scale-free motion score: displacement relative to the
                # observed scene scale, not to a fixed metric threshold.
                state_delta_score = (
                    state_delta / (state_delta + point_spread + eps)
                ).clamp(0.0, 1.0)

            raw_state = obs_dict.get("agent_pos", None)
            if raw_state is not None and raw_state.ndim == 3 and raw_state.shape[1] >= 3 and raw_state.shape[-1] >= 3:
                latest_step = min(max(0, int(self.n_obs_steps) - 1), raw_state.shape[1] - 1)
                previous_step = max(0, latest_step - 1)
                earlier_step = max(0, previous_step - 1)
                velocity_now = raw_state[:, latest_step, :3] - raw_state[:, previous_step, :3]
                velocity_prev = raw_state[:, previous_step, :3] - raw_state[:, earlier_step, :3]
                velocity_now_norm = velocity_now.norm(dim=-1).to(device=device, dtype=dtype)
                velocity_prev_norm = velocity_prev.norm(dim=-1).to(device=device, dtype=dtype)
                state_accel = (velocity_now - velocity_prev).norm(dim=-1).to(device=device, dtype=dtype)
                state_accel_score = (
                    state_accel
                    / (state_accel + velocity_now_norm + velocity_prev_norm + eps)
                ).clamp(0.0, 1.0)

            contact_dist = torch.full((batch_size,), 4.0, device=device, dtype=dtype)
            contact_score = zero
            local_density_score = zero
            contact_dist_score = zero
            dist_mean = point_spread
            if state is not None and state.shape[-1] >= 3 and points.numel() > 0:
                ee = state[..., :3].unsqueeze(1).to(points.dtype)
                dists = (points - ee).norm(dim=-1)
                contact_dist = dists.amin(dim=1)
                dist_mean = dists.mean(dim=1).clamp_min(eps)
                # Contact is measured against the current point-cloud distance
                # distribution.  No absolute distance threshold is needed.
                contact_score = torch.exp(
                    -contact_dist / dist_mean
                ).clamp(0.0, 1.0)
                local_density_score = torch.exp(
                    -dists / dist_mean.unsqueeze(1)
                ).mean(dim=1).clamp(0.0, 1.0)
                contact_dist_score = (
                    1.0 - contact_dist / (contact_dist + dist_mean + eps)
                ).clamp(0.0, 1.0)

            motion_score = torch.stack(
                [state_delta_score, state_accel_score],
                dim=-1).amax(dim=-1)
            hand_score = torch.stack(
                [motion_score, contact_score, local_density_score],
                dim=-1).amax(dim=-1).clamp(0.0, 1.0)

            features = torch.stack(
                [
                    state_delta_score,
                    state_accel_score,
                    contact_score,
                    local_density_score,
                    contact_dist_score,
                    shape_complexity,
                    motion_score,
                    hand_score,
                ],
                dim=-1).detach()

            feature_dim = int(getattr(self.rmd_config, "difficulty_feature_dim", 8))
            if features.shape[-1] < feature_dim:
                pad = torch.zeros(
                    (batch_size, feature_dim - features.shape[-1]),
                    device=device,
                    dtype=dtype)
                features = torch.cat([features, pad], dim=-1)
            elif features.shape[-1] > feature_dim:
                features = features[:, :feature_dim]

            info = {
                "feature_formula_mode": feature_mode,
                "state_delta_mean": float(state_delta.detach().mean().cpu()),
                "state_delta_score_mean": float(state_delta_score.detach().mean().cpu()),
                "state_accel_mean": float(state_accel.detach().mean().cpu()),
                "state_accel_score_mean": float(state_accel_score.detach().mean().cpu()),
                "contact_dist_mean": float(contact_dist.detach().mean().cpu()),
                "contact_score_mean": float(contact_score.detach().mean().cpu()),
                "local_density_score_mean": float(local_density_score.detach().mean().cpu()),
                "point_spread_mean": float(point_spread.detach().mean().cpu()),
                "point_dispersion_mean": float(point_dispersion.detach().mean().cpu()),
                "shape_complexity_mean": float(shape_complexity.detach().mean().cpu()),
                "distance_mean": float(dist_mean.detach().mean().cpu()),
                "hand_score_mean": float(hand_score.detach().mean().cpu()),
            }
            return features, hand_score.detach(), info

        state_delta = zero
        state_delta_score = zero
        if state is not None and previous_state is not None and state.shape[-1] >= 3 and previous_state.shape[-1] >= 3:
            state_delta = (state[..., :3] - previous_state[..., :3]).norm(dim=-1).to(device=device, dtype=dtype)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_delta_ref", 0.06)))
            state_delta_score = (state_delta / ref).clamp(0.0, 2.0)

        state_accel = zero
        state_accel_score = zero
        raw_state = obs_dict.get("agent_pos", None)
        if raw_state is not None and raw_state.ndim == 3 and raw_state.shape[1] >= 3 and raw_state.shape[-1] >= 3:
            latest_step = min(max(0, int(self.n_obs_steps) - 1), raw_state.shape[1] - 1)
            previous_step = max(0, latest_step - 1)
            earlier_step = max(0, previous_step - 1)
            velocity_now = raw_state[:, latest_step, :3] - raw_state[:, previous_step, :3]
            velocity_prev = raw_state[:, previous_step, :3] - raw_state[:, earlier_step, :3]
            state_accel = (velocity_now - velocity_prev).norm(dim=-1).to(device=device, dtype=dtype)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_accel_ref", 0.03)))
            state_accel_score = (state_accel / ref).clamp(0.0, 2.0)

        contact_dist = torch.full((batch_size,), 4.0, device=device, dtype=dtype)
        contact_score = zero
        local_density_score = zero
        if state is not None and state.shape[-1] >= 3 and point_cloud.numel() > 0:
            points = point_cloud[..., :3]
            ee = state[..., :3].unsqueeze(1).to(points.dtype)
            dists = (points - ee).norm(dim=-1)
            contact_dist = dists.amin(dim=1)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_contact_ref", 0.08)))
            contact_score = torch.exp(-(contact_dist / ref).clamp(0.0, 8.0))
            local_density_score = torch.exp(-(dists / ref).clamp(0.0, 8.0)).mean(dim=1)

        centered = point_cloud - point_cloud.mean(dim=1, keepdim=True)
        point_spread = centered.norm(dim=-1).mean(dim=1)
        spread_score = (point_spread / 0.25).clamp(0.0, 2.0)
        contact_ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_contact_ref", 0.08)))
        contact_dist_score = (1.0 - (contact_dist / (4.0 * contact_ref)).clamp(0.0, 1.0))
        hand_score = torch.stack(
            [state_delta_score / 2.0, state_accel_score / 2.0, contact_score],
            dim=-1).amax(dim=-1).clamp(0.0, 1.0)

        features = torch.stack(
            [
                (state_delta_score / 2.0).clamp(0.0, 1.0),
                (state_accel_score / 2.0).clamp(0.0, 1.0),
                contact_score.clamp(0.0, 1.0),
                local_density_score.clamp(0.0, 1.0),
                contact_dist_score.clamp(0.0, 1.0),
                (spread_score / 2.0).clamp(0.0, 1.0),
                (state_delta / max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_delta_ref", 0.06)))).clamp(0.0, 1.0),
                (state_accel / max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_accel_ref", 0.03)))).clamp(0.0, 1.0),
            ],
            dim=-1).detach()

        feature_dim = int(getattr(self.rmd_config, "difficulty_feature_dim", 8))
        if features.shape[-1] < feature_dim:
            pad = torch.zeros(
                (batch_size, feature_dim - features.shape[-1]),
                device=device,
                dtype=dtype)
            features = torch.cat([features, pad], dim=-1)
        elif features.shape[-1] > feature_dim:
            features = features[:, :feature_dim]

        info = {
            "state_delta_mean": float(state_delta.detach().mean().cpu()),
            "state_delta_score_mean": float(state_delta_score.detach().mean().cpu()),
            "state_accel_mean": float(state_accel.detach().mean().cpu()),
            "state_accel_score_mean": float(state_accel_score.detach().mean().cpu()),
            "contact_dist_mean": float(contact_dist.detach().mean().cpu()),
            "contact_score_mean": float(contact_score.detach().mean().cpu()),
            "local_density_score_mean": float(local_density_score.detach().mean().cpu()),
            "point_spread_mean": float(point_spread.detach().mean().cpu()),
            "hand_score_mean": float(hand_score.detach().mean().cpu()),
        }
        return features, hand_score.detach(), info

    def _compute_difficulty_allocation(self, obs_dict: Optional[Dict[str, torch.Tensor]]):
        features, hand_score, info = self._difficulty_feature_vector(obs_dict)
        self._last_rmd_difficulty_hand_score_tensor = hand_score
        observer_score = features.detach().float().square().mean(dim=-1).sqrt().clamp(0.0, 1.0)
        if self.rmd_difficulty_allocator is None:
            score = hand_score
            boundary_delta = torch.zeros_like(score)
            rejection_delta = torch.zeros_like(score)
            mode = "hand_proxy"
        else:
            out = self.rmd_difficulty_allocator(features.to(
                device=next(self.rmd_difficulty_allocator.parameters()).device,
                dtype=next(self.rmd_difficulty_allocator.parameters()).dtype))
            score = torch.sigmoid(out[:, 0])
            boundary_delta = torch.tanh(out[:, 1]) * float(
                getattr(self.rmd_config, "difficulty_boundary_delta_scale", 0.35))
            rejection_delta = torch.sigmoid(out[:, 2]) * float(
                getattr(self.rmd_config, "difficulty_rejection_delta_scale", 0.25))
            mode = "learned_allocator"

        self._last_rmd_difficulty_score_tensor = score
        self._last_rmd_difficulty_info = {
            "mode": mode,
            "score_mean": float(score.detach().mean().cpu()),
            "score_min": float(score.detach().min().cpu()),
            "score_max": float(score.detach().max().cpu()),
            "observer_score_mean": float(observer_score.detach().mean().cpu()),
            "observer_score_min": float(observer_score.detach().min().cpu()),
            "observer_score_max": float(observer_score.detach().max().cpu()),
            "hand_score_mean": float(hand_score.detach().mean().cpu()),
            "boundary_delta_mean": float(boundary_delta.detach().mean().cpu()),
            "rejection_delta_mean": float(rejection_delta.detach().mean().cpu()),
            **info,
        }
        return score, boundary_delta, rejection_delta, self._last_rmd_difficulty_info

    def _boundary_from_unit_difficulty(
            self,
            difficulty: float,
            min_boundary: Optional[float] = None,
            max_boundary: Optional[float] = None) -> float:
        """Map an observer difficulty in [0, 1] to a logSNR handoff.

        The formula has no learned boundary head and no empirical cut point:
        easy observations (difficulty near 0) keep more coarse denoising by
        moving the handoff toward the upper allowed logSNR, while difficult
        observations enter fine denoising earlier by moving toward the lower
        allowed logSNR.  The only constants are the safety interval already
        used to keep the handoff inside the scheduler's useful range.
        """
        difficulty = max(0.0, min(1.0, float(difficulty)))
        if min_boundary is None:
            min_boundary = float(getattr(self.rmd_config, "dynamic_boundary_min", 0.5))
        if max_boundary is None:
            max_boundary = float(getattr(self.rmd_config, "dynamic_boundary_max", 2.5))
        if max_boundary < min_boundary:
            min_boundary, max_boundary = max_boundary, min_boundary
        return min_boundary + (1.0 - difficulty) * (max_boundary - min_boundary)

    def _dynamic_logsnr_schedule_interval(self):
        """Return the current candidate schedule's logSNR interval.

        V20 uses this interval as the boundary formula's range, so the handoff
        range is derived from the diffusion schedule rather than from manually
        chosen logSNR cut points.
        """
        scheduler = self.noise_scheduler
        candidate_steps = int(getattr(self.rmd_config, "candidate_steps", 0) or 0)
        if candidate_steps <= 0:
            candidate_steps = (
                int(getattr(self.rmd_config, "low_steps", 2))
                + int(getattr(self.rmd_config, "high_steps", 2)))
        if bool(getattr(self.rmd_config, "self_stopping_enabled", False)):
            candidate_steps = max(
                candidate_steps,
                int(getattr(self.rmd_config, "self_stopping_max_steps", 5)))
        candidate_steps = max(2, candidate_steps)

        old_timesteps = getattr(scheduler, "timesteps", None)
        values = None
        try:
            scheduler.set_timesteps(candidate_steps)
            timesteps = scheduler.timesteps.to(device=self.device).long()
            values = logsnr_from_scheduler(
                scheduler,
                timesteps).to(device=self.device, dtype=self.dtype).detach()
            min_boundary = float(values.min().cpu())
            max_boundary = float(values.max().cpu())
        finally:
            if old_timesteps is not None:
                scheduler.timesteps = old_timesteps

        if not math.isfinite(min_boundary) or not math.isfinite(max_boundary):
            min_boundary = float(getattr(self.rmd_config, "dynamic_boundary_min", 0.5))
            max_boundary = float(getattr(self.rmd_config, "dynamic_boundary_max", 2.5))
        if max_boundary < min_boundary:
            min_boundary, max_boundary = max_boundary, min_boundary
        return min_boundary, max_boundary, candidate_steps

    def _dynamic_logsnr_schedule_quantile_interval(self):
        """Return a schedule-derived handoff interval with coarse/fine guards.

        V20 used the full candidate logSNR range.  On a five-step DDIM schedule
        that made large observer scores leave only the final step for fine
        denoising.  V21 instead derives the allowable interval from the desired
        minimum number of coarse and fine candidates.  This keeps the boundary
        adaptive while preventing a degenerate 4+1 split unless the schedule
        itself has too few candidates.
        """
        scheduler = self.noise_scheduler
        candidate_steps = int(getattr(self.rmd_config, "candidate_steps", 0) or 0)
        if candidate_steps <= 0:
            candidate_steps = (
                int(getattr(self.rmd_config, "low_steps", 2))
                + int(getattr(self.rmd_config, "high_steps", 2)))
        if bool(getattr(self.rmd_config, "self_stopping_enabled", False)):
            candidate_steps = max(
                candidate_steps,
                int(getattr(self.rmd_config, "self_stopping_max_steps", 5)))
        candidate_steps = max(2, candidate_steps)

        old_timesteps = getattr(scheduler, "timesteps", None)
        try:
            scheduler.set_timesteps(candidate_steps)
            timesteps = scheduler.timesteps.to(device=self.device).long()
            values = logsnr_from_scheduler(
                scheduler,
                timesteps).to(device=self.device, dtype=torch.float32).detach()
            values, _ = torch.sort(values)
            n = int(values.numel())
            if n < 2:
                raise ValueError("schedule must contain at least two logSNR values")

            min_coarse = max(
                1,
                int(getattr(self.rmd_config, "dynamic_budget_min_coarse_steps", 1)))
            min_fine = max(
                1,
                int(getattr(self.rmd_config, "dynamic_budget_min_fine_steps", 1)),
                int(getattr(self.rmd_config, "self_stopping_min_fine_steps", 1)))
            if min_coarse + min_fine > n:
                min_coarse = 1
                min_fine = 1 if n > 1 else 0

            max_coarse = max(min_coarse, n - min_fine)
            max_coarse = min(max_coarse, n - 1)
            min_coarse = min(min_coarse, max_coarse)
            denom = max(1, n - 1)
            q_min = (float(min_coarse) - 0.5) / float(denom)
            q_max = (float(max_coarse) - 0.5) / float(denom)
            q_min = max(0.0, min(1.0, q_min))
            q_max = max(q_min, min(1.0, q_max))

            def interp(q: float) -> float:
                pos = max(0.0, min(1.0, q)) * float(n - 1)
                left = int(math.floor(pos))
                right = min(n - 1, left + 1)
                weight = pos - float(left)
                value = values[left] * (1.0 - weight) + values[right] * weight
                return float(value.detach().cpu())

            min_boundary = interp(q_min)
            max_boundary = interp(q_max)
        finally:
            if old_timesteps is not None:
                scheduler.timesteps = old_timesteps

        if not math.isfinite(min_boundary) or not math.isfinite(max_boundary):
            min_boundary = float(getattr(self.rmd_config, "dynamic_boundary_min", 0.5))
            max_boundary = float(getattr(self.rmd_config, "dynamic_boundary_max", 2.5))
            q_min = 0.0
            q_max = 1.0
            min_coarse = 1
            min_fine = 1
            max_coarse = max(1, candidate_steps - 1)
        if max_boundary < min_boundary:
            min_boundary, max_boundary = max_boundary, min_boundary
        return {
            "min_boundary": min_boundary,
            "max_boundary": max_boundary,
            "sorted_logsnr": (
                [float(x) for x in values.detach().cpu().tolist()]
                if values is not None else []),
            "candidate_steps": candidate_steps,
            "q_min": q_min,
            "q_max": q_max,
            "min_coarse": min_coarse,
            "min_fine": min_fine,
            "max_coarse": max_coarse,
        }

    def _dynamic_logsnr_candidate_values(self):
        """Return candidate logSNR values in denoising order.

        V23 uses these values as the coordinate system for its first gate.  The
        gate chooses a *split index* on this schedule, then converts the index
        back to a boundary halfway between adjacent logSNR values.  That keeps
        the method in the logSNR domain while avoiding the V21/V22 failure mode
        where a scalar observer score was mapped through a badly calibrated
        continuous threshold.
        """
        scheduler = self.noise_scheduler
        candidate_steps = int(getattr(self.rmd_config, "candidate_steps", 0) or 0)
        if candidate_steps <= 0:
            candidate_steps = (
                int(getattr(self.rmd_config, "low_steps", 2))
                + int(getattr(self.rmd_config, "high_steps", 2)))
        if bool(getattr(self.rmd_config, "self_stopping_enabled", False)):
            candidate_steps = max(
                candidate_steps,
                int(getattr(self.rmd_config, "self_stopping_max_steps", 4)))
        candidate_steps = max(2, candidate_steps)

        old_timesteps = getattr(scheduler, "timesteps", None)
        try:
            scheduler.set_timesteps(candidate_steps)
            timesteps = scheduler.timesteps.to(device=self.device).long()
            values = logsnr_from_scheduler(
                scheduler,
                timesteps).to(device=self.device, dtype=torch.float32).detach()
        finally:
            if old_timesteps is not None:
                scheduler.timesteps = old_timesteps

        return values, candidate_steps

    @staticmethod
    def _unit_clip(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def _calibrated_unit(self, value: float, low: float, high: float) -> float:
        return self._unit_clip((float(value) - low) / max(1e-6, high - low))

    def _v24_gate1_features(self, obs_dict: Optional[Dict[str, torch.Tensor]]):
        _, _, _, diff_info = self._compute_difficulty_allocation(obs_dict)
        state_delta = self._unit_clip(float(diff_info.get("state_delta_score_mean", 0.0)) / 2.0)
        state_accel = self._unit_clip(float(diff_info.get("state_accel_score_mean", 0.0)) / 2.0)
        contact = self._unit_clip(float(diff_info.get("contact_score_mean", 0.0)))
        density = self._unit_clip(float(diff_info.get("local_density_score_mean", 0.0)))
        observer = self._unit_clip(float(diff_info.get("observer_score_mean", 0.0)))
        learned = self._unit_clip(float(diff_info.get("score_mean", observer)))
        hand = self._unit_clip(float(diff_info.get("hand_score_mean", 0.0)))
        spread = self._unit_clip(float(diff_info.get("point_spread_mean", 0.0)) / 0.25)

        motion_need = self._unit_clip(max(state_delta, state_accel, 0.5 * hand))
        contact_need = self._unit_clip(max(contact, density))
        observer_need = self._unit_clip(max(observer, learned, hand))
        global_need = self._unit_clip(
            0.55 * motion_need
            + 0.25 * spread
            + 0.20 * (1.0 - contact_need))

        # These ranges are the V23 ep200 5%-95% rollout band.  The online
        # observer lives in a very narrow interval; without this calibration all
        # handoff formulas collapse to one split before training has any chance
        # to reveal which rule is useful.
        features = {
            "global": self._calibrated_unit(global_need, 0.41478, 0.48506),
            "contact": self._calibrated_unit(contact_need, 0.40512, 0.46728),
            "motion": self._calibrated_unit(motion_need, 0.20256, 0.23364),
            "difficulty": self._calibrated_unit(learned, 0.153078, 0.994552),
        }
        features["relative_update"] = self._unit_clip(
            0.60 * features["difficulty"] + 0.40 * features["motion"])
        raw = {
            "diff_info": diff_info,
            "state_delta": state_delta,
            "state_accel": state_accel,
            "contact": contact,
            "density": density,
            "observer": observer,
            "learned": learned,
            "hand": hand,
            "spread": spread,
            "motion_need": motion_need,
            "contact_need": contact_need,
            "observer_need": observer_need,
            "global_need": global_need,
        }
        return features, raw

    def _v24_formula_choice(self, features: Dict[str, float], formula: str):
        contact = features["contact"]
        difficulty = features["difficulty"]
        relative_update = features["relative_update"]
        global_need = features["global"]
        motion = features["motion"]
        formula = formula.lower()

        if formula == "ratio_calibrated":
            fine = 0.60 * contact + 0.25 * difficulty + 0.15 * relative_update
            coarse = 0.55 * global_need + 0.25 * motion + 0.20 * (1.0 - contact)
            ratio = 1.0 / (1.0 + math.exp(-8.0 * (coarse - fine)))
            chosen = int(max(1, min(3, 1 + round(2.0 * ratio))))
            utilities = {
                k: -abs(float(k - 1) / 2.0 - ratio)
                for k in (1, 2, 3)
            }
            return chosen, coarse, fine, utilities, ratio

        if formula == "marginal_slope":
            fine = 0.65 * contact + 0.20 * difficulty + 0.15 * relative_update
            coarse = 0.50 * global_need + 0.30 * motion + 0.20 * (1.0 - contact)
            chosen = 3
            utilities = {}
            for k in (1, 2):
                next_coarse_gain = coarse * math.exp(-float(k) / (0.55 + 1.2 * max(coarse, 1.0e-6)))
                first_fine_gain = fine * math.exp(-float(4 - k - 1) / (0.55 + 1.2 * max(fine, 1.0e-6)))
                utilities[k] = first_fine_gain - next_coarse_gain
                if next_coarse_gain <= first_fine_gain:
                    chosen = k
                    break
            utilities[3] = fine - coarse * math.exp(-3.0 / (0.55 + 1.2 * max(coarse, 1.0e-6)))
            return chosen, coarse, fine, utilities, utilities.get(chosen, 0.0)

        if formula == "opportunity_cost":
            fine = 0.65 * contact + 0.20 * difficulty + 0.15 * relative_update
            coarse = 0.50 * global_need + 0.30 * motion + 0.20 * (1.0 - contact)
            target_ratio = coarse / max(1.0e-9, coarse + fine)
            utilities = {}
            for k in (1, 2, 3):
                m = 4 - k
                coarse_gain = coarse * (1.0 - math.exp(-float(k) / (0.6 + 1.6 * max(coarse, 1.0e-6))))
                fine_gain = fine * (1.0 - math.exp(-float(m) / (0.6 + 1.6 * max(fine, 1.0e-6))))
                utilities[k] = coarse_gain + fine_gain - 0.9 * abs(float(k) / 4.0 - target_ratio)
            chosen = max(utilities, key=utilities.get)
            return chosen, coarse, fine, utilities, utilities[chosen]

        if formula == "quantile_soft":
            fine = 0.50 * contact + 0.35 * difficulty + 0.15 * relative_update
            coarse = 0.55 * global_need + 0.25 * motion + 0.20 * (1.0 - contact)
            ratio = coarse / max(1.0e-9, coarse + fine)
            soft = 1.0 / (1.0 + math.exp(-(ratio - 0.6356603522) / (0.35 * 0.1511577971 + 1.0e-9)))
            chosen = int(max(1, min(3, 1 + round(2.0 * soft))))
            utilities = {
                k: -abs(float(k - 1) / 2.0 - soft)
                for k in (1, 2, 3)
            }
            return chosen, coarse, fine, utilities, soft

        raise ValueError(f"Unknown V24 dynamic boundary formula: {formula}")

    def _v25_formula_choice(self, features: Dict[str, float], formula: str):
        contact = features["contact"]
        difficulty = features["difficulty"]
        relative_update = features["relative_update"]
        global_need = features["global"]
        motion = features["motion"]
        formula = formula.lower()

        if formula == "risk_protected_quantile":
            # V18 showed that the manually tuned low threshold was useful, but
            # directly shifting the old 3-5 NFE bins to 2-4 would over-compress
            # many tasks.  This rule gives 2-step budgets only to observations
            # that are both easy to compress and low-risk under contact/motion.
            compress = self._unit_clip(
                0.40 * (1.0 - difficulty)
                + 0.25 * (1.0 - motion)
                + 0.20 * (1.0 - contact)
                + 0.15 * (1.0 - global_need))
            risk = self._unit_clip(0.45 * contact + 0.30 * motion + 0.25 * difficulty)
            safe_compress = self._unit_clip(compress * (1.0 - 0.75 * risk))
            phase = self._unit_clip((1.0 - safe_compress) ** 0.85)
            chosen = int(max(1, min(3, 1 + round(2.0 * phase))))
            utilities = {k: -abs(float(k - 1) / 2.0 - phase) for k in (1, 2, 3)}
            coarse = phase
            fine = risk
            return chosen, coarse, fine, utilities, safe_compress

        if formula == "sampling_sensitivity":
            # Prefer more coarse denoising when the observation proxy says the
            # first coarse samples are sensitive to state/action changes.  This
            # is deliberately smoother than V23 marginal utility, which tended
            # to pay runtime cost without changing the final NFE.
            sensitivity = self._unit_clip(
                0.40 * relative_update
                + 0.25 * motion
                + 0.20 * contact
                + 0.15 * difficulty)
            phase = self._unit_clip(sensitivity ** 0.80)
            chosen = int(max(1, min(3, 1 + round(2.0 * phase))))
            utilities = {k: -abs(float(k - 1) / 2.0 - phase) for k in (1, 2, 3)}
            coarse = sensitivity
            fine = self._unit_clip(0.55 * contact + 0.30 * difficulty + 0.15 * motion)
            return chosen, coarse, fine, utilities, sensitivity

        if formula == "logsnr_noise_floor":
            # LogSNR handoff should be late only when the denoising trajectory
            # is still noise-floor dominated.  The score mixes the learned
            # difficulty observer with motion/contact evidence, then uses a
            # sub-linear map so medium-difficulty tasks are not all collapsed to
            # the same handoff.
            noise_floor = self._unit_clip(
                0.45 * difficulty
                + 0.25 * relative_update
                + 0.20 * motion
                + 0.10 * contact)
            phase = self._unit_clip(noise_floor ** 0.70)
            chosen = int(max(1, min(3, 1 + round(2.0 * phase))))
            utilities = {k: -abs(float(k - 1) / 2.0 - phase) for k in (1, 2, 3)}
            coarse = noise_floor
            fine = self._unit_clip(0.50 * contact + 0.35 * difficulty + 0.15 * relative_update)
            return chosen, coarse, fine, utilities, noise_floor

        if formula == "v18_safe":
            # Preserve the spirit of the V18 threshold-tuned result under the
            # new 2-4 NFE setting: default to the old successful middle budget,
            # use 2 only for very compressible low-risk observations, and use 4
            # when contact/motion/difficulty jointly demand protection.
            need = self._unit_clip(0.50 * difficulty + 0.25 * motion + 0.25 * contact)
            easy_credit = self._unit_clip(
                (1.0 - difficulty) * (1.0 - contact) * (1.0 - motion))
            phase = self._unit_clip(0.50 + 0.65 * need - 0.55 * easy_credit)
            chosen = int(max(1, min(3, 1 + round(2.0 * phase))))
            utilities = {k: -abs(float(k - 1) / 2.0 - phase) for k in (1, 2, 3)}
            coarse = phase
            fine = self._unit_clip(0.55 * contact + 0.30 * difficulty + 0.15 * relative_update)
            return chosen, coarse, fine, utilities, need

        raise ValueError(f"Unknown V25 dynamic boundary formula: {formula}")

    def _dynamic_boundary_v24_formula(
            self,
            obs_dict: Optional[Dict[str, torch.Tensor]],
            formula: str):
        features, raw = self._v24_gate1_features(obs_dict)
        logsnr_values, candidate_steps = self._dynamic_logsnr_candidate_values()
        values = [float(x) for x in logsnr_values.detach().cpu().tolist()]
        if len(values) < 2:
            boundary = float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
            return boundary, {
                "mode": f"v24_{formula}_boundary",
                "boundary": boundary,
                "boundary_formula_candidate_steps": float(candidate_steps),
            }

        chosen_coarse, coarse_need, fine_need, utilities, chosen_score = self._v24_formula_choice(features, formula)
        chosen_coarse = max(1, min(len(values) - 1, int(chosen_coarse)))
        left = values[chosen_coarse - 1]
        right = values[chosen_coarse]
        boundary = 0.5 * (left + right)
        v_min = min(values)
        v_max = max(values)
        diff_info = raw["diff_info"]
        info = {
            "mode": f"v24_{formula}_boundary",
            "difficulty_score_mean": float(raw["learned"]),
            "observer_score_mean": float(raw["observer"]),
            "difficulty_hand_score_mean": float(raw["hand"]),
            "difficulty_boundary_delta_mean": float(diff_info.get("boundary_delta_mean", 0.0)),
            "boundary_source_score_mean": float(fine_need),
            "boundary_raw_source_score_mean": float(raw["observer_need"]),
            "difficulty_feature_formula_mode": str(diff_info.get("feature_formula_mode", "legacy_refs")),
            "boundary_formula_candidate_steps": float(candidate_steps),
            "boundary_formula_source": f"v24_{formula}_calibrated_v23_rollout_band",
            "boundary_formula_min": float(v_min),
            "boundary_formula_max": float(v_max),
            "state_delta_mean": float(diff_info.get("state_delta_mean", 0.0)),
            "state_delta_score_mean": float(diff_info.get("state_delta_score_mean", 0.0)),
            "state_accel_mean": float(diff_info.get("state_accel_mean", 0.0)),
            "state_accel_score_mean": float(diff_info.get("state_accel_score_mean", 0.0)),
            "contact_dist_mean": float(diff_info.get("contact_dist_mean", 0.0)),
            "contact_score_mean": float(diff_info.get("contact_score_mean", 0.0)),
            "local_density_score_mean": float(diff_info.get("local_density_score_mean", 0.0)),
            "point_spread_mean": float(diff_info.get("point_spread_mean", 0.0)),
            "v23_gate1_motion_need": float(features["motion"]),
            "v23_gate1_contact_need": float(features["contact"]),
            "v23_gate1_global_need": float(features["global"]),
            "v23_gate1_coarse_need": float(coarse_need),
            "v23_gate1_fine_need": float(fine_need),
            "v23_gate1_chosen_coarse_steps": float(chosen_coarse),
            "v23_gate1_chosen_fine_candidates": float(len(values) - chosen_coarse),
            "v23_gate1_chosen_utility": float(chosen_score),
            "v23_gate1_chosen_coarse_gain": float(coarse_need),
            "v23_gate1_chosen_fine_gain": float(fine_need),
            "v23_gate1_handoff_risk": 0.0,
            "v23_gate1_chosen_coarse_coverage": float(chosen_coarse) / float(max(1, len(values) - 1)),
            "v23_gate1_chosen_fine_coverage": float(len(values) - chosen_coarse) / float(max(1, len(values) - 1)),
            "v23_gate1_chosen_coarse_phase_fit": 0.0,
            "v23_gate1_chosen_fine_phase_fit": 0.0,
            "v23_gate1_chosen_under_refine_risk": 0.0,
            "v24_gate1_formula": formula,
            "v24_gate1_global_raw": float(raw["global_need"]),
            "v24_gate1_contact_raw": float(raw["contact_need"]),
            "v24_gate1_motion_raw": float(raw["motion_need"]),
            "v24_gate1_difficulty_calibrated": float(features["difficulty"]),
            "v24_gate1_relative_update_proxy": float(features["relative_update"]),
        }
        for k in (1, 2, 3):
            info[f"v23_gate1_utility_k{k}"] = float(utilities.get(k, 0.0))
        return float(boundary), info

    def _dynamic_boundary_v25_formula(
            self,
            obs_dict: Optional[Dict[str, torch.Tensor]],
            formula: str):
        features, raw = self._v24_gate1_features(obs_dict)
        logsnr_values, candidate_steps = self._dynamic_logsnr_candidate_values()
        values = [float(x) for x in logsnr_values.detach().cpu().tolist()]
        if len(values) < 2:
            boundary = float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
            return boundary, {
                "mode": f"v25_{formula}_boundary",
                "boundary": boundary,
                "boundary_formula_candidate_steps": float(candidate_steps),
            }

        chosen_coarse, coarse_need, fine_need, utilities, chosen_score = self._v25_formula_choice(features, formula)
        chosen_coarse = max(1, min(len(values) - 1, int(chosen_coarse)))
        left = values[chosen_coarse - 1]
        right = values[chosen_coarse]
        boundary = 0.5 * (left + right)
        v_min = min(values)
        v_max = max(values)
        diff_info = raw["diff_info"]
        info = {
            "mode": f"v25_{formula}_boundary",
            "difficulty_score_mean": float(raw["learned"]),
            "observer_score_mean": float(raw["observer"]),
            "difficulty_hand_score_mean": float(raw["hand"]),
            "difficulty_boundary_delta_mean": float(diff_info.get("boundary_delta_mean", 0.0)),
            "boundary_source_score_mean": float(fine_need),
            "boundary_raw_source_score_mean": float(raw["observer_need"]),
            "difficulty_feature_formula_mode": str(diff_info.get("feature_formula_mode", "legacy_refs")),
            "boundary_formula_candidate_steps": float(candidate_steps),
            "boundary_formula_source": f"v25_{formula}_2to4_safe_logsnr_handoff",
            "boundary_formula_min": float(v_min),
            "boundary_formula_max": float(v_max),
            "state_delta_mean": float(diff_info.get("state_delta_mean", 0.0)),
            "state_delta_score_mean": float(diff_info.get("state_delta_score_mean", 0.0)),
            "state_accel_mean": float(diff_info.get("state_accel_mean", 0.0)),
            "state_accel_score_mean": float(diff_info.get("state_accel_score_mean", 0.0)),
            "contact_dist_mean": float(diff_info.get("contact_dist_mean", 0.0)),
            "contact_score_mean": float(diff_info.get("contact_score_mean", 0.0)),
            "local_density_score_mean": float(diff_info.get("local_density_score_mean", 0.0)),
            "point_spread_mean": float(diff_info.get("point_spread_mean", 0.0)),
            "v25_gate1_formula": formula,
            "v25_gate1_global_raw": float(raw["global_need"]),
            "v25_gate1_contact_raw": float(raw["contact_need"]),
            "v25_gate1_motion_raw": float(raw["motion_need"]),
            "v25_gate1_difficulty_calibrated": float(features["difficulty"]),
            "v25_gate1_relative_update_proxy": float(features["relative_update"]),
            "v25_gate1_coarse_need": float(coarse_need),
            "v25_gate1_fine_need": float(fine_need),
            "v25_gate1_chosen_coarse_steps": float(chosen_coarse),
            "v25_gate1_chosen_fine_candidates": float(len(values) - chosen_coarse),
            "v25_gate1_chosen_utility": float(chosen_score),
            "v25_gate1_chosen_coarse_coverage": float(chosen_coarse) / float(max(1, len(values) - 1)),
            "v25_gate1_chosen_fine_coverage": float(len(values) - chosen_coarse) / float(max(1, len(values) - 1)),
            # Keep the legacy names populated so existing diagnostic reducers
            # can compare V25 against V23/V24 without schema branching.
            "v23_gate1_motion_need": float(features["motion"]),
            "v23_gate1_contact_need": float(features["contact"]),
            "v23_gate1_global_need": float(features["global"]),
            "v23_gate1_coarse_need": float(coarse_need),
            "v23_gate1_fine_need": float(fine_need),
            "v23_gate1_chosen_coarse_steps": float(chosen_coarse),
            "v23_gate1_chosen_fine_candidates": float(len(values) - chosen_coarse),
            "v23_gate1_chosen_utility": float(chosen_score),
            "v23_gate1_chosen_coarse_gain": float(coarse_need),
            "v23_gate1_chosen_fine_gain": float(fine_need),
            "v23_gate1_handoff_risk": 0.0,
            "v24_gate1_formula": formula,
            "v24_gate1_global_raw": float(raw["global_need"]),
            "v24_gate1_contact_raw": float(raw["contact_need"]),
            "v24_gate1_motion_raw": float(raw["motion_need"]),
            "v24_gate1_difficulty_calibrated": float(features["difficulty"]),
            "v24_gate1_relative_update_proxy": float(features["relative_update"]),
        }
        for k in (1, 2, 3):
            info[f"v23_gate1_utility_k{k}"] = float(utilities.get(k, 0.0))
            info[f"v25_gate1_utility_k{k}"] = float(utilities.get(k, 0.0))
        return float(boundary), info

    def _dynamic_boundary_v23_marginal_utility(
            self,
            obs_dict: Optional[Dict[str, torch.Tensor]]):
        _, _, _, diff_info = self._compute_difficulty_allocation(obs_dict)
        logsnr_values, candidate_steps = self._dynamic_logsnr_candidate_values()
        values = [float(x) for x in logsnr_values.detach().cpu().tolist()]
        if len(values) < 2:
            boundary = float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
            return boundary, {
                "mode": "v23_marginal_utility_boundary",
                "boundary": boundary,
                "boundary_formula_candidate_steps": float(candidate_steps),
            }

        state_delta = self._unit_clip(float(diff_info.get("state_delta_score_mean", 0.0)) / 2.0)
        state_accel = self._unit_clip(float(diff_info.get("state_accel_score_mean", 0.0)) / 2.0)
        contact = self._unit_clip(float(diff_info.get("contact_score_mean", 0.0)))
        density = self._unit_clip(float(diff_info.get("local_density_score_mean", 0.0)))
        observer = self._unit_clip(float(diff_info.get("observer_score_mean", 0.0)))
        learned = self._unit_clip(float(diff_info.get("score_mean", observer)))
        hand = self._unit_clip(float(diff_info.get("hand_score_mean", 0.0)))
        spread = self._unit_clip(float(diff_info.get("point_spread_mean", 0.0)) / 0.25)

        motion_need = self._unit_clip(max(state_delta, state_accel, 0.5 * hand))
        contact_need = self._unit_clip(max(contact, density))
        observer_need = self._unit_clip(max(observer, learned, hand))

        # Coarse should stay active when the observation still needs global
        # low-frequency organization.  Fine should receive budget when local
        # contact or high-frequency correction pressure dominates.  These are
        # not stop thresholds; they are dimensionless utility weights used to
        # compare candidate logSNR split points.
        global_need = self._unit_clip(
            0.55 * motion_need
            + 0.25 * spread
            + 0.20 * (1.0 - contact_need))
        fine_need_raw = self._unit_clip(
            0.60 * contact_need
            + 0.25 * observer_need
            + 0.15 * motion_need)
        coarse_need_raw = self._unit_clip(
            0.60 * global_need
            + 0.25 * observer_need
            + 0.15 * (1.0 - fine_need_raw))
        norm = max(1e-6, coarse_need_raw + fine_need_raw)
        coarse_need = coarse_need_raw / norm
        fine_need = fine_need_raw / norm

        v_min = min(values)
        v_max = max(values)
        denom = max(1e-6, v_max - v_min)
        q_values = [self._unit_clip((v - v_min) / denom) for v in values]

        utilities = []
        for coarse_count in range(1, len(values)):
            fine_count = len(values) - coarse_count
            coarse_q = q_values[:coarse_count]
            fine_q = q_values[coarse_count:]

            # V22 collapsed to 3+1 partly because adding another coarse node
            # always added another positive term.  V23 treats each phase as a
            # saturating coverage process: an easy/global-low task can be
            # covered by one coarse step, while a high-motion/global task needs
            # more coarse coverage.  The logSNR phase fit keeps coarse utility
            # near the noisy/low-logSNR region and fine utility near the cleaner
            # high-logSNR region without imposing a hand-written split.
            coarse_denom = max(1e-6, 0.55 + 2.20 * coarse_need)
            fine_denom = max(1e-6, 0.55 + 2.20 * fine_need)
            coarse_coverage = 1.0 - math.exp(-float(coarse_count) / coarse_denom)
            fine_coverage = 1.0 - math.exp(-float(fine_count) / fine_denom)
            coarse_phase_fit = (
                sum((1.0 - q) ** 0.75 for q in coarse_q)
                / max(1, len(coarse_q)))
            fine_phase_fit = (
                sum(q ** 0.75 for q in fine_q)
                / max(1, len(fine_q)))
            coarse_gain = (
                coarse_need
                * coarse_coverage
                * (0.65 + 0.35 * coarse_phase_fit))
            fine_gain = (
                fine_need
                * fine_coverage
                * (0.65 + 0.35 * fine_phase_fit))

            handoff_risk = (
                fine_need
                * coarse_need
                * (1.0 - coarse_coverage)
                * (0.25 + 0.75 * (1.0 - fine_phase_fit)))
            under_refine_risk = (
                fine_need
                * (1.0 - fine_coverage)
                * (0.15 + 0.35 * contact_need))
            utility = (
                coarse_gain
                + fine_gain
                - 0.25 * handoff_risk
                - 0.15 * under_refine_risk)
            utilities.append((
                coarse_count,
                utility,
                coarse_gain,
                fine_gain,
                handoff_risk,
                coarse_coverage,
                fine_coverage,
                coarse_phase_fit,
                fine_phase_fit,
                under_refine_risk,
            ))

        chosen = max(utilities, key=lambda item: item[1])
        chosen_coarse = int(chosen[0])
        left = values[chosen_coarse - 1]
        right = values[chosen_coarse]
        boundary = 0.5 * (left + right)

        info = {
            "mode": "v23_marginal_utility_boundary",
            "difficulty_score_mean": learned,
            "observer_score_mean": observer,
            "difficulty_hand_score_mean": hand,
            "difficulty_boundary_delta_mean": float(diff_info.get("boundary_delta_mean", 0.0)),
            "boundary_source_score_mean": fine_need,
            "boundary_raw_source_score_mean": observer_need,
            "difficulty_feature_formula_mode": str(diff_info.get("feature_formula_mode", "legacy_refs")),
            "boundary_formula_candidate_steps": float(candidate_steps),
            "boundary_formula_source": "schedule_logsnr_marginal_utility",
            "boundary_formula_min": float(v_min),
            "boundary_formula_max": float(v_max),
            "state_delta_mean": float(diff_info.get("state_delta_mean", 0.0)),
            "state_delta_score_mean": float(diff_info.get("state_delta_score_mean", 0.0)),
            "state_accel_mean": float(diff_info.get("state_accel_mean", 0.0)),
            "state_accel_score_mean": float(diff_info.get("state_accel_score_mean", 0.0)),
            "contact_dist_mean": float(diff_info.get("contact_dist_mean", 0.0)),
            "contact_score_mean": float(diff_info.get("contact_score_mean", 0.0)),
            "local_density_score_mean": float(diff_info.get("local_density_score_mean", 0.0)),
            "point_spread_mean": float(diff_info.get("point_spread_mean", 0.0)),
            "v23_gate1_motion_need": float(motion_need),
            "v23_gate1_contact_need": float(contact_need),
            "v23_gate1_global_need": float(global_need),
            "v23_gate1_coarse_need": float(coarse_need),
            "v23_gate1_fine_need": float(fine_need),
            "v23_gate1_chosen_coarse_steps": float(chosen_coarse),
            "v23_gate1_chosen_fine_candidates": float(len(values) - chosen_coarse),
            "v23_gate1_chosen_utility": float(chosen[1]),
            "v23_gate1_chosen_coarse_gain": float(chosen[2]),
            "v23_gate1_chosen_fine_gain": float(chosen[3]),
            "v23_gate1_handoff_risk": float(chosen[4]),
            "v23_gate1_chosen_coarse_coverage": float(chosen[5]),
            "v23_gate1_chosen_fine_coverage": float(chosen[6]),
            "v23_gate1_chosen_coarse_phase_fit": float(chosen[7]),
            "v23_gate1_chosen_fine_phase_fit": float(chosen[8]),
            "v23_gate1_chosen_under_refine_risk": float(chosen[9]),
        }
        for (coarse_count, utility, coarse_gain, fine_gain, handoff_risk,
             coarse_coverage, fine_coverage, coarse_phase_fit, fine_phase_fit,
             under_refine_risk) in utilities:
            suffix = f"k{coarse_count}"
            info[f"v23_gate1_utility_{suffix}"] = float(utility)
            info[f"v23_gate1_coarse_gain_{suffix}"] = float(coarse_gain)
            info[f"v23_gate1_fine_gain_{suffix}"] = float(fine_gain)
            info[f"v23_gate1_risk_{suffix}"] = float(handoff_risk)
            info[f"v23_gate1_coarse_coverage_{suffix}"] = float(coarse_coverage)
            info[f"v23_gate1_fine_coverage_{suffix}"] = float(fine_coverage)
            info[f"v23_gate1_coarse_phase_fit_{suffix}"] = float(coarse_phase_fit)
            info[f"v23_gate1_fine_phase_fit_{suffix}"] = float(fine_phase_fit)
            info[f"v23_gate1_under_refine_risk_{suffix}"] = float(under_refine_risk)
        return float(boundary), info

    def _dynamic_boundary_obs_proxy(self, obs_dict: Optional[Dict[str, torch.Tensor]]):
        base = float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
        info = {
            "mode": "obs_proxy",
            "state_delta_mean": 0.0,
            "state_delta_score_mean": 0.0,
            "state_accel_mean": 0.0,
            "state_accel_score_mean": 0.0,
            "contact_dist_mean": 0.0,
            "contact_score_mean": 0.0,
        }
        if obs_dict is None:
            return base, info

        point_cloud, state, previous_state = self._contact_context_inputs(obs_dict)
        state_score = point_cloud.new_tensor(0.0)
        accel_score = point_cloud.new_tensor(0.0)
        contact_score = point_cloud.new_tensor(0.0)

        if state is not None and previous_state is not None and state.shape[-1] >= 3 and previous_state.shape[-1] >= 3:
            delta = (state[..., :3] - previous_state[..., :3]).norm(dim=-1)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_delta_ref", 0.06)))
            state_score = (delta / ref).clamp(0.0, 2.0)
            info["state_delta_mean"] = float(delta.detach().mean().cpu())
            info["state_delta_score_mean"] = float(state_score.detach().mean().cpu())

        raw_state = obs_dict.get("agent_pos", None)
        if raw_state is not None and raw_state.ndim == 3 and raw_state.shape[1] >= 3 and raw_state.shape[-1] >= 3:
            latest_step = min(max(0, int(self.n_obs_steps) - 1), raw_state.shape[1] - 1)
            previous_step = max(0, latest_step - 1)
            earlier_step = max(0, previous_step - 1)
            velocity_now = raw_state[:, latest_step, :3] - raw_state[:, previous_step, :3]
            velocity_prev = raw_state[:, previous_step, :3] - raw_state[:, earlier_step, :3]
            accel = (velocity_now - velocity_prev).norm(dim=-1).to(point_cloud.device)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_state_accel_ref", 0.03)))
            accel_score = (accel / ref).clamp(0.0, 2.0)
            info["state_accel_mean"] = float(accel.detach().mean().cpu())
            info["state_accel_score_mean"] = float(accel_score.detach().mean().cpu())

        if state is not None and state.shape[-1] >= 3 and point_cloud is not None and point_cloud.numel() > 0:
            points = point_cloud[..., :3]
            ee = state[..., :3].unsqueeze(1).to(points.dtype)
            dist = (points - ee).norm(dim=-1).amin(dim=1)
            ref = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_contact_ref", 0.08)))
            contact_score = torch.exp(-(dist / ref).clamp(0.0, 8.0))
            info["contact_dist_mean"] = float(dist.detach().mean().cpu())
            info["contact_score_mean"] = float(contact_score.detach().mean().cpu())

        boundary = (
            base
            + float(getattr(self.rmd_config, "dynamic_boundary_state_delta_scale", 0.45))
            * float((state_score.mean() - 0.5).detach().cpu())
            + float(getattr(self.rmd_config, "dynamic_boundary_state_accel_scale", 0.25))
            * float((accel_score.mean() - 0.5).detach().cpu())
            - float(getattr(self.rmd_config, "dynamic_boundary_contact_scale", 0.45))
            * float(contact_score.mean().detach().cpu()))
        return boundary, info

    def rmd_dynamic_logsnr_boundary(self, obs_dict: Optional[Dict[str, torch.Tensor]] = None):
        if not bool(getattr(self.rmd_config, "dynamic_boundary_enabled", False)):
            self._last_rmd_dynamic_boundary_info = {}
            return None
        mode = str(getattr(self.rmd_config, "dynamic_boundary_mode", "geo")).lower()
        v24_prefixes = ("v24_", "v24_formula_", "v24_screen_")
        v24_formula = None
        for prefix in v24_prefixes:
            if mode.startswith(prefix):
                v24_formula = mode[len(prefix):]
                break
        v25_prefixes = ("v25_", "v25_formula_", "v25_screen_")
        v25_formula = None
        for prefix in v25_prefixes:
            if mode.startswith(prefix):
                v25_formula = mode[len(prefix):]
                break
        if v25_formula in (
                "risk_protected_quantile",
                "sampling_sensitivity",
                "logsnr_noise_floor",
                "v18_safe"):
            boundary, info = self._dynamic_boundary_v25_formula(obs_dict, v25_formula)
        elif v24_formula in (
                "ratio_calibrated",
                "marginal_slope",
                "opportunity_cost",
                "quantile_soft"):
            boundary, info = self._dynamic_boundary_v24_formula(obs_dict, v24_formula)
        elif mode in (
                "v23_marginal_utility",
                "v23_marginal_utility_boundary",
                "logsnr_marginal_utility",
                "marginal_utility"):
            boundary, info = self._dynamic_boundary_v23_marginal_utility(obs_dict)
        elif mode in ("difficulty", "difficulty_allocator", "learned_difficulty"):
            _, boundary_delta, _, diff_info = self._compute_difficulty_allocation(obs_dict)
            boundary = float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
            boundary += float(boundary_delta.detach().mean().cpu())
            info = {
                "mode": "difficulty_allocator",
                "difficulty_score_mean": float(diff_info.get("score_mean", 0.0)),
                "observer_score_mean": float(diff_info.get("observer_score_mean", 0.0)),
                "difficulty_hand_score_mean": float(diff_info.get("hand_score_mean", 0.0)),
                "difficulty_boundary_delta_mean": float(diff_info.get("boundary_delta_mean", 0.0)),
                "difficulty_feature_formula_mode": str(diff_info.get("feature_formula_mode", "legacy_refs")),
                "state_delta_mean": float(diff_info.get("state_delta_mean", 0.0)),
                "state_delta_score_mean": float(diff_info.get("state_delta_score_mean", 0.0)),
                "state_accel_mean": float(diff_info.get("state_accel_mean", 0.0)),
                "state_accel_score_mean": float(diff_info.get("state_accel_score_mean", 0.0)),
                "contact_dist_mean": float(diff_info.get("contact_dist_mean", 0.0)),
                "contact_score_mean": float(diff_info.get("contact_score_mean", 0.0)),
                "local_density_score_mean": float(diff_info.get("local_density_score_mean", 0.0)),
                "point_spread_mean": float(diff_info.get("point_spread_mean", 0.0)),
            }
        elif mode in (
                "observer_score_boundary",
                "observer_schedule_boundary",
                "schedule_observer_boundary",
                "observer_schedule_quantile_boundary",
                "schedule_quantile_observer_boundary",
                "v22_observer_quantile_boundary",
                "observer_balanced_quantile_boundary",
                "balanced_observer_quantile_boundary",
                "difficulty_score_boundary",
                "calibrated_observer",
                "observer_calibrated"):
            _, _, _, diff_info = self._compute_difficulty_allocation(obs_dict)
            observer_score = float(diff_info.get("observer_score_mean", diff_info.get("hand_score_mean", 0.0)))
            learned_score = float(diff_info.get("score_mean", observer_score))
            hand_score = float(diff_info.get("hand_score_mean", 0.0))
            contact_score = float(diff_info.get("contact_score_mean", 0.0))
            state_delta_score = float(diff_info.get("state_delta_score_mean", 0.0)) / 2.0
            state_accel_score = float(diff_info.get("state_accel_score_mean", 0.0)) / 2.0
            if mode in ("difficulty_score_boundary",):
                # Geometric mean keeps either source from dominating when one
                # is degenerate; the observer term prevents the zero-gradient
                # boundary-delta failure seen in V19.
                source_score = math.sqrt(max(0.0, min(1.0, learned_score)) * max(0.0, min(1.0, observer_score)))
                raw_source_score = source_score
            elif mode in (
                    "v22_observer_quantile_boundary",
                    "observer_balanced_quantile_boundary",
                    "balanced_observer_quantile_boundary"):
                # V21 used the scale-free observer score directly.  In rollout
                # this score lived in a narrow low range, which pushed the
                # handoff to the largest logSNR and collapsed to 4+1.  V22
                # keeps the handoff schedule-derived but calibrates the raw
                # contact/motion observer to the measured rollout band before
                # mapping it to the logSNR quantile.
                raw_source_score = max(
                    max(0.0, min(1.0, hand_score)),
                    max(0.0, min(1.0, observer_score)),
                    max(0.0, min(1.0, contact_score)),
                    max(0.0, min(1.0, state_delta_score)),
                    max(0.0, min(1.0, state_accel_score)))
                offset = float(getattr(self.rmd_config, "dynamic_boundary_source_offset", 0.25))
                scale = max(1e-6, float(getattr(self.rmd_config, "dynamic_boundary_source_scale", 0.50)))
                source_score = (raw_source_score - offset) / scale
                source_score = max(0.0, min(1.0, source_score))
            else:
                source_score = observer_score
                raw_source_score = source_score
            if mode in ("observer_schedule_boundary", "schedule_observer_boundary"):
                interval_min, interval_max, interval_steps = self._dynamic_logsnr_schedule_interval()
                interval_source = "schedule_logsnr"
                quantile_info = None
            elif mode in (
                    "observer_schedule_quantile_boundary",
                    "schedule_quantile_observer_boundary",
                    "v22_observer_quantile_boundary",
                    "observer_balanced_quantile_boundary",
                    "balanced_observer_quantile_boundary"):
                quantile_info = self._dynamic_logsnr_schedule_quantile_interval()
                interval_min = float(quantile_info["min_boundary"])
                interval_max = float(quantile_info["max_boundary"])
                interval_steps = int(quantile_info["candidate_steps"])
                interval_source = (
                    "schedule_logsnr_quantile_v22_calibrated"
                    if mode in (
                        "v22_observer_quantile_boundary",
                        "observer_balanced_quantile_boundary",
                        "balanced_observer_quantile_boundary")
                    else "schedule_logsnr_quantile_guard")
            else:
                interval_min = float(getattr(self.rmd_config, "dynamic_boundary_min", 0.5))
                interval_max = float(getattr(self.rmd_config, "dynamic_boundary_max", 2.5))
                interval_steps = int(getattr(self.rmd_config, "candidate_steps", 0) or 0)
                interval_source = "configured_safety"
                quantile_info = None
            gamma = max(0.05, float(getattr(
                self.rmd_config,
                "dynamic_boundary_quantile_gamma",
                1.0)))
            source_for_boundary = source_score
            if quantile_info is not None:
                source_for_boundary = max(0.0, min(1.0, source_score)) ** gamma
            if (
                    quantile_info is not None
                    and mode in (
                        "v22_observer_quantile_boundary",
                        "observer_balanced_quantile_boundary",
                        "balanced_observer_quantile_boundary")):
                q_min = float(quantile_info["q_min"])
                q_max = float(quantile_info["q_max"])
                q_value = q_min + (1.0 - source_for_boundary) * (q_max - q_min)
                values = list(quantile_info.get("sorted_logsnr", []))
                if values:
                    pos = max(0.0, min(1.0, q_value)) * float(len(values) - 1)
                    left = int(math.floor(pos))
                    right = min(len(values) - 1, left + 1)
                    weight = pos - float(left)
                    boundary = float(values[left]) * (1.0 - weight) + float(values[right]) * weight
                else:
                    boundary = self._boundary_from_unit_difficulty(
                        source_for_boundary,
                        min_boundary=interval_min,
                        max_boundary=interval_max)
            else:
                boundary = self._boundary_from_unit_difficulty(
                    source_for_boundary,
                    min_boundary=interval_min,
                    max_boundary=interval_max)
            info = {
                "mode": mode,
                "difficulty_score_mean": learned_score,
                "observer_score_mean": observer_score,
                "difficulty_hand_score_mean": hand_score,
                "difficulty_boundary_delta_mean": float(diff_info.get("boundary_delta_mean", 0.0)),
                "boundary_source_score_mean": float(source_score),
                "boundary_raw_source_score_mean": float(raw_source_score),
                "difficulty_feature_formula_mode": str(diff_info.get("feature_formula_mode", "legacy_refs")),
                "boundary_formula_min": float(interval_min),
                "boundary_formula_max": float(interval_max),
                "boundary_formula_candidate_steps": float(interval_steps),
                "boundary_formula_source": interval_source,
                "boundary_formula_gamma": float(gamma),
                "boundary_formula_source_offset": float(
                    getattr(self.rmd_config, "dynamic_boundary_source_offset", 0.25)),
                "boundary_formula_source_scale": float(
                    getattr(self.rmd_config, "dynamic_boundary_source_scale", 0.50)),
                "state_delta_mean": float(diff_info.get("state_delta_mean", 0.0)),
                "state_delta_score_mean": float(diff_info.get("state_delta_score_mean", 0.0)),
                "state_accel_mean": float(diff_info.get("state_accel_mean", 0.0)),
                "state_accel_score_mean": float(diff_info.get("state_accel_score_mean", 0.0)),
                "contact_dist_mean": float(diff_info.get("contact_dist_mean", 0.0)),
                "contact_score_mean": float(diff_info.get("contact_score_mean", 0.0)),
                "local_density_score_mean": float(diff_info.get("local_density_score_mean", 0.0)),
                "point_spread_mean": float(diff_info.get("point_spread_mean", 0.0)),
            }
            if quantile_info is not None:
                q_min = float(quantile_info["q_min"])
                q_max = float(quantile_info["q_max"])
                q_value = q_min + (1.0 - source_for_boundary) * (q_max - q_min)
                info.update({
                    "boundary_formula_q_min": q_min,
                    "boundary_formula_q_max": q_max,
                    "boundary_formula_q_value": float(q_value),
                    "boundary_formula_min_coarse": float(quantile_info["min_coarse"]),
                    "boundary_formula_min_fine": float(quantile_info["min_fine"]),
                    "boundary_formula_max_coarse": float(quantile_info["max_coarse"]),
                })
        elif mode in ("obs_proxy", "state_contact", "state_contact_proxy"):
            boundary, info = self._dynamic_boundary_obs_proxy(obs_dict)
        else:
            geo_info = getattr(self, "_last_rmd_geo_info", {}) or {}
            entropy = float(geo_info.get("entropy_mean", 0.5))
            confidence = float(geo_info.get("confidence_mean", 1.0 - entropy))
            boundary = (
                float(getattr(self.rmd_config, "dynamic_boundary_base", 2.0))
                + float(getattr(self.rmd_config, "dynamic_boundary_confidence_scale", 0.5)) * (confidence - 0.5)
                - float(getattr(self.rmd_config, "dynamic_boundary_uncertainty_scale", 0.5)) * entropy)
            info = {
                "mode": "geo",
                "entropy_mean": entropy,
                "confidence_mean": confidence,
            }
        if str(info.get("boundary_formula_source", "")).startswith("schedule_logsnr"):
            clamp_min = float(info.get("boundary_formula_min", boundary))
            clamp_max = float(info.get("boundary_formula_max", boundary))
        else:
            clamp_min = float(getattr(self.rmd_config, "dynamic_boundary_min", 0.5))
            clamp_max = float(getattr(self.rmd_config, "dynamic_boundary_max", 2.5))
        if clamp_max < clamp_min:
            clamp_min, clamp_max = clamp_max, clamp_min
        boundary = max(clamp_min, min(clamp_max, boundary))
        info["boundary"] = float(boundary)
        self._last_rmd_dynamic_boundary_info = info
        return boundary

    def rmd_dynamic_total_steps(self):
        if not bool(getattr(self.rmd_config, "dynamic_nfe_enabled", False)):
            self._last_rmd_dynamic_nfe_info = {}
            return None

        min_steps = max(1, int(getattr(self.rmd_config, "dynamic_nfe_min_steps", 3)))
        max_steps = max(min_steps, int(getattr(self.rmd_config, "dynamic_nfe_max_steps", 4)))
        candidate_steps = int(getattr(self.rmd_config, "candidate_steps", 0) or 0)
        if candidate_steps <= 0:
            candidate_steps = int(getattr(self.rmd_config, "low_steps", 2)) + int(
                getattr(self.rmd_config, "high_steps", 2))
        max_steps = min(max_steps, max(1, candidate_steps))
        min_steps = min(min_steps, max_steps)
        threshold = float(getattr(self.rmd_config, "dynamic_nfe_score_threshold", 0.55))
        high_threshold = float(getattr(self.rmd_config, "dynamic_nfe_high_threshold", 0.75))
        mode = str(getattr(self.rmd_config, "dynamic_nfe_score_mode", "obs_proxy_max")).lower()
        info = getattr(self, "_last_rmd_dynamic_boundary_info", {}) or {}

        if mode in ("difficulty", "difficulty_allocator", "learned_difficulty"):
            diff_info = getattr(self, "_last_rmd_difficulty_info", {}) or {}
            if not diff_info:
                self._compute_difficulty_allocation(None)
                diff_info = getattr(self, "_last_rmd_difficulty_info", {}) or {}
            score = float(diff_info.get("score_mean", diff_info.get("hand_score_mean", 1.0)))
            score = max(0.0, min(1.0, score))
            reason = "difficulty_allocator"
        elif not info:
            score = 1.0
            reason = "missing_boundary_info"
        else:
            state_delta = float(info.get("state_delta_score_mean", 0.0)) / 2.0
            state_accel = float(info.get("state_accel_score_mean", 0.0)) / 2.0
            contact = float(info.get("contact_score_mean", 0.0))
            if mode in ("obs_proxy_mean", "mean"):
                score = (state_delta + state_accel + contact) / 3.0
            elif mode in ("contact_or_motion", "motion_contact"):
                score = max(contact, 0.5 * (state_delta + state_accel))
            else:
                score = max(state_delta, state_accel, contact)
            score = max(0.0, min(1.0, score))
            reason = mode

        if max_steps - min_steps >= 2:
            middle_steps = min_steps + 1
            if score >= high_threshold:
                selected_steps = max_steps
            elif score >= threshold:
                selected_steps = middle_steps
            else:
                selected_steps = min_steps
        else:
            selected_steps = max_steps if score >= threshold else min_steps
        self._last_rmd_dynamic_nfe_info = {
            "enabled": True,
            "mode": mode,
            "reason": reason,
            "score": float(score),
            "threshold": float(threshold),
            "high_threshold": float(high_threshold),
            "selected_total_steps": int(selected_steps),
            "min_steps": int(min_steps),
            "max_steps": int(max_steps),
        }
        return selected_steps

    def reset_rmd_runtime_stats(self):
        self._rmd_runtime_stats = {
            "calls": 0,
            "nfe_sum": 0.0,
            "nfe_min": None,
            "nfe_max": None,
            "coarse_sum": 0.0,
            "coarse_min": None,
            "coarse_max": None,
            "fine_sum": 0.0,
            "fine_min": None,
            "fine_max": None,
            "dynamic_nfe_score_sum": 0.0,
            "dynamic_nfe_score_count": 0,
            "difficulty_score_sum": 0.0,
            "difficulty_score_count": 0,
            "difficulty_hand_score_sum": 0.0,
            "dynamic_boundary_sum": 0.0,
            "dynamic_boundary_count": 0,
            "rejection_score_sum": 0.0,
            "rejection_blend_sum": 0.0,
            "rejection_count": 0,
            "self_stopping_count": 0,
            "self_stopping_converged_sum": 0.0,
            "self_stopping_update_score_sum": 0.0,
            "self_stopping_score_threshold_sum": 0.0,
            "self_stopping_signal_to_noise_sum": 0.0,
            "self_stopping_noise_floor_sum": 0.0,
            "self_stopping_continue_gain_sum": 0.0,
            "self_stopping_stop_risk_sum": 0.0,
            "self_stopping_relative_noise_floor_sum": 0.0,
            "self_stopping_action_delta_sum": 0.0,
            "self_stopping_action_delta_max": 0.0,
            "self_stopping_high_delta_sum": 0.0,
            "self_stopping_high_delta_max": 0.0,
            "self_stopping_high_delta_norm_sum": 0.0,
            "self_stopping_high_delta_norm_max": 0.0,
            "self_stopping_high_ratio_sum": 0.0,
            "self_stopping_contact_sum": 0.0,
            "self_stopping_difficulty_sum": 0.0,
            "self_stopping_threshold_sum": 0.0,
            "self_stopping_stop_reason_sum": 0.0,
            "analytic_count": 0,
            "analytic_sums": {},
            "analytic_gate1_checks_sum": 0.0,
            "analytic_gate1_continues_sum": 0.0,
            "analytic_gate1_score_sum": 0.0,
            "analytic_gate1_threshold_sum": 0.0,
            "analytic_gate1_margin_sum": 0.0,
            "analytic_gate2_eligible_sum": 0.0,
            "analytic_gate2_continued_sum": 0.0,
            "analytic_gate2_checks_sum": 0.0,
            "analytic_gate2_continues_sum": 0.0,
            "analytic_gate2_score_sum": 0.0,
            "analytic_gate2_raw_score_sum": 0.0,
            "analytic_gate2_threshold_sum": 0.0,
            "analytic_gate2_margin_sum": 0.0,
        }

    def record_rmd_runtime_info(self, info: Dict[str, Any]):
        if not getattr(self, "_rmd_runtime_stats", None):
            self.reset_rmd_runtime_stats()
        stats = self._rmd_runtime_stats
        stats["calls"] += 1

        for source_key, prefix in (
                ("nfe", "nfe"),
                ("coarse_steps", "coarse"),
                ("fine_steps", "fine")):
            value = float(info.get(source_key, 0.0))
            stats[f"{prefix}_sum"] += value
            current_min = stats[f"{prefix}_min"]
            current_max = stats[f"{prefix}_max"]
            stats[f"{prefix}_min"] = value if current_min is None else min(current_min, value)
            stats[f"{prefix}_max"] = value if current_max is None else max(current_max, value)

        score = info.get("dynamic_nfe_score", None)
        if score is not None:
            stats["dynamic_nfe_score_sum"] += float(score)
            stats["dynamic_nfe_score_count"] += 1
        difficulty_score = info.get("difficulty_score_mean", None)
        if difficulty_score is not None:
            stats["difficulty_score_sum"] += float(difficulty_score)
            stats["difficulty_score_count"] += 1
        difficulty_hand = info.get("difficulty_hand_score_mean", None)
        if difficulty_hand is not None:
            stats["difficulty_hand_score_sum"] += float(difficulty_hand)
        boundary = info.get("dynamic_logsnr_boundary", None)
        if boundary is not None:
            stats["dynamic_boundary_sum"] += float(boundary)
            stats["dynamic_boundary_count"] += 1
        if info.get("analytic_dual_gate_enabled", False):
            stats["analytic_count"] += 1
            gate1_checks = float(info.get("analytic_gate1_checks", 0.0))
            stats["analytic_gate1_checks_sum"] += gate1_checks
            stats["analytic_gate1_continues_sum"] += float(
                info.get("analytic_gate1_continues", 0.0))
            stats["analytic_gate1_score_sum"] += gate1_checks * float(
                info.get("analytic_gate1_score_mean", 0.0))
            stats["analytic_gate1_threshold_sum"] += gate1_checks * float(
                info.get("analytic_gate1_threshold_mean", 0.0))
            stats["analytic_gate1_margin_sum"] += gate1_checks * float(
                info.get("analytic_gate1_margin_mean", 0.0))
            stats["analytic_gate2_eligible_sum"] += float(
                info.get("analytic_gate2_eligible", 0.0))
            stats["analytic_gate2_continued_sum"] += float(
                info.get("analytic_gate2_continued", 0.0))
            gate2_checks = float(info.get("analytic_gate2_checks", 0.0))
            stats["analytic_gate2_checks_sum"] += gate2_checks
            stats["analytic_gate2_continues_sum"] += float(
                info.get("analytic_gate2_continues", 0.0))
            stats["analytic_gate2_score_sum"] += gate2_checks * float(
                info.get("analytic_gate2_score_mean", 0.0))
            stats["analytic_gate2_raw_score_sum"] += gate2_checks * float(
                info.get("analytic_gate2_raw_score_mean", 0.0))
            stats["analytic_gate2_threshold_sum"] += gate2_checks * float(
                info.get("analytic_gate2_threshold_mean", 0.0))
            stats["analytic_gate2_margin_sum"] += gate2_checks * float(
                info.get("analytic_gate2_margin_mean", 0.0))
            analytic_sums = stats["analytic_sums"]
            for key in (
                    "analytic_coarse_ratio",
                    "analytic_coarse_ratio_step1",
                    "analytic_coarse_ratio_step2",
                    "analytic_coarse_ratio_step3",
                    "analytic_fine_ratio",
                    "analytic_coarse_error",
                    "analytic_coarse_error_step1",
                    "analytic_coarse_error_step2",
                    "analytic_coarse_error_step3",
                    "analytic_coarse_span",
                    "analytic_fine_disagreement",
                    "analytic_fine_high_delta",
                    "analytic_geometry",
                    "analytic_precision",
                    "analytic_gate1_raw_score_mean",
                    "analytic_gate1_step1_check",
                    "analytic_gate1_step1_continued",
                    "analytic_gate1_step1_score",
                    "analytic_gate1_step1_raw_score",
                    "analytic_gate1_step1_threshold",
                    "analytic_gate1_step1_error_persistence",
                    "analytic_gate1_step1_span_persistence",
                    "analytic_gate1_step1_persistence_signal",
                    "analytic_gate1_step1_persistence_soft_gate",
                    "analytic_gate1_step1_structure",
                    "analytic_gate1_step2_check",
                    "analytic_gate1_step2_continued",
                    "analytic_gate1_step2_score",
                    "analytic_gate1_step2_raw_score",
                    "analytic_gate1_step2_threshold",
                    "analytic_gate1_step2_error_persistence",
                    "analytic_gate1_step2_span_persistence",
                    "analytic_gate1_step2_persistence_signal",
                    "analytic_gate1_step2_persistence_soft_gate",
                    "analytic_gate1_step2_structure",
                    "analytic_gate2_step2_check",
                    "analytic_gate2_step2_continued",
                    "analytic_gate2_step2_score",
                    "analytic_gate2_step2_raw_score",
                    "analytic_gate2_step2_threshold",
                    "analytic_gate2_step2_structure",
                    "analytic_gate2_step2_structure_multiplier",
                    "analytic_gate2_step3_check",
                    "analytic_gate2_step3_continued",
                    "analytic_gate2_step3_score",
                    "analytic_gate2_step3_raw_score",
                    "analytic_gate2_step3_threshold",
                    "analytic_gate2_step3_structure",
                    "analytic_gate2_step3_structure_multiplier",
                    "analytic_fine_evidence_count",
                    "analytic_fine_evidence_gate1_score",
                    "analytic_fine_evidence_step2_rate",
                    "analytic_fine_evidence_step3_rate",
                    "analytic_fine_evidence_score",
                    "analytic_fine_evidence_step2_conditional_score",
                    "analytic_fine_evidence_step2_score_support",
                    "analytic_fine_evidence_need",
                    "analytic_fine_evidence_ready",
                    "analytic_fine_evidence_confidence",
                    "analytic_fine_evidence_threshold_scale",
                    "analytic_fine_evidence_branch_two_coarse",
                    "analytic_fine_evidence_branch_stage3",
                    "analytic_fine_evidence_branch_unresolved"):
                value = float(info.get(key, float("nan")))
                if math.isfinite(value):
                    total, count = analytic_sums.get(key, (0.0, 0))
                    analytic_sums[key] = (total + value, count + 1)
        rejection_score = info.get("rejection_score_mean", None)
        rejection_blend = info.get("rejection_blend_mean", None)
        if rejection_score is not None or rejection_blend is not None:
            stats["rejection_score_sum"] += float(rejection_score or 0.0)
            stats["rejection_blend_sum"] += float(rejection_blend or 0.0)
            stats["rejection_count"] += 1
        if info.get("self_stopping_enabled", False):
            stats["self_stopping_count"] += 1
            stats["self_stopping_converged_sum"] += float(
                info.get("self_stopping_converged", 0.0))
            action_delta = float(info.get("self_stopping_action_delta_mean", 0.0))
            high_delta = float(info.get("self_stopping_high_delta_mean", 0.0))
            high_delta_norm = float(info.get("self_stopping_high_delta_norm_mean", 0.0))
            high_ratio = float(info.get("self_stopping_high_ratio_mean", 0.0))
            update_score = float(info.get("self_stopping_update_score_mean", 0.0))
            score_threshold = float(info.get("self_stopping_score_threshold_mean", 0.0))
            signal_to_noise = float(info.get("self_stopping_signal_to_noise_mean", 0.0))
            noise_floor = float(info.get("self_stopping_noise_floor_mean", 0.0))
            continue_gain = float(info.get("self_stopping_continue_gain_mean", 0.0))
            stop_risk = float(info.get("self_stopping_stop_risk_mean", 0.0))
            relative_noise_floor = float(info.get("self_stopping_relative_noise_floor_mean", 0.0))
            stats["self_stopping_action_delta_sum"] += action_delta
            stats["self_stopping_action_delta_max"] = max(
                stats["self_stopping_action_delta_max"],
                float(info.get("self_stopping_action_delta_max", action_delta)))
            stats["self_stopping_high_delta_sum"] += high_delta
            stats["self_stopping_high_delta_max"] = max(
                stats["self_stopping_high_delta_max"],
                float(info.get("self_stopping_high_delta_max", high_delta)))
            stats["self_stopping_high_delta_norm_sum"] += high_delta_norm
            stats["self_stopping_high_delta_norm_max"] = max(
                stats["self_stopping_high_delta_norm_max"],
                float(info.get("self_stopping_high_delta_norm_max", high_delta_norm)))
            stats["self_stopping_high_ratio_sum"] += high_ratio
            stats["self_stopping_update_score_sum"] += update_score
            stats["self_stopping_score_threshold_sum"] += score_threshold
            stats["self_stopping_signal_to_noise_sum"] += signal_to_noise
            stats["self_stopping_noise_floor_sum"] += noise_floor
            stats["self_stopping_continue_gain_sum"] += continue_gain
            stats["self_stopping_stop_risk_sum"] += stop_risk
            stats["self_stopping_relative_noise_floor_sum"] += relative_noise_floor
            stats["self_stopping_contact_sum"] += float(
                info.get("self_stopping_contact_score", 0.0))
            stats["self_stopping_difficulty_sum"] += float(
                info.get("self_stopping_difficulty_score", 0.0))
            stats["self_stopping_threshold_sum"] += float(
                info.get("self_stopping_action_delta_threshold", 0.0))
            stats["self_stopping_stop_reason_sum"] += float(
                info.get("self_stopping_stop_reason_code", 0.0))

        calls = max(1, int(stats["calls"]))
        info["runtime_calls"] = calls
        for prefix in ("nfe", "coarse", "fine"):
            info[f"{prefix}_mean"] = float(stats[f"{prefix}_sum"]) / calls
            info[f"{prefix}_min"] = float(stats[f"{prefix}_min"] or 0.0)
            info[f"{prefix}_max"] = float(stats[f"{prefix}_max"] or 0.0)
        score_count = int(stats["dynamic_nfe_score_count"])
        if score_count > 0:
            info["dynamic_nfe_score_mean"] = (
                float(stats["dynamic_nfe_score_sum"]) / score_count)
        difficulty_count = int(stats["difficulty_score_count"])
        if difficulty_count > 0:
            info["difficulty_score_runtime_mean"] = (
                float(stats["difficulty_score_sum"]) / difficulty_count)
            info["difficulty_hand_score_runtime_mean"] = (
                float(stats["difficulty_hand_score_sum"]) / difficulty_count)
        boundary_count = int(stats["dynamic_boundary_count"])
        if boundary_count > 0:
            info["dynamic_logsnr_boundary_mean"] = (
                float(stats["dynamic_boundary_sum"]) / boundary_count)
        if int(stats["analytic_count"]) > 0:
            analytic_count = int(stats["analytic_count"])
            gate1_checks = float(stats["analytic_gate1_checks_sum"])
            info["analytic_gate1_continue_rate"] = (
                float(stats["analytic_gate1_continues_sum"]) / gate1_checks
                if gate1_checks > 0.0 else 0.0)
            for output_key, stats_key in (
                    ("analytic_gate1_score_mean", "analytic_gate1_score_sum"),
                    ("analytic_gate1_threshold_mean", "analytic_gate1_threshold_sum"),
                    ("analytic_gate1_margin_mean", "analytic_gate1_margin_sum")):
                info[output_key] = (
                    float(stats[stats_key]) / gate1_checks
                    if gate1_checks > 0.0 else 0.0)
            info["analytic_gate2_eligible_rate"] = (
                float(stats["analytic_gate2_eligible_sum"]) / analytic_count)
            eligible = float(stats["analytic_gate2_eligible_sum"])
            info["analytic_gate2_continue_rate_given_eligible"] = (
                float(stats["analytic_gate2_continued_sum"]) / eligible
                if eligible > 0.0 else 0.0)
            gate2_checks = float(stats["analytic_gate2_checks_sum"])
            info["analytic_gate2_continue_rate"] = (
                float(stats["analytic_gate2_continues_sum"]) / gate2_checks
                if gate2_checks > 0.0 else 0.0)
            for output_key, stats_key in (
                    ("analytic_gate2_score_mean", "analytic_gate2_score_sum"),
                    ("analytic_gate2_raw_score_mean",
                     "analytic_gate2_raw_score_sum"),
                    ("analytic_gate2_threshold_mean", "analytic_gate2_threshold_sum"),
                    ("analytic_gate2_margin_mean", "analytic_gate2_margin_sum")):
                info[output_key] = (
                    float(stats[stats_key]) / gate2_checks
                    if gate2_checks > 0.0 else 0.0)
            for key, (total, count) in stats["analytic_sums"].items():
                if count > 0:
                    info[f"{key}_runtime_mean"] = float(total) / count
        rejection_count = int(stats["rejection_count"])
        if rejection_count > 0:
            info["rejection_score_runtime_mean"] = (
                float(stats["rejection_score_sum"]) / rejection_count)
            info["rejection_blend_runtime_mean"] = (
                float(stats["rejection_blend_sum"]) / rejection_count)
        stop_count = int(stats["self_stopping_count"])
        if stop_count > 0:
            info["self_stopping_calls"] = stop_count
            info["self_stopping_converged_rate"] = (
                float(stats["self_stopping_converged_sum"]) / stop_count)
            info["self_stopping_action_delta_runtime_mean"] = (
                float(stats["self_stopping_action_delta_sum"]) / stop_count)
            info["self_stopping_action_delta_runtime_max"] = float(
                stats["self_stopping_action_delta_max"])
            info["self_stopping_high_delta_runtime_mean"] = (
                float(stats["self_stopping_high_delta_sum"]) / stop_count)
            info["self_stopping_high_delta_runtime_max"] = float(
                stats["self_stopping_high_delta_max"])
            info["self_stopping_high_delta_norm_runtime_mean"] = (
                float(stats["self_stopping_high_delta_norm_sum"]) / stop_count)
            info["self_stopping_high_delta_norm_runtime_max"] = float(
                stats["self_stopping_high_delta_norm_max"])
            info["self_stopping_high_ratio_runtime_mean"] = (
                float(stats["self_stopping_high_ratio_sum"]) / stop_count)
            info["self_stopping_update_score_runtime_mean"] = (
                float(stats["self_stopping_update_score_sum"]) / stop_count)
            info["self_stopping_score_threshold_runtime_mean"] = (
                float(stats["self_stopping_score_threshold_sum"]) / stop_count)
            info["self_stopping_signal_to_noise_runtime_mean"] = (
                float(stats["self_stopping_signal_to_noise_sum"]) / stop_count)
            info["self_stopping_noise_floor_runtime_mean"] = (
                float(stats["self_stopping_noise_floor_sum"]) / stop_count)
            info["self_stopping_continue_gain_runtime_mean"] = (
                float(stats["self_stopping_continue_gain_sum"]) / stop_count)
            info["self_stopping_stop_risk_runtime_mean"] = (
                float(stats["self_stopping_stop_risk_sum"]) / stop_count)
            info["self_stopping_relative_noise_floor_runtime_mean"] = (
                float(stats["self_stopping_relative_noise_floor_sum"]) / stop_count)
            info["self_stopping_contact_runtime_mean"] = (
                float(stats["self_stopping_contact_sum"]) / stop_count)
            info["self_stopping_difficulty_runtime_mean"] = (
                float(stats["self_stopping_difficulty_sum"]) / stop_count)
            info["self_stopping_action_threshold_runtime_mean"] = (
                float(stats["self_stopping_threshold_sum"]) / stop_count)
            info["self_stopping_stop_reason_runtime_mean"] = (
                float(stats["self_stopping_stop_reason_sum"]) / stop_count)

        self._record_rmd_decision_trace(info)

    def _record_rmd_decision_trace(self, info: Dict[str, Any]):
        """Optionally persist per-call gate evidence for counterfactual replay.

        This path is deliberately environment-controlled and disabled by
        default. Calibration runs can therefore retain causal gate decisions
        without adding I/O or serialization overhead to production evals.
        """
        configured_path = os.environ.get("RMD_DECISION_TRACE_PATH", "").strip()
        if not configured_path:
            return

        task = os.environ.get("TASK", "unknown_task")
        trace_path = configured_path.format(task=task, pid=os.getpid())
        trace_handle = getattr(self, "_rmd_decision_trace_handle", None)
        active_path = getattr(self, "_rmd_decision_trace_path", None)
        if trace_handle is None or active_path != trace_path:
            if trace_handle is not None:
                trace_handle.close()
            parent = os.path.dirname(trace_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            overwrite = os.environ.get(
                "RMD_DECISION_TRACE_OVERWRITE", "False").lower() in {
                    "1", "true", "yes", "on"}
            trace_handle = open(
                trace_path, "w" if overwrite else "a",
                encoding="utf-8", buffering=1)
            self._rmd_decision_trace_handle = trace_handle
            self._rmd_decision_trace_path = trace_path

        keys = (
            "nfe", "coarse_steps", "fine_steps",
            "analytic_gate1_checks", "analytic_gate1_continues",
            "analytic_coarse_ratio", "analytic_coarse_error",
            "analytic_coarse_span", "analytic_geometry",
            "analytic_precision",
            "analytic_gate1_score_mean", "analytic_gate1_raw_score_mean",
            "analytic_gate1_threshold_mean", "analytic_gate1_margin_mean",
            "analytic_gate1_step1_check", "analytic_gate1_step1_continued",
            "analytic_gate1_step1_score", "analytic_gate1_step1_raw_score",
            "analytic_gate1_step1_threshold",
            "analytic_gate1_step1_error_persistence",
            "analytic_gate1_step1_span_persistence",
            "analytic_gate1_step1_persistence_signal",
            "analytic_gate1_step1_persistence_soft_gate",
            "analytic_gate1_step1_structure",
            "analytic_gate1_step2_check", "analytic_gate1_step2_continued",
            "analytic_gate1_step2_score", "analytic_gate1_step2_raw_score",
            "analytic_gate1_step2_threshold",
            "analytic_gate1_step2_error_persistence",
            "analytic_gate1_step2_span_persistence",
            "analytic_gate1_step2_persistence_signal",
            "analytic_gate1_step2_persistence_soft_gate",
            "analytic_gate1_step2_structure",
            "analytic_gate2_eligible", "analytic_gate2_continued",
            "analytic_gate2_checks", "analytic_gate2_continues",
            "analytic_gate2_score_mean", "analytic_gate2_raw_score_mean",
            "analytic_gate2_threshold_mean", "analytic_gate2_margin_mean",
            "analytic_gate2_step2_check", "analytic_gate2_step2_continued",
            "analytic_gate2_step2_score", "analytic_gate2_step2_raw_score",
            "analytic_gate2_step2_threshold",
            "analytic_gate2_step2_structure",
            "analytic_gate2_step2_structure_multiplier",
            "analytic_gate2_step3_check", "analytic_gate2_step3_continued",
            "analytic_gate2_step3_score", "analytic_gate2_step3_raw_score",
            "analytic_gate2_step3_threshold",
            "analytic_gate2_step3_structure",
            "analytic_gate2_step3_structure_multiplier",
            "analytic_fine_evidence_count",
            "analytic_fine_evidence_gate1_score",
            "analytic_fine_evidence_step2_rate",
            "analytic_fine_evidence_step3_rate",
            "analytic_fine_evidence_score",
            "analytic_fine_evidence_step2_conditional_score",
            "analytic_fine_evidence_step2_score_support",
            "analytic_fine_evidence_need",
            "analytic_fine_evidence_ready",
            "analytic_fine_evidence_confidence",
            "analytic_fine_evidence_threshold_scale",
        )
        record = {
            "trace_version": 1,
            "task": task,
            "call": int(self._rmd_runtime_stats.get("calls", 0)),
            "formula": str(info.get("analytic_dual_gate_formula", "")),
        }
        for key in keys:
            value = info.get(key)
            if isinstance(value, bool):
                record[key] = int(value)
            elif isinstance(value, (int, float)):
                numeric = float(value)
                record[key] = numeric if math.isfinite(numeric) else None
        trace_handle.write(json.dumps(record, sort_keys=True) + "\n")

    def set_rmd_paper_trace_context(self, **context):
        """Attach episode provenance used only by the default-off paper tracer."""
        self._rmd_paper_trace_context.update({
            key: value for key, value in context.items() if value is not None})
        recorder = self._get_rmd_paper_trace()
        if recorder is not None:
            recorder.set_context(**self._rmd_paper_trace_context)

    def _get_rmd_paper_trace(self):
        configured_root = os.environ.get("RMD_PAPER_TRACE_DIR", "").strip()
        self._rmd_paper_trace_requested = bool(configured_root)
        if not configured_root:
            self._rmd_paper_trace_active = False
            return None
        resolved_root = os.path.abspath(os.path.expanduser(configured_root))
        if self._rmd_paper_trace is None or self._rmd_paper_trace_root != resolved_root:
            self._rmd_paper_trace = RMDPaperAssetTrace(resolved_root)
            self._rmd_paper_trace_root = resolved_root
            self._rmd_paper_trace.set_context(**self._rmd_paper_trace_context)
        return self._rmd_paper_trace

    def _rmd_paper_trace_begin(self, obs_dict, **tensors):
        recorder = self._get_rmd_paper_trace()
        self._rmd_paper_trace_active = bool(
            recorder is not None and recorder.begin(obs_dict=obs_dict, **tensors))
        return self._rmd_paper_trace_active

    def _rmd_paper_trace_event(self, event, tensors=None, metadata=None):
        if not self._rmd_paper_trace_active or self._rmd_paper_trace is None:
            return
        self._rmd_paper_trace.record(
            event=event, tensors=tensors, metadata=metadata)

    def _rmd_paper_trace_finalize(
            self,
            final_tensors,
            inference_latency_sec,
            extra_metadata=None):
        if not self._rmd_paper_trace_active or self._rmd_paper_trace is None:
            return None
        files = self._rmd_paper_trace.finalize(
            final_tensors=final_tensors,
            rmd_info=self.last_rmd_info,
            inference_latency_sec=inference_latency_sec,
            extra_metadata=extra_metadata)
        self._rmd_paper_trace_active = False
        return files

    def update_rmd_paper_trace_outcome(self, success: bool, **metadata):
        recorder = self._get_rmd_paper_trace()
        if recorder is None:
            return False
        return recorder.update_last_outcome(success=success, **metadata)

    def finalize_rmd_paper_trace_episode(
            self, episode: int, env_seed: int, success: bool,
            trajectory_reward: float):
        recorder = self._get_rmd_paper_trace()
        if recorder is None:
            return 0
        return recorder.finalize_episode_outcome(
            episode=episode,
            env_seed=env_seed,
            success=success,
            trajectory_reward=trajectory_reward)

    def _rmd_parse_ablation_path(self, path: str):
        text = str(path or "").strip().lower().replace(" ", "")
        if not text:
            return None
        for sep in ("+", "x", ",", "_"):
            if sep in text:
                left, right = text.split(sep, 1)
                coarse_steps = int(left)
                fine_steps = int(right)
                break
        else:
            raise ValueError(f"invalid RMD ablation path: {path!r}")
        if coarse_steps < 1 or fine_steps < 1:
            raise ValueError(
                f"RMD ablation path must include at least 1 coarse and 1 fine step, got {path!r}")
        if coarse_steps + fine_steps > 4:
            raise ValueError(
                f"RMD ablation path exceeds the 4-NFE ablation budget: {path!r}")
        return coarse_steps, fine_steps

    def _rmd_load_matched_ablation_pool(self):
        path = str(getattr(
            self.rmd_config, "ablation_matched_path_pool_path", "") or "").strip()
        if not path:
            raise ValueError("matched_schedule ablation requires a path-pool file")
        resolved = os.path.abspath(os.path.expanduser(path))
        cached = getattr(self, "_rmd_ablation_matched_pool", None)
        cached_path = getattr(self, "_rmd_ablation_matched_pool_path", None)
        if cached is not None and cached_path == resolved:
            return cached
        with open(resolved, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        if raw.startswith("["):
            entries = json.loads(raw)
        else:
            entries = [
                line.strip().split(",")[0]
                for line in raw.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        pool = [self._rmd_parse_ablation_path(item) for item in entries]
        pool = [item for item in pool if item is not None]
        if not pool:
            raise ValueError(f"matched_schedule ablation path pool is empty: {resolved}")
        seed = int(getattr(self.rmd_config, "ablation_matched_scheduler_seed", 0))
        rng = random.Random(seed)
        rng.shuffle(pool)
        self._rmd_ablation_matched_pool = pool
        self._rmd_ablation_matched_pool_path = resolved
        self._rmd_ablation_matched_index = 0
        return pool

    def rmd_ablation_allocation(self):
        mode = str(getattr(self.rmd_config, "ablation_mode", "none") or "none").lower()
        if mode in ("none", "off", "false", "0"):
            return None
        if mode in ("fixed_path", "force_path", "fixed"):
            return self._rmd_parse_ablation_path(
                getattr(self.rmd_config, "ablation_force_path", ""))
        if mode in ("matched_schedule", "matched_compute", "shuffled_paths"):
            pool = self._rmd_load_matched_ablation_pool()
            index = int(getattr(self, "_rmd_ablation_matched_index", 0))
            allocation = pool[index % len(pool)]
            self._rmd_ablation_matched_index = index + 1
            return allocation
        if mode in ("gate1_only", "gate2_only"):
            return None
        raise ValueError(f"unsupported RMD ablation_mode: {mode!r}")

    def rmd_geo_auxiliary_loss(self, obs_dict: Dict[str, torch.Tensor], raw_action: torch.Tensor):
        device = raw_action.device
        zero = raw_action.new_tensor(0.0)
        if self.rmd_geo_conditioner is None:
            return {
                "loss": zero,
                "affordance_loss": zero,
                "keypose_loss": zero,
                "contact_acc": zero,
            }
        lambda_aff = float(getattr(self.rmd_config, "geo_lambda_affordance", 0.0))
        lambda_key = float(getattr(self.rmd_config, "geo_lambda_keypose", 0.0))
        if lambda_aff <= 0.0 and lambda_key <= 0.0:
            return {
                "loss": zero,
                "affordance_loss": zero,
                "keypose_loss": zero,
                "contact_acc": zero,
            }
        outputs = self._compute_rmd_geo_outputs(obs_dict)
        raw_point_cloud, raw_state = self._latest_point_state(obs_dict, normalize=False)
        if raw_state is None:
            raw_state = torch.zeros(
                (raw_point_cloud.shape[0], 0),
                device=device,
                dtype=raw_point_cloud.dtype)
        return self.rmd_geo_conditioner.auxiliary_loss(
            outputs=outputs,
            raw_point_cloud=raw_point_cloud,
            raw_state=raw_state,
            raw_action=raw_action,
            lambda_affordance=lambda_aff,
            lambda_keypose=lambda_key)

    def predict_action(
            self,
            obs_dict: Dict[str, torch.Tensor],
            use_consistency_model=False) -> Dict[str, torch.Tensor]:
        if not self.rmd_config.enabled or use_consistency_model:
            return super().predict_action(obs_dict=obs_dict)

        trace_requested = self._rmd_paper_trace_requested
        trace_start = time.perf_counter() if trace_requested else None
        cond_data, cond_mask, local_cond, global_cond = self.build_conditioning(obs_dict)
        coarse_global_cond = self.build_rmd_coarse_global_cond(obs_dict, global_cond)
        coarse_global_cond = self.build_rmd_contact_context_global_cond(
            obs_dict, coarse_global_cond)
        if trace_requested:
            self._rmd_paper_trace_begin(
                obs_dict=obs_dict,
                condition_data=cond_data,
                condition_mask=cond_mask,
                local_condition=local_cond,
                global_condition=global_cond,
                coarse_global_condition=coarse_global_cond)
        self.rmd_prepare_analytic_dual_gate_observer(obs_dict)
        ablation_allocation = self.rmd_ablation_allocation()
        empirical_allocation = (
            ablation_allocation
            if ablation_allocation is not None
            else self.rmd_empirical_dual_gate_allocation(obs_dict))
        if empirical_allocation is not None:
            coarse_steps_override, fine_steps_override = empirical_allocation
            boundary_override = None
            total_steps_override = coarse_steps_override + fine_steps_override
            self._last_rmd_dynamic_boundary_info = {}
            self._last_rmd_dynamic_nfe_info = {
                "enabled": True,
                "mode": (
                    str(getattr(self.rmd_config, "ablation_mode", "none"))
                    if ablation_allocation is not None
                    else "empirical_dual_gate"),
                "reason": (
                    "ablation_path_override"
                    if ablation_allocation is not None
                    else "frozen_observation_conditioned_allocation"),
                "score": 0.0,
                "threshold": 0.0,
                "high_threshold": 0.0,
                "selected_total_steps": total_steps_override,
                "min_steps": 2,
                "max_steps": 4,
            }
        else:
            coarse_steps_override = None
            fine_steps_override = None
            boundary_override = self.rmd_dynamic_logsnr_boundary(obs_dict)

        if empirical_allocation is not None:
            pass
        elif bool(getattr(self.rmd_config, "self_stopping_enabled", False)):
            self._last_rmd_dynamic_nfe_info = {
                "enabled": False,
                "mode": "self_stopping",
                "reason": "online_stop_after_logsnr_handoff",
                "score": 0.0,
                "threshold": 0.0,
                "high_threshold": 0.0,
                "selected_total_steps": 0,
                "min_steps": int(getattr(self.rmd_config, "self_stopping_min_steps", 2)),
                "max_steps": int(getattr(self.rmd_config, "self_stopping_max_steps", 5)),
            }
            total_steps_override = None
        else:
            total_steps_override = self.rmd_dynamic_total_steps()
        if self._rmd_paper_trace_active:
            self._rmd_paper_trace_event(
                "routing_configuration",
                metadata={
                    "boundary_override": boundary_override,
                    "total_steps_override": total_steps_override,
                    "coarse_steps_override": coarse_steps_override,
                    "fine_steps_override": fine_steps_override,
                    "analytic_dual_gate_enabled": bool(getattr(
                        self.rmd_config, "analytic_dual_gate_enabled", False)),
                    "gate_formula_internal": str(getattr(
                        self.rmd_config, "analytic_dual_gate_formula", "")),
                })
        nsample = self.rmd_sampler.sample(
            policy=self,
            condition_data=cond_data,
            condition_mask=cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            coarse_global_cond=coarse_global_cond,
            boundary_override=boundary_override,
            total_steps_override=total_steps_override,
            coarse_steps_override=coarse_steps_override,
            fine_steps_override=fine_steps_override)

        naction_pred = nsample[..., :self.action_dim]
        self._rmd_prev_nsample = naction_pred.detach()
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        if self._rmd_paper_trace_active:
            inference_latency_sec = time.perf_counter() - trace_start
            self._rmd_paper_trace_finalize(
                final_tensors={
                    "normalized_action_chunk": naction_pred,
                    "full_action_chunk": action_pred,
                    "executed_action_prefix": action,
                },
                inference_latency_sec=inference_latency_sec,
                extra_metadata={
                    "predicted_horizon": int(action_pred.shape[1]),
                    "executed_start_index": int(start),
                    "executed_end_index_exclusive": int(end),
                    "executed_action_count": int(action.shape[1]),
                })

        return {
            "action": action,
            "action_pred": action_pred,
        }
