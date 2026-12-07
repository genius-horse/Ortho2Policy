"""Mixed coarse estimates in training, direct one-coarse/one-fine deployment."""

import torch
import torch.nn.functional as F

from diffusion_policy_3d.policy.rmd_action_v11 import RMDActionV11
from diffusion_policy_3d.rmd_action.adaptive_projection import (
    encode_action, decode_action, projection_errors)

METHOD = "v12_projected_proposal_mixture"
MODES = ("full", "two_step_coarse_proposal", "without_coarse_proposal",
         "without_bridge_noise", "fixed_basis_inference")
ACTION_READY_PROTOCOL = "synchronized_input_to_cpu_action_per_call_episode_mean"


class RMDActionV12(RMDActionV11):
    record_action_ready_latency = True

    def __init__(self, *args, v12_proposal_probability=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= v12_proposal_probability <= 1:
            raise ValueError("Invalid two-step training proposal probability")
        self.v12_proposal_probability = float(v12_proposal_probability)
        self.v12_intervention = "full"
        self._v12_calls = 0

    def compute_v1_loss(self, batch):
        target = self.normalizer["action"].normalize(batch["action"])
        _, _, _, condition = self.build_conditioning(batch["obs"])
        basis = self.observation_basis(condition)
        low_target = encode_action(target, basis)
        projected = decode_action(low_target, basis)
        times, alpha, sigma, _ = self.schedule(target)
        index = torch.randint(2, (len(target),), device=target.device)
        noisy_low = (alpha[index, None, None] * low_target +
                     sigma[index, None, None] * torch.randn_like(low_target))
        predicted_low = self.coarse_model(sample=noisy_low, timestep=times[index], global_cond=condition)
        low_loss = F.mse_loss(predicted_low, low_target)
        representation_loss = F.mse_loss(projected, target)
        with torch.no_grad():
            first, second = self.coarse_pair(condition, basis, torch.randn_like(low_target))
            use_second = torch.rand(len(target), 1, 1, device=target.device) < self.v12_proposal_probability
            proposal = torch.where(use_second, second, first)
            bridge = alpha[2] * proposal + sigma[2] * torch.randn_like(target)
        high = self.model(sample=bridge, timestep=times[2], global_cond=condition)
        action_loss = F.mse_loss(high, target)
        total = (action_loss + self.rmd_config.lambda_low * low_loss +
                 self.v1_representation_weight * representation_loss)
        with torch.no_grad():
            fitting, omitted = projection_errors(target, proposal, basis)
            kl = .5 * (alpha[2] / sigma[2]).square() * (fitting + omitted)
            ortho = (basis.transpose(1, 2) @ basis - torch.eye(2, device=target.device)).abs().max()
            values = torch.stack((total.detach(), action_loss.detach(), low_loss.detach(),
                representation_loss.detach(), fitting.mean(), omitted.mean(), kl.mean(), ortho,
                use_second.float().mean(), (first-second).square().mean(), index.float().mean())).cpu().tolist()
        keys = ("rmd_total_loss", "rmd_action_loss", "rmd_low_loss", "v12_representation_loss",
            "v12_coarse_fitting_mse", "v12_omitted_mse", "v12_bridge_kl_per_dim", "v12_orthogonality_max_error",
            "v12_proposal_two_fraction", "v12_proposal_pair_mse", "v12_coarse_time50_fraction")
        return total, dict(zip(keys, values))

    @torch.no_grad()
    def predict_action(self, obs_dict, use_consistency_model=False):
        mode = self.v12_intervention
        if mode not in MODES:
            raise ValueError("Unknown V12 inference intervention")
        cond_data, _, _, condition = self.build_conditioning(obs_dict)
        self.observation_basis.fixed_initial = mode == "fixed_basis_inference"
        basis = self.observation_basis(condition)
        low_noise = cond_data.new_empty(len(cond_data), 2, self.action_dim).normal_()
        coarse = 1
        if mode == "without_coarse_proposal":
            proposal, coarse = torch.zeros_like(cond_data), 0
        elif mode == "two_step_coarse_proposal":
            proposal, coarse = self.coarse_pair(condition, basis, low_noise)[1], 2
        else:
            proposal = decode_action(self.one_prediction(low_noise, 0, condition, basis), basis)
        _, alpha, sigma, _ = self.schedule(proposal)
        # Every mode consumes the same source/bridge draws for paired rollouts.
        noise = cond_data.new_empty(cond_data.shape).normal_()
        bridge = alpha[2] * proposal
        if mode != "without_bridge_noise":
            bridge = bridge + sigma[2] * noise
        high = self.one_prediction(bridge, 2, condition)
        self._v12_calls += len(cond_data)
        self.last_rmd_info = dict(coarse_steps=coarse, fine_steps=1, nfe=coarse+1,
                                 candidate_steps=coarse+1, selector_enabled=False)
        action_pred = self.normalizer["action"].unnormalize(high)
        start = self.n_obs_steps - 1
        return dict(action=action_pred[:, start:start+self.n_action_steps], action_pred=action_pred)

    def reset_rmd_runtime_stats(self):
        super().reset_rmd_runtime_stats()
        self._v12_calls = 0
