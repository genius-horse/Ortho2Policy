"""Dedicated one-proposal/one-correction projected diffusion, without selectors."""

import torch
import torch.nn.functional as F

from diffusion_policy_3d.policy.rmd_action_v1 import RMDActionV1
from diffusion_policy_3d.rmd_action.adaptive_projection import (
    encode_action, decode_action, projection_errors)

METHOD = "v11_projected_fixed_one_one"
MODES = ("full", "without_coarse_proposal", "without_bridge_noise", "fixed_basis_inference")


class RMDActionV11(RMDActionV1):
    completed_epoch_resume = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v11_intervention = "full"
        self._v11_calls = 0

    def one_prediction(self, sample, index, condition, basis=None):
        times = self.schedule(sample)[0]
        network = self.coarse_model if index == 0 else self.model
        raw = network(sample=sample, timestep=times[index], global_cond=condition)
        if not self.noise_scheduler.config.clip_sample:
            return raw
        bound = float(self.noise_scheduler.config.clip_sample_range)
        if basis is None:
            return raw.clamp(-bound, bound)
        bound = basis.abs().sum(1).unsqueeze(-1) * bound
        return torch.maximum(torch.minimum(raw, bound), -bound)

    def compute_v1_loss(self, batch):
        target = self.normalizer["action"].normalize(batch["action"])
        _, _, _, condition = self.build_conditioning(batch["obs"])
        basis = self.observation_basis(condition)
        low_target = encode_action(target, basis)
        projected = decode_action(low_target, basis)
        times, alpha, sigma, _ = self.schedule(target)
        noisy_low = alpha[0] * low_target + sigma[0] * torch.randn_like(low_target)
        predicted_low = self.coarse_model(sample=noisy_low, timestep=times[0], global_cond=condition)
        low_loss = F.mse_loss(predicted_low, low_target)
        representation_loss = F.mse_loss(projected, target)
        # Fine sees only the deployed one-step proposal. No counterfactual paths
        # or gradients through the proposal generator are introduced.
        with torch.no_grad():
            coeff = self.one_prediction(torch.randn_like(low_target), 0, condition, basis)
            proposal = decode_action(coeff, basis)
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
            representation_loss.detach(), fitting.mean(), omitted.mean(), kl.mean(), ortho)).cpu().tolist()
        keys = ("rmd_total_loss", "rmd_action_loss", "rmd_low_loss", "v11_representation_loss",
            "v11_coarse_fitting_mse", "v11_omitted_mse", "v11_bridge_kl_per_dim", "v11_orthogonality_max_error")
        return total, dict(zip(keys, values))

    @torch.no_grad()
    def predict_action(self, obs_dict, use_consistency_model=False):
        if self.v11_intervention not in MODES:
            raise ValueError("Unknown V11 inference intervention")
        cond_data, _, _, condition = self.build_conditioning(obs_dict)
        self.observation_basis.fixed_initial = self.v11_intervention == "fixed_basis_inference"
        basis = self.observation_basis(condition)
        low_noise = cond_data.new_empty(len(cond_data), 2, self.action_dim).normal_()
        if self.v11_intervention == "without_coarse_proposal":
            proposal = torch.zeros_like(cond_data)
        else:
            proposal = decode_action(self.one_prediction(low_noise, 0, condition, basis), basis)
        _, alpha, sigma, _ = self.schedule(proposal)
        # Draw the same two noise tensors in every mode to preserve RNG pairing.
        noise = cond_data.new_empty(cond_data.shape).normal_()
        bridge = alpha[2] * proposal
        if self.v11_intervention != "without_bridge_noise":
            bridge = bridge + sigma[2] * noise
        high = self.one_prediction(bridge, 2, condition)
        self._v11_calls += len(cond_data)
        coarse = int(self.v11_intervention != "without_coarse_proposal")
        self.last_rmd_info = dict(coarse_steps=coarse, fine_steps=1, nfe=coarse + 1,
                                 candidate_steps=2, selector_enabled=False)
        action_pred = self.normalizer["action"].unnormalize(high)
        start = self.n_obs_steps - 1
        return dict(action=action_pred[:, start:start + self.n_action_steps], action_pred=action_pred)

    def reset_rmd_runtime_stats(self):
        super().reset_rmd_runtime_stats()
        self._v11_calls = 0
