"""V1: adaptive orthogonal coordinates, Gaussian bridge, supervised halting."""

import torch
import torch.nn.functional as F

from diffusion_policy_3d.policy.rmd_action_dp3 import RMDActionDP3
from diffusion_policy_3d.rmd_action.adaptive_projection import (
    ObservationBasis, ContinuationNet, encode_action, decode_action, projection_errors)
from diffusion_policy_3d.rmd_action.temporal_ops import temporal_smoothness_loss
from diffusion_policy_3d.rmd_action.value_of_computation import decision_features


class RMDActionV1(RMDActionDP3):
    def __init__(self, *args, v1_representation_weight=1.0,
                 v1_selector_path="", v1_selector_required=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.horizon != 4 or not self.obs_as_global_cond:
            raise ValueError("V1 requires horizon 4 and global observation conditioning")
        if self.noise_scheduler.config.prediction_type != "sample":
            raise ValueError("V1 currently supports x0 prediction only")
        if list(self.rmd_config.custom_timesteps) != [75, 50, 25, 0]:
            raise ValueError("V1 requires the audited [75,50,25,0] schedule")
        self.observation_basis = ObservationBasis(self._rmd_global_condition_dim())
        self.v1_representation_weight = float(v1_representation_weight)
        self.v1_selector_path = str(v1_selector_path)
        self.v1_selector_required = bool(v1_selector_required)
        self._v1_selector = None
        self._v1_schedule_cache = {}
        self._v1_counts = None

    def schedule(self, reference):
        key = (reference.device, reference.dtype)
        if key not in self._v1_schedule_cache:
            alpha_bar = self.noise_scheduler.alphas_cumprod.to(reference)
            times = torch.tensor([75, 50, 25, 0], device=reference.device)
            alpha = alpha_bar[times].sqrt()
            sigma = (1-alpha_bar[times]).sqrt()
            self._v1_schedule_cache[key] = (times, alpha, sigma,
                                          torch.log(alpha.square()/sigma.square()))
        return self._v1_schedule_cache[key]

    def stage(self, sample, index, condition, basis=None):
        times, alpha, sigma, _ = self.schedule(sample)
        network = self.coarse_model if index < 2 else self.model
        raw = network(sample=sample, timestep=times[index], global_cond=condition)
        clean = raw
        scheduler_cfg = self.noise_scheduler.config
        if scheduler_cfg.clip_sample:
            bound = float(scheduler_cfg.clip_sample_range)
            if basis is not None:
                # Orthogonal coefficients are not normalized physical actions.
                bound = basis.abs().sum(dim=1).unsqueeze(-1) * bound
            clean = torch.maximum(torch.minimum(raw, torch.as_tensor(bound, device=raw.device)),
                                  -torch.as_tensor(bound, device=raw.device))
        if index in (0, 2):
            epsilon = (sample-alpha[index]*raw)/sigma[index]
            next_state = alpha[index+1]*clean + sigma[index+1]*epsilon
        else:
            next_state = clean
        return clean, next_state

    def features(self, condition, proposal, fine, phase, coarse, basis):
        logsnr = self.schedule(proposal)[3][0 if phase == 0 else 2]
        features = decision_features(condition, proposal, fine, phase, 1, logsnr)
        features[:, -2] = torch.as_tensor(coarse, device=proposal.device, dtype=proposal.dtype)
        return torch.cat((features, basis.flatten(1)), dim=1)

    def coarse_pair(self, condition, basis, noise):
        one, next_low = self.stage(noise, 0, condition, basis)
        two, _ = self.stage(next_low, 1, condition, basis)
        return decode_action(one, basis), decode_action(two, basis)

    def fine_pair(self, condition, proposal, noise):
        _, alpha, sigma, _ = self.schedule(proposal)
        bridged = alpha[2]*proposal + sigma[2]*noise
        one, next_high = self.stage(bridged, 2, condition)
        two, _ = self.stage(next_high, 3, condition)
        return one, two

    def counterfactuals(self, obs):
        cond_data, _, _, condition = self.build_conditioning(obs)
        basis = self.observation_basis(condition)
        low_noise = torch.randn(cond_data.shape[0], 2, self.action_dim, device=cond_data.device)
        proposals = self.coarse_pair(condition, basis, low_noise)
        noise = torch.randn_like(cond_data)
        routes, features = [], [self.features(condition, proposals[0], None, 0, 1, basis)]
        for c, proposal in enumerate(proposals, 1):
            fine1, fine2 = self.fine_pair(condition, proposal, noise)
            routes.extend((fine1, fine2))
            features.append(self.features(condition, proposal, fine1, 1, c, basis))
        return torch.stack(routes, dim=1), proposals, features, basis

    def sample_fine_training_index(self, batch_size, device):
        return torch.randint(2, (batch_size,), device=device) + 2

    def compute_v1_loss(self, batch):
        target = self.normalizer["action"].normalize(batch["action"])
        _, _, _, condition = self.build_conditioning(batch["obs"])
        basis = self.observation_basis(condition)
        low_target = encode_action(target, basis)
        projected = decode_action(low_target, basis)
        times, alpha, sigma, _ = self.schedule(target)
        batch_size = target.shape[0]
        coarse_idx = torch.randint(2, (batch_size,), device=target.device)
        fine_idx = self.sample_fine_training_index(batch_size, target.device)
        noisy_low = alpha[coarse_idx, None, None]*low_target + sigma[coarse_idx, None, None]*torch.randn_like(low_target)
        predicted_low = self.coarse_model(sample=noisy_low, timestep=times[coarse_idx], global_cond=condition)
        low_loss = F.mse_loss(predicted_low, low_target)
        representation_loss = F.mse_loss(projected, target)
        with torch.no_grad():
            first, second = self.coarse_pair(condition, basis, torch.randn_like(low_target))
            choose_second = torch.rand(batch_size, 1, 1, device=target.device) < 0.5
            proposal = torch.where(choose_second, second, first)
            bridge = alpha[2]*proposal + sigma[2]*torch.randn_like(target)
            _, fine_next = self.stage(bridge, 2, condition)
            fine_input = torch.where((fine_idx == 2)[:, None, None], bridge, fine_next)
        predicted_high = self.model(sample=fine_input, timestep=times[fine_idx], global_cond=condition)
        action_loss = F.mse_loss(predicted_high, target)
        smooth_loss = temporal_smoothness_loss(predicted_high)
        total = (action_loss + self.rmd_config.lambda_low*low_loss +
                 self.v1_representation_weight*representation_loss +
                 self.rmd_config.lambda_smooth*smooth_loss)
        with torch.no_grad():
            fitting, omitted = projection_errors(target, proposal, basis)
            kl_per_dim = 0.5*(alpha[2]/sigma[2]).square()*(fitting+omitted)
            ortho = (basis.transpose(1, 2) @ basis - torch.eye(2, device=target.device)).abs().max()
        values = torch.stack((total.detach(), action_loss.detach(), low_loss.detach(),
                              representation_loss.detach(), fitting.mean(), omitted.mean(),
                              kl_per_dim.mean(), ortho)).cpu().tolist()
        keys = ("rmd_total_loss", "rmd_action_loss", "rmd_low_loss", "v1_representation_loss",
                "v1_coarse_fitting_mse", "v1_omitted_mse", "v1_bridge_kl_per_dim", "v1_orthogonality_max_error")
        return total, dict(zip(keys, values))

    def load_selector(self, reference):
        if self._v1_selector is None:
            payload = torch.load(self.v1_selector_path, map_location="cpu", weights_only=True)
            if payload.get("method") != "v1_expected_action_loss":
                raise ValueError("Not a V1 direct-supervision selector")
            model = ContinuationNet(payload["input_dim"])
            model.load_state_dict(payload["state_dict"])
            self._v1_selector = model.to(reference.device).eval()
            self._v1_feature_mean = payload["feature_mean"].to(reference)
            self._v1_feature_std = payload["feature_std"].to(reference)
        return self._v1_selector

    def continue_decision(self, features):
        model = self.load_selector(features)
        logits = model((features-self._v1_feature_mean)/self._v1_feature_std)
        probability = logits.sigmoid()
        return torch.rand_like(probability) < probability

    def predict_action(self, obs_dict, use_consistency_model=False):
        cond_data, _, _, condition = self.build_conditioning(obs_dict)
        basis = self.observation_basis(condition)
        batch_size = cond_data.shape[0]
        low_noise = cond_data.new_empty(batch_size, 2, self.action_dim).normal_()
        first, next_low = self.stage(low_noise, 0, condition, basis)
        proposal = decode_action(first, basis)
        dynamic = bool(self.v1_selector_path)
        if self.v1_selector_required and not dynamic:
            raise ValueError("V1 evaluation requires a trained selector artifact")
        choose_coarse = (self.continue_decision(self.features(condition, proposal, None, 0, 1, basis))
                         if dynamic else torch.ones(batch_size, device=proposal.device, dtype=torch.bool))
        if bool(choose_coarse.any()):
            second, _ = self.stage(next_low[choose_coarse], 1, condition[choose_coarse], basis[choose_coarse])
            proposal = proposal.clone()
            proposal[choose_coarse] = decode_action(second, basis[choose_coarse])
        _, alpha, sigma, _ = self.schedule(proposal)
        bridge = alpha[2]*proposal + sigma[2]*torch.randn_like(proposal)
        high, next_high = self.stage(bridge, 2, condition)
        coarse_count = 1+choose_coarse.long()
        choose_fine = (self.continue_decision(self.features(condition, proposal, high, 1, coarse_count, basis))
                       if dynamic else torch.ones_like(choose_coarse))
        if bool(choose_fine.any()):
            refined, _ = self.stage(next_high[choose_fine], 3, condition[choose_fine])
            high = high.clone()
            high[choose_fine] = refined
        fine_count = 1+choose_fine.long()
        counts = torch.bincount(2*choose_coarse.long()+choose_fine.long(), minlength=4)
        self._v1_counts = counts if self._v1_counts is None else self._v1_counts+counts
        c, f, cmin, cmax, fmin, fmax = torch.stack((
            coarse_count.float().mean(), fine_count.float().mean(), coarse_count.min(),
            coarse_count.max(), fine_count.min(), fine_count.max())).cpu().tolist()
        self.last_rmd_info = {"coarse_steps": c, "fine_steps": f, "nfe": c+f,
                              "coarse_min": cmin, "coarse_max": cmax,
                              "fine_min": fmin, "fine_max": fmax, "candidate_steps": 4,
                              "v1_selector_enabled": dynamic}
        self.record_rmd_runtime_info(self.last_rmd_info)
        action_pred = self.normalizer["action"].unnormalize(high)
        start = self.n_obs_steps-1
        return {"action": action_pred[:, start:start+self.n_action_steps], "action_pred": action_pred}

    def reset_rmd_runtime_stats(self):
        super().reset_rmd_runtime_stats()
        self._v1_counts = None
