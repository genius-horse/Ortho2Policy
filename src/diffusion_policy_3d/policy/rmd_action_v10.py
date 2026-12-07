"""V10: one projected diffusion policy with supervised coarse/fine continuation."""

import torch

from diffusion_policy_3d.policy.rmd_action_v1 import RMDActionV1
from diffusion_policy_3d.rmd_action.adaptive_projection import ContinuationNet, decode_action

METHOD = "v10_projected_sequential_risk"


class RMDActionV10(RMDActionV1):
    completed_epoch_resume = True
    selector_method = METHOD

    def __init__(self, *args, v10_selector_path="", v10_selector_required=False,
                 v10_force_path="", **kwargs):
        super().__init__(*args, **kwargs)
        self.v10_selector_path = str(v10_selector_path)
        self.v10_selector_required = bool(v10_selector_required)
        self.v10_force_path = str(v10_force_path)
        self._v10_heads = None
        self._v10_counts = None

    def load_heads(self, reference):
        if self._v10_heads is None:
            payload = torch.load(self.v10_selector_path, map_location="cpu", weights_only=True)
            if payload["method"] != self.selector_method or not payload["complete"]:
                raise ValueError("V10 requires its own completed sequential selector")
            self._v10_heads = {}
            for phase in ("fine", "coarse"):
                record = payload[phase]
                head = ContinuationNet(record["input_dim"])
                head.load_state_dict(record["state_dict"])
                self._v10_heads[phase] = (head.to(reference.device).eval(),
                    record["feature_mean"].to(reference), record["feature_std"].to(reference))
        return self._v10_heads

    def choose(self, features, phase):
        head, mean, std = self.load_heads(features)[phase]
        return head((features - mean) / std) > 0

    @torch.no_grad()
    def predict_action(self, obs_dict, use_consistency_model=False):
        cond_data, _, _, condition = self.build_conditioning(obs_dict)
        basis = self.observation_basis(condition)
        low_noise = cond_data.new_empty(len(cond_data), 2, self.action_dim).normal_()
        first, next_low = self.stage(low_noise, 0, condition, basis)
        proposal = decode_action(first, basis)
        forced = self.v10_force_path
        if forced and forced not in ("1+1", "1+2", "2+1", "2+2"):
            raise ValueError("Unknown fixed V10 path")
        dynamic = bool(self.v10_selector_path) and not forced
        if self.v10_selector_required and not self.v10_selector_path:
            raise ValueError("A formal V10 evaluation requires completed selector weights")
        coarse = (self.choose(self.features(condition, proposal, None, 0, 1, basis), "coarse")
            if dynamic else torch.full((len(proposal),), not forced or forced[0] == "2",
                                      device=proposal.device, dtype=torch.bool))
        if bool(coarse.any()):
            second, _ = self.stage(next_low[coarse], 1, condition[coarse], basis[coarse])
            proposal = proposal.clone()
            proposal[coarse] = decode_action(second, basis[coarse])
        _, alpha, sigma, _ = self.schedule(proposal)
        bridge = alpha[2] * proposal + sigma[2] * torch.randn_like(proposal)
        fine_one, next_high = self.stage(bridge, 2, condition)
        fine = (self.choose(self.features(condition, proposal, fine_one, 1, 1 + coarse.long(), basis), "fine")
            if dynamic else torch.full_like(coarse, not forced or forced[-1] == "2"))
        high = fine_one
        if bool(fine.any()):
            refined, _ = self.stage(next_high[fine], 3, condition[fine])
            high = high.clone()
            high[fine] = refined
        counts = torch.bincount(2 * coarse.long() + fine.long(), minlength=4)
        self._v10_counts = counts if self._v10_counts is None else self._v10_counts + counts
        # Aggregate route counts on device; transfer only after the rollout.
        self.last_rmd_info = {"candidate_steps": 4, "v10_selector_enabled": dynamic}
        action_pred = self.normalizer["action"].unnormalize(high)
        start = self.n_obs_steps - 1
        return {"action": action_pred[:, start:start + self.n_action_steps], "action_pred": action_pred}

    def reset_rmd_runtime_stats(self):
        super().reset_rmd_runtime_stats()
        self._v10_counts = None
