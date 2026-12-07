"""V10 generator training without selectors; direct fixed1+1 deployment."""

import torch
import torch.nn.functional as F

from diffusion_policy_3d.policy.rmd_action_v1 import RMDActionV1
from diffusion_policy_3d.policy.rmd_action_v11 import RMDActionV11
from diffusion_policy_3d.policy.rmd_action_v12 import ACTION_READY_PROTOCOL
from diffusion_policy_3d.rmd_action.adaptive_projection import encode_action, decode_action, projection_errors
from diffusion_policy_3d.rmd_action.temporal_ops import temporal_smoothness_loss

METHODS={"main":"v13_v10_fixed_one_one", "without_fine_endpoint":"v13_without_fine_endpoint",
         "single_coarse_proposal":"v13_single_coarse_proposal"}


class RMDActionV13(RMDActionV1):
    completed_epoch_resume=True
    record_action_ready_latency=True
    one_prediction=RMDActionV11.one_prediction

    def __init__(self,*args,v13_training_variant="main",**kwargs):
        super().__init__(*args,**kwargs)
        if v13_training_variant not in METHODS:
            raise ValueError("Unknown V13 training control")
        if self.v1_selector_path or self.v1_selector_required:
            raise ValueError("V13 has no selector artifacts")
        self.v13_training_variant=v13_training_variant
        self._v13_calls=0

    def compute_v1_loss(self,batch):
        if self.v13_training_variant=="main":
            return super().compute_v1_loss(batch)
        # Keep V10's random draws and detached continuation construction in
        # both controls. Only the selected training proposal/time changes.
        target=self.normalizer["action"].normalize(batch["action"])
        _,_,_,condition=self.build_conditioning(batch["obs"])
        basis=self.observation_basis(condition)
        low_target=encode_action(target,basis)
        projected=decode_action(low_target,basis)
        times,alpha,sigma,_=self.schedule(target)
        coarse_idx=torch.randint(2,(len(target),),device=target.device)
        fine_idx=torch.randint(2,(len(target),),device=target.device)+2
        noisy_low=alpha[coarse_idx,None,None]*low_target+sigma[coarse_idx,None,None]*torch.randn_like(low_target)
        predicted_low=self.coarse_model(sample=noisy_low,timestep=times[coarse_idx],global_cond=condition)
        low_loss=F.mse_loss(predicted_low,low_target)
        representation_loss=F.mse_loss(projected,target)
        with torch.no_grad():
            first,second=self.coarse_pair(condition,basis,torch.randn_like(low_target))
            choose_second=torch.rand(len(target),1,1,device=target.device)<.5
            proposal=torch.where(choose_second,second,first)
            if self.v13_training_variant=="single_coarse_proposal":
                proposal=first
            bridge=alpha[2]*proposal+sigma[2]*torch.randn_like(target)
            _,fine_next=self.stage(bridge,2,condition)
            if self.v13_training_variant=="without_fine_endpoint":
                fine_idx=torch.full_like(fine_idx,2)
            fine_input=torch.where((fine_idx==2)[:,None,None],bridge,fine_next)
        predicted=self.model(sample=fine_input,timestep=times[fine_idx],global_cond=condition)
        action_loss=F.mse_loss(predicted,target)
        total=(action_loss+self.rmd_config.lambda_low*low_loss+
            self.v1_representation_weight*representation_loss+
            self.rmd_config.lambda_smooth*temporal_smoothness_loss(predicted))
        with torch.no_grad():
            fitting,omitted=projection_errors(target,proposal,basis)
            kl=.5*(alpha[2]/sigma[2]).square()*(fitting+omitted)
            ortho=(basis.transpose(1,2)@basis-torch.eye(2,device=target.device)).abs().max()
            values=torch.stack((total.detach(),action_loss.detach(),low_loss.detach(),representation_loss.detach(),
                fitting.mean(),omitted.mean(),kl.mean(),ortho)).cpu().tolist()
        keys=("rmd_total_loss","rmd_action_loss","rmd_low_loss","v1_representation_loss",
            "v1_coarse_fitting_mse","v1_omitted_mse","v1_bridge_kl_per_dim","v1_orthogonality_max_error")
        return total,dict(zip(keys,values))

    @torch.no_grad()
    def predict_action(self,obs_dict,use_consistency_model=False):
        cond_data,_,_,condition=self.build_conditioning(obs_dict)
        basis=self.observation_basis(condition)
        low_noise=cond_data.new_empty(len(cond_data),2,self.action_dim).normal_()
        proposal=decode_action(self.one_prediction(low_noise,0,condition,basis),basis)
        _,alpha,sigma,_=self.schedule(proposal)
        # Preserve V10's proposal-layout RNG assignment, not V12's new layout.
        bridge=alpha[2]*proposal+sigma[2]*torch.randn_like(proposal)
        high=self.one_prediction(bridge,2,condition)
        self._v13_calls+=len(cond_data)
        self.last_rmd_info=dict(coarse_steps=1,fine_steps=1,nfe=2,candidate_steps=2,selector_enabled=False)
        action_pred=self.normalizer["action"].unnormalize(high)
        start=self.n_obs_steps-1
        return dict(action=action_pred[:,start:start+self.n_action_steps],action_pred=action_pred)

    def reset_rmd_runtime_stats(self):
        super().reset_rmd_runtime_stats()
        self._v13_calls=0
