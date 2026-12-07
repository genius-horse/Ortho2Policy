"""Small CPU checks of the released mainline, without datasets or robot commands."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn
from diffusion_policy_3d.rmd_action.adaptive_projection import ObservationBasis
from diffusion_policy_3d.policy.ortho2_policy import Ortho2Policy


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.25))
        self.calls = 0

    def forward(self, sample, timestep, global_cond):
        self.calls += 1
        return sample*self.weight + global_cond[:, :1, None]*.01


class MainlineTests(unittest.TestCase):
    def test_orthogonal_error_identity(self):
        torch.manual_seed(0)
        b = ObservationBasis(3)(torch.randn(7, 3))
        a, z = torch.randn(7, 4, 2), torch.randn(7, 2, 2)
        p = b@b.transpose(1, 2)
        torch.testing.assert_close(b.transpose(1, 2)@b, torch.eye(2).expand(7, 2, 2))
        err = (a-b@z).square().sum((1, 2))
        split = (b.transpose(1, 2)@a-z).square().sum((1, 2)) + (a-p@a).square().sum((1, 2))
        torch.testing.assert_close(err, split)

    def test_common_target_loss_identity(self):
        y1, y2, a = torch.randn(3, 4, 7), torch.randn(3, 4, 7), torch.randn(3, 4, 7)
        lhs = ((y1-a).square().mean()+(y2-a).square().mean())/2
        rhs = ((y1+y2)/2-a).square().mean()+(y1-y2).square().mean()/4
        torch.testing.assert_close(lhs, rhs)

    def test_deployment_has_exactly_two_calls(self):
        m=Ortho2Policy.__new__(Ortho2Policy); nn.Module.__init__(m)
        m.coarse_model, m.model = TinyDenoiser(), TinyDenoiser()
        m.observation_basis=ObservationBasis(3)
        m.normalizer={'action':SimpleNamespace(normalize=lambda x:x, unnormalize=lambda x:x)}
        m.noise_scheduler=SimpleNamespace(alphas_cumprod=torch.linspace(.999,.01,100),
            config=SimpleNamespace(clip_sample=True,clip_sample_range=1.))
        m._v1_schedule_cache={}; m._v13_calls=0
        m.action_dim,m.n_obs_steps,m.n_action_steps=2,2,3
        m.build_conditioning=lambda obs:(torch.zeros(1,4,2),None,None,obs['cond'])
        out=m.predict_action({'cond':torch.randn(1,3)})
        self.assertEqual(tuple(out['action'].shape),(1,3,2))
        self.assertEqual((m.coarse_model.calls,m.model.calls),(1,1))
        self.assertTrue(torch.isfinite(out['action']).all())


if __name__ == '__main__':
    unittest.main()
