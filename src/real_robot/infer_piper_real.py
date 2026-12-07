"""Read a saved observation and export predictions only, without CAN access."""
import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--sample',type=Path,required=True);ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    p=torch.load(args.checkpoint,map_location='cpu')
    if p['format']!='piper_real_policy_v1':raise ValueError('Not a real7D policy export')
    policy=hydra.utils.instantiate(OmegaConf.create(p['policy_config']));policy.load_state_dict(p['state_dicts']['model'],strict=True)
    policy.to(args.device).eval()
    with np.load(args.sample) as z:
        obs={'point_cloud':torch.from_numpy(z['point_cloud'][args.index:args.index+1]).to(args.device),
             'agent_pos':torch.from_numpy(z['state'][args.index:args.index+1]).to(args.device)}
    with torch.no_grad():action=policy.predict_action(obs)['action'].cpu().numpy()[0]
    result={'method':p['method'],'checkpoint_completed_epochs':p['completed_epochs'],'checkpoint_global_step':p['global_step'],
        'dataset_manifest_sha256':p['dataset_manifest_sha256'],
        'action_joints_rad_and_gripper_m':action.tolist(),'joints_deg':(action[:,:6]*180/np.pi).tolist(),
        'gripper_width_mm':(action[:,6]*1000).tolist(),'gripper_out_of_nominal':((action[:,6]<0)|(action[:,6]>.1)).tolist(),
        'sample_hz':20,'nfe':p['nfe'],'hardware_accepted':False,'commands_sent':False}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
