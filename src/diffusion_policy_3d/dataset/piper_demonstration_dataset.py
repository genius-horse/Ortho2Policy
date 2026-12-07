"""Full real-demonstration windows, with source-episode splits and train-only stats."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer


class PiperDemonstrationDataset(BaseDataset):
    def __init__(self,dataset_dir,split='train'):
        self.path=Path(dataset_dir); self.split=split
        self.manifest=json.loads((self.path/'manifest.json').read_text())
        if self.manifest['schema']!='piper_real_candidate_v1': raise ValueError('Wrong dataset schema')
        if split not in ('train','validation','test'): raise ValueError('Unknown split')
        rows=self.manifest['episodes']; ids=[r['episode'] for r in rows]
        if len(set(ids))!=len(ids): raise ValueError('Repeated source episode')
        self.episodes=[r for r in rows if r['split']==split]
        if not self.episodes: raise ValueError('Empty split')
        chunks=[]
        for r in self.episodes:
            p=self.path/r['derived_file']
            if hashlib.sha256(p.read_bytes()).hexdigest()!=r['derived_sha256']: raise ValueError('Derived hash differs')
            with np.load(p) as z: chunks.append({k:z[k].copy() for k in ('point_cloud','state','action')})
        self.data={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
        n=len(self.data['action'])
        expected={'action':(n,4,7),'state':(n,2,7),'point_cloud':(n,2,512,3)}
        if any(v.shape!=expected[k] or not np.isfinite(v).all() for k,v in self.data.items()): raise ValueError('Bad sample shapes/values')

    def __len__(self): return len(self.data['action'])
    def __getitem__(self,index):
        return {'obs':{'agent_pos':torch.from_numpy(self.data['state'][index]),'point_cloud':torch.from_numpy(self.data['point_cloud'][index])},'action':torch.from_numpy(self.data['action'][index])}
    def get_validation_dataset(self): return type(self)(self.path,'validation')
    def get_normalizer(self):
        if self.split!='train': raise ValueError('Normalizer must be fitted on train episodes only')
        norm=LinearNormalizer(); norm.fit(data={'agent_pos':self.data['state'],'point_cloud':self.data['point_cloud'],'action':self.data['action']},last_n_dims=1,mode='limits')
        return norm
