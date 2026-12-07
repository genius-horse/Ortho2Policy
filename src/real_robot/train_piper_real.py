"""Full offline DP3/Ortho2Policy training using unchanged policy objectives.

There is no CAN/device access in this entry point. Robot acceptance is separate.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy_3d.dataset.piper_demonstration_dataset import PiperDemonstrationDataset
from diffusion_policy_3d.model.common.lr_scheduler import get_scheduler
from diffusion_policy_3d.model.diffusion.ema_model import EMAModel

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_torch(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: torch.save(value,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(str(path.parent),os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def make_config(method):
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    with initialize_config_dir(version_base=None,config_dir=str(ROOT/'src/diffusion_policy_3d/config')):
        cfg=compose(config_name='dp3' if method=='dp3' else 'dp3_rmd_action_v13')
    cfg.task.shape_meta.obs.agent_pos.shape=[7]; cfg.task.shape_meta.action.shape=[7]
    return cfg


def to_device(batch,device):
    return {'obs':{k:v.to(device,non_blocking=True) for k,v in batch['obs'].items()},'action':batch['action'].to(device,non_blocking=True)}


def loss_for(model,batch,method):
    return model.compute_loss(batch) if method=='dp3' else model.compute_v1_loss(batch)


@torch.no_grad()
def evaluate(model,dataset,method,device,full_predictions=False):
    model.eval(); total=0.; count=0; sq=np.zeros(7); pred_count=0
    # The same held-out observations/noise are used for every checkpoint.
    selected=set(np.linspace(0,len(dataset)-1,min(128,len(dataset))).astype(int).tolist())
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(143); torch.cuda.manual_seed_all(143)
        loader=DataLoader(dataset,batch_size=128,shuffle=False,num_workers=0)
        offset=0
        for batch in loader:
            batch=to_device(batch,device); loss,_=loss_for(model,batch,method)
            if not torch.isfinite(loss): raise ValueError('Nonfinite validation loss')
            n=len(batch['action']); total+=float(loss)*n; count+=n
            chosen=list(range(n)) if full_predictions else [i for i in range(n) if offset+i in selected]
            if chosen:
                obs={k:v[chosen] for k,v in batch['obs'].items()}
                result=model.predict_action(obs)['action']
                if result.shape!=(len(chosen),3,7) or not torch.isfinite(result).all(): raise ValueError('Invalid action output')
                error=(result-batch['action'][chosen,1:4]).square().sum((0,1)).cpu().numpy()
                sq+=error; pred_count+=len(chosen)*3
            offset+=n
    rmse=np.sqrt(sq/pred_count)
    return {'loss':total/count,'loss_windows':count,'prediction_windows':pred_count//3,
        'joint_rmse_deg':(rmse[:6]*180/math.pi).tolist(),'gripper_rmse_mm':float(rmse[6]*1000),
        'selection_metric':'physical action MSE scaled by train action standard deviations',
        'rmse_physical':rmse.tolist(),'rollout_success_not_measured':True}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method',choices=['dp3','ortho2policy'],required=True)
    ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--teacher',type=Path); ap.add_argument('--stop-after-updates',type=int)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/piper_cube_real.json')
    args=ap.parse_args(); recipe=json.loads(args.config.read_text())
    if json.loads((args.dataset/'manifest.json').read_text())['config']!=recipe:
        raise ValueError('Training recipe must match the frozen converted dataset')
    out=args.output.resolve(); allowed=(ROOT/'experiments/checkpoints/real_world').resolve()
    if allowed not in out.parents: raise ValueError('Output outside real checkpoint ownership')
    out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available(): raise RuntimeError('Formal training requires the assigned CUDA card')
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False
    device=torch.device('cuda:0'); seed=recipe['training_seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    train=PiperDemonstrationDataset(args.dataset); val=train.get_validation_dataset()
    manifest_sha=digest(args.dataset/'manifest.json')
    cfg=make_config(args.method); model=hydra.utils.instantiate(cfg.policy)
    model.set_normalizer(train.get_normalizer())
    teacher_sha=None
    if args.method=='ortho2policy':
        if not args.teacher: raise ValueError('Real7D trained DP3 source required')
        source=torch.load(args.teacher,map_location='cpu')
        if source['method']!='dp3' or source['dataset_manifest_sha256']!=manifest_sha or source['completed_epochs']!=recipe['epochs_dp3']:
            raise ValueError('Teacher must be completed DP3 on this exact real dataset')
        model.load_state_dict(source['state_dicts']['model'],strict=False)
        model.initialize_coarse_from_fine(); model.obs_encoder.requires_grad_(False)
        teacher_sha=digest(args.teacher)
    model.normalizer.requires_grad_(False)
    ema_model=copy.deepcopy(model) if args.method=='dp3' else None
    model.to(device)
    if ema_model is not None: ema_model.to(device)
    ema=hydra.utils.instantiate(cfg.ema,model=ema_model) if ema_model is not None else None
    optimizer=hydra.utils.instantiate(cfg.optimizer,params=[p for p in model.parameters() if p.requires_grad])
    epochs=recipe['epochs_'+args.method]; batch_size=recipe['batch_size']; steps_per_epoch=math.ceil(len(train)/batch_size)
    scheduler=get_scheduler('cosine',optimizer=optimizer,num_warmup_steps=500,num_training_steps=steps_per_epoch*epochs,last_epoch=-1)
    contract={'method':args.method,'dataset_manifest_sha256':manifest_sha,'recipe':recipe,
        'teacher_sha256':teacher_sha,'policy':OmegaConf.to_container(cfg.policy,resolve=True),
        'training_code_sha256':digest(__file__),'dataset_code_sha256':digest(ROOT/'src/diffusion_policy_3d/dataset/piper_demonstration_dataset.py')}
    contract_hash=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    latest=out/'latest.pt'; epoch=0; batch_start=0; global_step=0; best=float('inf'); stopped=[False]
    if latest.exists():
        saved=torch.load(latest,map_location='cpu')
        if saved['contract_hash']!=contract_hash: raise ValueError('Resume recipe/code/data changed')
        model.load_state_dict(saved['model']);model.to(device)
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        if ema:
            ema_model.load_state_dict(saved['ema']);ema_model.to(device);ema.optimization_step=saved['ema_step']
        epoch=saved['epoch'];batch_start=saved['batch_start'];global_step=saved['global_step'];best=saved['best']
        random.setstate(saved['rng_python']);np.random.set_state(saved['rng_numpy']);torch.set_rng_state(saved['rng_torch']);torch.cuda.set_rng_state(saved['rng_cuda'])
        del saved
    for signum in (signal.SIGTERM,signal.SIGINT): signal.signal(signum,lambda *_:stopped.__setitem__(0,True))
    atomic_json(out/'contract.json',dict(contract,contract_hash=contract_hash))
    gpu=torch.cuda.get_device_name(0); times=[]; invocation_updates=0; start=time.monotonic()
    scale=np.maximum(train.data['action'].std(axis=(0,1)),1e-6)

    def export(path,completed_epochs):
        policy=ema_model if ema_model is not None else model
        atomic_torch(path,{'format':'piper_real_policy_v1','method':args.method,'state_dicts':{'model':policy.state_dict()},
            'policy_config':OmegaConf.to_container(cfg.policy,resolve=True),'completed_epochs':completed_epochs,
            'global_step':global_step,'dataset_manifest_sha256':manifest_sha,'recipe':recipe,'hardware_accepted':False,
            'teacher_sha256':teacher_sha,'nfe':10 if args.method=='dp3' else 2})

    def save():
        atomic_torch(latest,{'contract_hash':contract_hash,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'scheduler':scheduler.state_dict(),'ema':ema_model.state_dict() if ema else None,'ema_step':ema.optimization_step if ema else None,
            'epoch':epoch,'batch_start':batch_start,'global_step':global_step,'best':best,
            'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state()})

    def status(state,**extra):
        median=float(np.median(times[-50:])) if times else None
        value=dict(state=state,method=args.method,epoch=epoch,total_epochs=epochs,global_step=global_step,
            steps_per_epoch=steps_per_epoch,train_windows=len(train),validation_windows=len(val),batch_size=batch_size,
            gpu=gpu,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),time=time.time(),
            step_seconds_median=median,remaining_training_seconds=(epochs*steps_per_epoch-global_step)*median if median else None,
            peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30,hardware_accepted=False,**extra)
        atomic_json(out/'status.json',value);print(json.dumps(value),flush=True)

    status('starting')
    while epoch<epochs:
        model.train()
        if args.method=='ortho2policy':model.obs_encoder.eval()
        generator=torch.Generator().manual_seed(seed+epoch)
        loader=DataLoader(train,batch_size=batch_size,shuffle=True,generator=generator,num_workers=0,pin_memory=True)
        losses=[]
        for j,batch in enumerate(loader):
            if j<batch_start:continue
            tick=time.monotonic(); batch=to_device(batch,device)
            optimizer.zero_grad(set_to_none=True);loss,metrics=loss_for(model,batch,args.method)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf') if args.method=='dp3' else float(cfg.training.max_grad_norm),error_if_nonfinite=True)
            optimizer.step();scheduler.step()
            if ema:ema.step(model)
            torch.cuda.synchronize();times.append(time.monotonic()-tick);losses.append(float(loss))
            global_step+=1;invocation_updates+=1;batch_start=j+1
            if global_step%20==0 or global_step==1:status('training',loss=float(loss))
            if args.stop_after_updates and invocation_updates>=args.stop_after_updates:stopped[0]=True
            if stopped[0]:
                save();status('paused_checkpoint_saved',loss=float(loss));return
        epoch+=1;batch_start=0
        if epoch%recipe['validation_every_epochs']==0 or epoch==epochs:
            policy=ema_model if ema else model
            report=evaluate(policy,val,args.method,device)
            risk=float(np.mean((np.asarray(report['rmse_physical'])/scale)**2))
            report.update(epoch=epoch,global_step=global_step,dimension_balanced_mse=risk)
            with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
            if risk<best:best=risk;export(out/'best.pt',epoch)
        if epoch%recipe['checkpoint_every_epochs']==0 or epoch==epochs:save()
        if epoch%5==0 or epoch==1:status('training',epoch_mean_loss=float(np.mean(losses)))
    export(out/'final.pt',epochs)
    policy=ema_model if ema else model
    for split in ('validation','test'):
        dataset=val if split=='validation' else PiperDemonstrationDataset(args.dataset,'test')
        report=evaluate(policy,dataset,args.method,device,full_predictions=True)
        atomic_json(out/(split+'_final.json'),report)
    atomic_json(out/'complete.json',{'complete':True,'method':args.method,'epochs':epochs,'global_step':global_step,
        'final_sha256':digest(out/'final.pt'),'best_sha256':digest(out/'best.pt'),'dataset_manifest_sha256':manifest_sha,
        'elapsed_this_invocation_seconds':time.monotonic()-start,'hardware_accepted':False})
    status('complete')


if __name__=='__main__':main()
