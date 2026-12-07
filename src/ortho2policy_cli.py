"""Portable train/eval entry point; no host queues or automatic GPU selection."""
import argparse
from pathlib import Path


def configuration(args):
    import hydra
    from omegaconf import OmegaConf, open_dict

    root = Path(__file__).resolve().parent
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with hydra.initialize_config_dir(config_dir=str(root/'diffusion_policy_3d/config'), version_base=None):
        cfg = hydra.compose(config_name='ortho2policy' if args.method == 'ortho2policy' else 'dp3',
                            overrides=['task='+args.task])
    with open_dict(cfg):
        cfg.training.seed = args.seed
        cfg.training.device = args.device
        cfg.training.num_epochs = 3000
        cfg.training.resume = args.resume
        cfg.logging.mode = 'disabled'
        cfg.dataloader.batch_size = cfg.val_dataloader.batch_size = 128
        cfg.task.dataset.zarr_path = str(Path(args.data).resolve())
        cfg.task.env_runner.eval_episodes = args.episodes
        if args.method == 'ortho2policy':
            for key in ('v10_selector_path', 'v10_selector_required', 'v10_force_path'):
                cfg.policy.pop(key, None)
            cfg.teacher_ckpt_path = str(Path(args.teacher).resolve()) if args.teacher else None
            spec = OmegaConf.to_container(cfg.task.dataset, resolve=True)
            spec['val_ratio'] = 0.
            cfg.task.dataset = dict(_target_='diffusion_policy_3d.dataset.v10_episode_dataset.V10EpisodeDataset',
                                    _recursive_=False, dataset_spec=spec, split='generator', split_seed=0)
        if args.mode == 'eval':
            cfg.eval_checkpoint_path = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
        elif args.method == 'ortho2policy':
            cfg.task.env_runner = None
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'eval'])
    p.add_argument('--method', choices=['dp3', 'ortho2policy'], default='ortho2policy')
    p.add_argument('--task', default='metaworld_reach')
    p.add_argument('--data', required=True)
    p.add_argument('--output', default='experiments/runs/ortho2policy')
    p.add_argument('--teacher')
    p.add_argument('--checkpoint')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--config-only', action='store_true')
    a = p.parse_args()
    cfg = configuration(a)
    if a.config_only:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    if not Path(a.data).exists():
        p.error('--data must point to the task demonstration dataset')
    if a.mode == 'train' and a.method == 'ortho2policy' and not (a.teacher and Path(a.teacher).is_file()):
        p.error('Ortho2Policy training requires --teacher with a trained DP3 checkpoint')
    if a.mode == 'eval' and not (a.checkpoint and Path(a.checkpoint).is_file()):
        p.error('evaluation requires --checkpoint')
    if a.method == 'ortho2policy':
        from train_rmd_action import TrainRMDActionWorkspace
        workspace = TrainRMDActionWorkspace(cfg, output_dir=str(Path(a.output).resolve()))
    else:
        from train import TrainDP3Workspace
        workspace = TrainDP3Workspace(cfg, output_dir=str(Path(a.output).resolve()))
    getattr(workspace, 'run' if a.mode == 'train' else 'eval')()


if __name__ == '__main__':
    main()
