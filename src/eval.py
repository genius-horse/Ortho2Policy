if __name__ == "__main__":
    import sys
    import os
    import pathlib

    __file__ = str(pathlib.Path(__file__).resolve())
    ROOT_DIR = str(pathlib.Path(__file__).parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os


def _ensure_mujoco_ld_library_path():
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [path for path in current.split(":") if path]
    wanted = [
        os.environ.get(
            "MUJOCO_BIN",
            os.path.expanduser("~/.mujoco/mujoco210/bin")),
        os.path.expanduser(
            "~/miniconda3/envs/sdm/lib/python3.8/site-packages/nvidia/nvjitlink/lib"),
        "/usr/lib/nvidia",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-12.0/lib64",
    ]
    for path in reversed(wanted):
        if os.path.isdir(path) and path not in parts:
            parts.insert(0, path)
    os.environ["LD_LIBRARY_PATH"] = ":".join(parts)


_ensure_mujoco_ld_library_path()

import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from train import TrainDP3Workspace

OmegaConf.register_new_resolver("eval", eval, replace=True)
    

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'diffusion_policy_3d', 'config'))
)
def main(cfg):
    workspace = TrainDP3Workspace(cfg)
    workspace.eval()

if __name__ == "__main__":
    main()
