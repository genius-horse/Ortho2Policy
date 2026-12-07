# Reproducing the experiments

## Environment

The core environment is Python 3.8, PyTorch 2.4.1, diffusers 0.23.0,
Hydra 1.2.0, OmegaConf 2.3.0, zarr 2.12.0 and PyTorch3D 0.7.6. Install
PyTorch3D for the selected CUDA/PyTorch build. Simulator experiments also
need the corresponding DP3 Meta-World/Adroit adapters, Gym 0.21, MuJoCo 2.1,
mujoco-py and the Adroit/D4RL dependencies. They are not vendored binaries.
Consult the upstream DP3 installation instructions listed under `third_party/`.

## Simulation

Prepare one task-specific zarr dataset of 10 expert demonstrations. Train a
standard DP3 teacher with `--method dp3`; the released method then initializes
from that teacher's checkpoint, with the encoder and normalizers frozen.
Ortho2Policy uses the deterministic split with seed 0: eight generator episodes
and two reserved episodes. The public entry point preserves the current
mainline loss and the uniform proposal/time choices.

Each generator runs for 3,000 epochs, batch size 128, horizon 4, two observation
frames and three aligned executed actions. Run fine-tuning seeds 0, 1 and 2;
the reported mainline shares the DP3 seed-0 initialization. The imported seed-2
measurement is retained in the results, not reconstructed from old checkpoints.

```bash
python src/ortho2policy_cli.py eval --method ortho2policy \
  --task metaworld_reach --data /path/to/metaworld_reach_expert.zarr \
  --checkpoint /path/to/ortho2policy.ckpt --episodes 200 --device cuda:0 \
  --output experiments/runs/reach_eval
```

Evaluate each of the 53 tasks over 200 episodes. Meta-World uses episode
success; Adroit uses the terminal-history goal score. Average task scores
equally and compute the sample standard deviation over training seeds.
Reference inference latency uses RTX 4090 at batch one. Preserve distinctions
between the established reference timings and input-to-CPU-action timings of
the added baseline reproductions.

## Real robot

The historical evaluated system uses fixed-camera XYZ observations and seven
joint/gripper coordinates. The example NPZs preserve the observation and action
window shapes and are sufficient to inspect the interface, not to retrain the
entire benchmark. New three-view recordings are shown in the media but do not
replace the historical evaluation counts.

The real-robot JSON recipes are templates. Replace `SET_CAMERA_SERIAL` with
the actual fixed camera serial before converting a new dataset, and keep the
same frozen recipe for conversion and training. The reduced NPZ examples do
not contain the complete converted-dataset manifest required for formal training.

The inference server returns actions only and does not issue CAN commands.
Hardware execution requires a separately validated controller, coordinate and
unit agreement, joint/gripper limits, an emergency stop and supervised tests.
Do not run a policy autonomously solely because an offline prediction succeeds.
