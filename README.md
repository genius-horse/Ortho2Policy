# Ortho2Policy

**Two-Step 3D Manipulation through Orthogonal Coarse-to-Fine Generation**

Ortho2Policy generates a compact action proposal in an observation-conditioned
orthogonal temporal basis, bridges it with schedule-defined Gaussian noise,
and corrects the action in full space. Multi-proposal training uses a common
demonstration target. Deployment uses exactly one coarse and one fine call.

![Method overview](media/framework.png)

![Four real-world tasks](media/four_tasks.gif)

[Watch the four-task video](media/four_tasks.mp4). These are recorded task
examples, not the trials used to compute policy success rates. The first three
use the new collection; drawer closing uses the previous collection.

## Results

| Benchmark | Ortho2Policy | DP3 |
| --- | ---: | ---: |
| 53-task simulation success | 77.42% | 74.19% |
| Simulation reference latency, RTX 4090 | 3.77 ms | 40.26 ms |
| Four real tasks, 80 trials per method | 74/80 | 56/80 |
| Mean task-level real forward P50 | 6.28 ms | 41.43 ms |

Simulation results average three fine-tuning seeds sharing the DP3 seed-0
initialization. The real latency row averages four task-level medians. Measured
tables and per-task results are in `experiments/results/`.

## Start

Use Python 3.8 with PyTorch 2.4.1 and the dependencies in `requirements.txt`.
Install simulator dependencies separately as described in
[Reproducing](paper/REPRODUCING.md), then install this code:

```bash
pip install -r requirements.txt
pip install -e src
PYTHONPATH=src python -m unittest discover -s src/tests -p test_public_mainline.py
```

Inspect a resolved configuration without training:

```bash
python src/ortho2policy_cli.py train --task metaworld_reach \
  --data /path/to/metaworld_reach_expert.zarr --config-only
```

Train from a task-specific DP3 checkpoint:

```bash
python src/ortho2policy_cli.py train --task metaworld_reach \
  --data /path/to/metaworld_reach_expert.zarr \
  --teacher /path/to/dp3_seed0.ckpt --seed 0 --device cuda:0 \
  --output experiments/runs/reach_seed0
```

The checkpoint is an external input, not included in this snapshot. The data
folder contains representative real-data examples and measured tables, not
the complete demonstration corpus. See [the data guide](experiments/data/README.md).

## Layout

- `src/`: model, training/evaluation entry point, data and environment adapters.
- `configs/`: public method settings.
- `paper/`: [reproduction guide](paper/REPRODUCING.md) and [video notes](paper/MEDIA.md).
- `experiments/`: measured results, examples and run destinations.
- `third_party/`: upstream dependency notes and license notices.
- `media/`: four individual clips, a four-task mosaic and a README preview.

The implementation retains some `rmd_action_*` Python names for checkpoint
compatibility. Inference uses one coarse call and one fine call.
