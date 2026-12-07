# Real-data interface examples

Each task NPZ is a short excerpt of one processed historical demonstration,
not a new or synthetic trajectory. It contains:

- `point_cloud`: float32, `[windows, 2, 512, 3]`, XYZ meters in the fixed camera frame.
- `state`: float32, `[windows, 2, 7]`, six joint angles in radians and gripper opening in meters.
- `action`: float32, `[windows, 4, 7]`, commanded joint targets and gripper opening.
- `relative_time_s`: window timestamps relative to the start of the excerpt.
- `gripper_target_out_of_nominal`: original out-of-range flags, without silent clipping.

The raw target is not replaced with measured feedback. No hostnames, camera
serial numbers, CAN device paths or absolute wall-clock timestamps are included.
The complete raw and processed demonstration datasets and model weights are
not bundled. Existing result CSVs refer to the full experimental protocol,
not to this reduced interface sample.
