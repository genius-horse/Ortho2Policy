import hashlib
import json
import os
import random
import shutil
import subprocess
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from diffusion_policy_3d.common.environment_replay import (
    restore_environment_replay_bundle,
    save_environment_replay_bundle,
    walk_environment,
)


def _safe_name(value: Any) -> str:
    return str(value).strip().replace("_", "-").replace("/", "-")


def _json_value(value: Any):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.generic)):
        return float(value)
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _unwrap_chain(env):
    chain = []
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        next_env = getattr(current, "env", None)
        if next_env is current:
            break
        current = next_env
    return chain


def _find_video_wrapper(env):
    for item in _unwrap_chain(env):
        if hasattr(item, "configure_paper_capture"):
            return item
    return None


def _find_sim(env):
    for item in reversed(_unwrap_chain(env)):
        direct = getattr(item, "sim", None)
        if direct is not None:
            return direct
        generator = getattr(item, "pc_generator", None)
        if generator is not None and getattr(generator, "sim", None) is not None:
            return generator.sim
        getter = getattr(item, "get_mujoco_sim", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                pass
    return None


def _find_capture_env(env):
    for item in reversed(_unwrap_chain(env)):
        if hasattr(item, "pc_generator") or hasattr(item, "get_robot_state"):
            return item
    return _unwrap_chain(env)[-1]


def _success_from_info(info: Dict[str, Any]) -> bool:
    for key in ("success", "goal_achieved"):
        if key in info:
            values = np.asarray(info[key])
            return bool(values.size and np.max(values) > 0)
    return False


def _inject_stacked_observation(env, stacked_obs: Dict[str, np.ndarray]):
    """Replace the history cached by a project MultiStepWrapper.

    A strict replay restores simulator/task state after the ordinary reset. The
    first policy input must therefore also come from the captured reference
    observation, and the wrapper history must agree with that input before the
    next environment step.
    """
    for item in walk_environment(env):
        if not (
                hasattr(item, "n_obs_steps") and
                hasattr(item, "obs") and
                isinstance(stacked_obs, dict)):
            continue
        single_obs = {
            key: np.asarray(value)[-1].copy()
            for key, value in stacked_obs.items()
        }
        item.obs = deque(
            [single_obs], maxlen=int(getattr(item, "n_obs_steps", 1)) + 1)
        if hasattr(item, "reward"):
            item.reward = []
        if hasattr(item, "done"):
            item.done = []
        if hasattr(item, "info"):
            item.info = defaultdict(
                lambda: deque(
                    maxlen=int(getattr(item, "n_obs_steps", 1)) + 1))
        break


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PaperAssetRolloutCapture:
    """Default-off capture of real observations, simulator state, and frames."""

    def __init__(self, root: str, method: str, task: str, train_seed: int, fps: float):
        self.root = Path(root).expanduser().resolve()
        self.method = method
        self.task = task
        self.train_seed = int(train_seed)
        self.env_seed = int(os.environ.get("RMD_PAPER_ENV_SEED", "0"))
        self.resolution = int(os.environ.get("RMD_PAPER_CAPTURE_RESOLUTION", "1080"))
        self.fps = float(os.environ.get("RMD_PAPER_CAPTURE_FPS", str(fps)))
        self.checkpoint = os.environ.get("RMD_PAPER_CHECKPOINT", "")
        self.config_path = os.environ.get("RMD_PAPER_CONFIG_PATH", "")
        self.command = os.environ.get("RMD_PAPER_CAPTURE_COMMAND", "")
        self.replay_metadata = os.environ.get(
            "RMD_PAPER_REPLAY_METADATA", "").strip()
        self.replay_observation = os.environ.get(
            "RMD_PAPER_REPLAY_OBSERVATION", "").strip()
        self.replay_restore_record: Dict[str, Any] = {}
        self.episode_idx = -1
        self.episode_seed = self.env_seed
        self.control_step = 0
        self.episode_success = False
        self.episode_reward = 0.0
        self.episode_dir: Optional[Path] = None
        self.frame_dir: Optional[Path] = None
        self.video_wrapper = None
        self.records = []
        self._checkpoint_sha256 = os.environ.get(
            "RMD_PAPER_CHECKPOINT_SHA256", "").strip()

    @classmethod
    def from_environment(cls, method: str, task: str, fps: float):
        root = os.environ.get("RMD_PAPER_CAPTURE_DIR", "").strip()
        if not root:
            return None
        return cls(
            root=root,
            method=method,
            task=task,
            train_seed=int(os.environ.get("SEED", "0")),
            fps=fps)

    def _stem(self, episode: int, step: int, content: str) -> str:
        return (
            f"architecture_{_safe_name(self.method)}_{_safe_name(self.task)}"
            f"_trainseed{self.train_seed}_envseed{self.env_seed}"
            f"_ep{episode}_step{step}_{content}")

    def _checkpoint_hash(self):
        if (
                not self._checkpoint_sha256 and self.checkpoint and
                Path(self.checkpoint).is_file()):
            self._checkpoint_sha256 = _sha256(Path(self.checkpoint))
        return self._checkpoint_sha256

    def seed_episode(self, env, policy, episode_idx: int):
        """Seed a targeted capture without changing ordinary evaluation."""
        self.episode_seed = self.env_seed + int(episode_idx)
        random.seed(self.episode_seed)
        np.random.seed(self.episode_seed)
        try:
            import torch
            torch.manual_seed(self.episode_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.episode_seed)
        except Exception:
            pass
        # The project MetaWorld wrapper exposes no-op seed methods, so walk to
        # the actual benchmark environment and seed every compatible layer.
        for item in reversed(list(walk_environment(env))):
            for method_name in ("seed", "set_seed"):
                method = getattr(item, method_name, None)
                if not callable(method):
                    continue
                try:
                    method(self.episode_seed)
                except (TypeError, NotImplementedError):
                    pass

    def prepare_episode_after_reset(self, env, obs):
        """Restore a reference reset state and its exact first observation.

        This is enabled only when both replay environment variables are set.
        Ordinary evaluation and ordinary paper capture are unchanged.
        """
        if not self.replay_metadata and not self.replay_observation:
            self.replay_restore_record = {}
            return obs
        if not self.replay_metadata or not self.replay_observation:
            raise RuntimeError(
                "Strict replay requires both RMD_PAPER_REPLAY_METADATA and "
                "RMD_PAPER_REPLAY_OBSERVATION.")
        metadata_path = Path(self.replay_metadata).expanduser().resolve()
        observation_path = Path(self.replay_observation).expanduser().resolve()
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Replay metadata not found: {metadata_path}")
        if not observation_path.is_file():
            raise FileNotFoundError(
                f"Replay observation not found: {observation_path}")
        restore_record = restore_environment_replay_bundle(
            env=env, metadata_path=metadata_path, verify_hashes=True)
        with np.load(observation_path, allow_pickle=False) as payload:
            restored_obs = {key: payload[key].copy() for key in payload.files}
        missing = {"point_cloud", "agent_pos"}.difference(restored_obs)
        if missing:
            raise RuntimeError(
                f"Replay observation is missing model inputs: {sorted(missing)}")
        _inject_stacked_observation(env, restored_obs)
        self.replay_restore_record = {
            "metadata": str(metadata_path),
            "observation": str(observation_path),
            "restore_record": restore_record,
        }
        return restored_obs

    def _snapshot_environment(self, env):
        arrays = {}
        metadata = {
            "task": self.task,
            "env_seed": self.env_seed,
            "episode_seed": self.episode_seed,
            "capture_note": "State saved immediately after reset; seed-only replay is not assumed.",
        }
        sim = _find_sim(env)
        capture_env = _find_capture_env(env)
        if sim is not None:
            for key in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
                value = getattr(sim.data, key, None)
                if value is not None:
                    arrays[key] = np.asarray(value).copy()
            state_getter = getattr(sim, "get_state", None)
            if callable(state_getter):
                try:
                    state = state_getter()
                    metadata["sim_time"] = float(getattr(state, "time", 0.0))
                    udd_state = getattr(state, "udd_state", None)
                    if udd_state:
                        metadata["udd_state"] = _json_value(udd_state)
                except Exception as exc:
                    metadata["sim_state_error"] = str(exc)
            model = getattr(sim, "model", None)
            if model is not None:
                for key in ("cam_pos", "cam_quat", "cam_fovy", "cam_mat0"):
                    value = getattr(model, key, None)
                    if value is not None:
                        arrays[f"camera_{key}"] = np.asarray(value).copy()
        generator = getattr(capture_env, "pc_generator", None)
        if generator is not None:
            if getattr(generator, "cam_mats", None) is not None:
                arrays["camera_intrinsics"] = np.asarray(generator.cam_mats)
            metadata["camera_names"] = list(getattr(generator, "cam_names", []))
            metadata["point_cloud_image_size"] = [
                int(getattr(generator, "img_width", 0)),
                int(getattr(generator, "img_height", 0)),
            ]
        for key in ("pc_transform", "pc_scale", "pc_offset", "min_bound", "max_bound"):
            value = getattr(capture_env, key, None)
            if value is not None:
                arrays[key] = np.asarray(value)
        metadata["point_cloud_has_rgb_before_model_slice"] = True
        metadata["model_point_cloud_channels"] = ["x", "y", "z"]

        for source_name, source in (
                ("wrapper", capture_env),
                ("task_env", getattr(capture_env, "env", None))):
            if source is None:
                continue
            for key in (
                    "_last_rand_vec", "_target_pos", "goal", "obj_init_pos",
                    "hand_init_pos", "_freeze_rand_vec"):
                if not hasattr(source, key):
                    continue
                value = getattr(source, key)
                if isinstance(value, (np.ndarray, list, tuple)):
                    arrays[f"{source_name}_{key.lstrip('_')}"] = np.asarray(value).copy()
                elif isinstance(value, (bool, int, float, str)):
                    metadata[f"{source_name}_{key.lstrip('_')}"] = value
        return arrays, metadata

    def begin_episode(self, env, obs, policy, episode_idx: int):
        self.episode_idx = int(episode_idx)
        self.control_step = 0
        self.episode_success = False
        self.episode_reward = 0.0
        self.records = []
        benchmark = "adroit" if self.task.startswith("adroit") else "metaworld"
        self.episode_dir = (
            self.root / "01_environment" / benchmark / _safe_name(self.method) /
            _safe_name(self.task) /
            f"trainseed{self.train_seed}_envseed{self.env_seed}_ep{self.episode_idx}")
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        frame_stem = self._stem(self.episode_idx, 0, "raw-frames")
        self.frame_dir = self.root / "06_videos" / "raw" / frame_stem
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.video_wrapper = _find_video_wrapper(env)
        if self.video_wrapper is not None:
            self.video_wrapper.configure_paper_capture(
                frame_dir=self.frame_dir,
                resolution=self.resolution)

        observation_path = self.episode_dir / f"{self._stem(self.episode_idx, 0, 'initial-observation')}.npz"
        observation_arrays = {
            str(key): np.asarray(value).copy()
            for key, value in dict(obs).items()
            if isinstance(value, (np.ndarray, list, tuple))
        }
        np.savez_compressed(observation_path, **observation_arrays)

        initial_frame = self.frame_dir / "frame_000000.png"
        environment_rgb_path = self.episode_dir / f"{self._stem(self.episode_idx, 0, 'environment-rgb')}.png"
        if initial_frame.is_file():
            shutil.copy2(initial_frame, environment_rgb_path)

        arrays, metadata = self._snapshot_environment(env)
        state_path = self.episode_dir / f"{self._stem(self.episode_idx, 0, 'initial-environment-state')}.npz"
        np.savez_compressed(state_path, **arrays)
        replay_prefix = self.episode_dir / self._stem(
            self.episode_idx, 0, "strict-replay-state")
        replay_metadata = save_environment_replay_bundle(
            env=env, output_prefix=replay_prefix)
        metadata.update({
            "method": self.method,
            "train_seed": self.train_seed,
            "episode": self.episode_idx,
            "episode_seed": self.episode_seed,
            "checkpoint_path_internal": self.checkpoint,
            "checkpoint_sha256": self._checkpoint_hash(),
            "config_path": self.config_path,
            "state_array": str(state_path),
            "initial_observation": str(observation_path),
            "initial_environment_rgb": (
                str(environment_rgb_path) if environment_rgb_path.is_file() else ""),
            "strict_replay_metadata": str(replay_prefix.with_suffix(".json")),
            "strict_replay_native_state_available": replay_metadata.get(
                "native_state_available", False),
            "restored_from_reference": bool(self.replay_restore_record),
            "reference_replay": self.replay_restore_record,
        })
        with (self.episode_dir / "episode_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")

    def before_policy(self, policy, obs, control_step: int):
        self.control_step = int(control_step)
        if hasattr(policy, "set_rmd_paper_trace_context"):
            policy.set_rmd_paper_trace_context(
                task=self.task,
                train_seed=self.train_seed,
                env_seed=self.env_seed,
                episode_seed=self.episode_seed,
                episode=self.episode_idx,
                environment_step=self.control_step,
                checkpoint_path_internal=self.checkpoint,
                checkpoint_hash=self._checkpoint_hash(),
                config_path=self.config_path)
        stem = self._stem(self.episode_idx, self.control_step, "model-input")
        point_dir = self.root / "02_model_inputs" / "point_cloud" / _safe_name(self.task)
        state_dir = self.root / "02_model_inputs" / "robot_state" / _safe_name(self.task)
        rgb_dir = self.root / "02_model_inputs" / "rgb_reference" / _safe_name(self.task)
        for directory in (point_dir, state_dir, rgb_dir):
            directory.mkdir(parents=True, exist_ok=True)
        points_history = np.asarray(obs["point_cloud"])
        point_path = point_dir / f"{stem}_pointcloud.npz"
        np.savez_compressed(
            point_path,
            points=points_history[-1, :, :3],
            points_history=points_history[..., :3],
            model_channels=np.asarray(["x", "y", "z"]),
            visualization_color=np.asarray("none"))
        state_history = np.asarray(obs["agent_pos"])
        state_payload = {
            "robot_state": state_history[-1],
            "robot_state_history": state_history,
        }
        if "full_state" in obs:
            state_payload["full_state_history"] = np.asarray(obs["full_state"])
        state_path = state_dir / f"{stem}_robot-state.npz"
        np.savez_compressed(state_path, **state_payload)
        if "image" in obs:
            image = np.asarray(obs["image"])[-1]
            if image.ndim == 3 and image.shape[0] in (1, 3, 4):
                image = image.transpose(1, 2, 0)
            image = np.clip(image, 0, 255).astype(np.uint8)
            rgb_path = rgb_dir / f"{stem}_rgb-reference.png"
            Image.fromarray(image).save(rgb_path, compress_level=1)
        else:
            rgb_path = None
        if "depth" in obs:
            depth_path = self.episode_dir / f"{stem}_depth.npz"
            np.savez_compressed(depth_path, depth_history=np.asarray(obs["depth"]))
        else:
            depth_path = None
        self.records.append({
            "episode": self.episode_idx,
            "environment_step": self.control_step,
            "point_cloud": str(point_path),
            "robot_state": str(state_path),
            "rgb_reference": str(rgb_path) if rgb_path is not None else "",
            "depth": str(depth_path) if depth_path is not None else "",
        })

    def after_step(self, policy, action, reward, done, info, control_step: int):
        success_now = _success_from_info(info)
        self.episode_success = self.episode_success or success_now
        self.episode_reward += float(np.asarray(reward).sum())
        if self.method == "RMDAction":
            action_dir = (
                self.root / "03_rmdaction_pipeline" / "full_traces" /
                _safe_name(self.task))
        else:
            action_dir = (
                self.root / "05_baseline_comparison" / _safe_name(self.method) /
                "action_traces" / _safe_name(self.task))
        action_dir.mkdir(parents=True, exist_ok=True)
        action_path = action_dir / f"{self._stem(self.episode_idx, control_step, 'executed-action')}.npz"
        np.savez_compressed(action_path, executed_action=np.asarray(action))
        rmd_info = getattr(policy, "last_rmd_info", {}) if self.method == "RMDAction" else {}
        action_metadata_path = action_path.with_suffix(".json")
        with action_metadata_path.open("w", encoding="utf-8") as handle:
            json.dump({
                "method": self.method,
                "task": self.task,
                "train_seed": self.train_seed,
                "env_seed": self.env_seed,
                "episode_seed": self.episode_seed,
                "episode": self.episode_idx,
                "environment_step": int(control_step),
                "success_so_far": self.episode_success,
                "checkpoint_path_internal": self.checkpoint,
                "checkpoint_sha256": self._checkpoint_hash(),
                "executed_action_file": str(action_path),
                "rmd_info": _json_value(rmd_info),
            }, handle, indent=2, sort_keys=True)
            handle.write("\n")
        if hasattr(policy, "update_rmd_paper_trace_outcome"):
            policy.update_rmd_paper_trace_outcome(
                success=self.episode_success,
                episode_success_so_far=self.episode_success,
                reward=float(np.asarray(reward).sum()),
                done=bool(np.all(done)),
                executed_action_file=str(action_path))

    def end_episode(self, policy=None):
        if (
                policy is not None and
                hasattr(policy, "finalize_rmd_paper_trace_episode")):
            policy.finalize_rmd_paper_trace_episode(
                episode=self.episode_idx,
                env_seed=self.env_seed,
                success=self.episode_success,
                trajectory_reward=self.episode_reward)
        if self.video_wrapper is not None:
            self.video_wrapper.disable_paper_capture()
        video_dir = self.root / "06_videos" / "supplementary"
        video_dir.mkdir(parents=True, exist_ok=True)
        rollout_kind = (
            "synchronized-rollout"
            if self.replay_restore_record else
            "rollout")
        video_path = video_dir / f"{self._stem(self.episode_idx, 0, rollout_kind)}.mp4"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            try:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = "ffmpeg"
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-framerate", str(self.fps),
            "-i", str(self.frame_dir / "frame_%06d.png"),
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            str(video_path),
        ]
        encoding_error = ""
        if any(self.frame_dir.glob("frame_*.png")):
            try:
                subprocess.run(command, check=True)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                encoding_error = str(exc)
        summary = {
            "method": self.method,
            "task": self.task,
            "train_seed": self.train_seed,
            "env_seed": self.env_seed,
            "episode": self.episode_idx,
            "success": self.episode_success,
            "trajectory_reward": self.episode_reward,
            "raw_frame_dir": str(self.frame_dir),
            "video_file": str(video_path) if video_path.exists() else "",
            "video_encoding_command": " ".join(command),
            "video_encoding_error": encoding_error,
            "capture_command": self.command,
            "checkpoint_path_internal": self.checkpoint,
            "checkpoint_sha256": self._checkpoint_hash(),
            "config_path": self.config_path,
            "control_step_records": self.records,
            "restored_from_reference": bool(self.replay_restore_record),
            "reference_replay": self.replay_restore_record,
            "video_encoding_excluded_from_policy_latency": True,
            "fps": self.fps,
            "capture_resolution": self.resolution,
        }
        summary_path = self.episode_dir / "episode_outcome.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return summary
