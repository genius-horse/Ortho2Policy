import gym
import numpy as np
import os
from pathlib import Path

from PIL import Image
from termcolor import cprint


class SimpleVideoRecordingWrapper(gym.Wrapper):
    def __init__(self, 
            env, 
            mode='rgb_array',
            steps_per_render=1,
        ):
        """
        When file_path is None, don't record.
        """
        super().__init__(env)
        
        self.mode = mode
        self.steps_per_render = steps_per_render
        self.disable_video = os.environ.get(
            "RMD_DISABLE_EVAL_VIDEO", "").lower() in {"1", "true", "yes", "on"}

        self.step_count = 0
        self.paper_capture_frame_dir = None
        self.paper_capture_resolution = 0
        self.paper_capture_frame_index = 0

    def configure_paper_capture(self, frame_dir=None, resolution=1080):
        """Enable lossless per-environment-step frames for a targeted rollout."""
        self.paper_capture_frame_dir = Path(frame_dir) if frame_dir else None
        self.paper_capture_resolution = int(resolution)
        self.paper_capture_frame_index = 0
        if self.paper_capture_frame_dir is not None:
            self.paper_capture_frame_dir.mkdir(parents=True, exist_ok=True)
            self._save_paper_frame()

    def disable_paper_capture(self):
        self.paper_capture_frame_dir = None
        self.paper_capture_resolution = 0
        self.paper_capture_frame_index = 0

    def _paper_frame(self):
        if self.paper_capture_frame_dir is None:
            return None
        if hasattr(self.env, "render_high_res"):
            frame = self.env.render_high_res(
                resolution=self.paper_capture_resolution)
        elif hasattr(self.env, "get_pixels_with_width_height"):
            frame = self.env.get_pixels_with_width_height(
                self.paper_capture_resolution,
                self.paper_capture_resolution)
        else:
            frame = self.env.render(mode=self.mode)
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = frame.transpose(1, 2, 0)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame

    def _save_paper_frame(self):
        frame = self._paper_frame()
        if frame is None:
            return
        path = self.paper_capture_frame_dir / f"frame_{self.paper_capture_frame_index:06d}.png"
        Image.fromarray(frame).save(path, compress_level=1)
        self.paper_capture_frame_index += 1

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)
        self.frames = list()

        if not self.disable_video:
            frame = self.env.render(mode=self.mode)
            assert frame.dtype == np.uint8
            self.frames.append(frame)
        if self.paper_capture_frame_dir is not None:
            self.paper_capture_frame_index = 0
            self._save_paper_frame()
        
        self.step_count = 1
        return obs
    
    def step(self, action):
        result = super().step(action)
        self.step_count += 1
        
        if not self.disable_video:
            frame = self.env.render(mode=self.mode)
            assert frame.dtype == np.uint8
            self.frames.append(frame)
        if self.paper_capture_frame_dir is not None:
            self._save_paper_frame()
        
        return result
    
    def get_video(self):
        if self.disable_video or len(self.frames) == 0:
            return np.zeros((1, 3, 1, 1), dtype=np.uint8)
        video = np.stack(self.frames, axis=0) # (T, H, W, C)
        # to store as mp4 in wandb, we need (T, H, W, C) -> (T, C, H, W)
        video = video.transpose(0, 3, 1, 2)
        return video
