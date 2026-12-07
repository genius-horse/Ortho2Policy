
import os
import ctypes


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


def _preload_mujoco_libraries():
    mujoco_bin = os.environ.get(
        "MUJOCO_BIN",
        os.path.expanduser("~/.mujoco/mujoco210/bin"))
    paths = [
        "/usr/lib/x86_64-linux-gnu/libEGL.so.1",
        "/usr/lib/x86_64-linux-gnu/libGL.so.1",
        "/usr/lib/x86_64-linux-gnu/libOpenGL.so.0",
        os.path.join(mujoco_bin, "libglewegl.so"),
        os.path.join(mujoco_bin, "libmujoco210.so"),
    ]
    for path in paths:
        if os.path.isfile(path):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_preload_mujoco_libraries()

from .metaworld import MetaWorldEnv


def __getattr__(name):
    if name == "AdroitEnv":
        _ensure_mujoco_ld_library_path()
        _preload_mujoco_libraries()
        from .adroit import AdroitEnv
        return AdroitEnv
    if name == "DexArtEnv":
        from .dexart import DexArtEnv
        return DexArtEnv
    raise AttributeError(name)


__all__ = ["MetaWorldEnv", "AdroitEnv", "DexArtEnv"]
