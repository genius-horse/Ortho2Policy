import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


_CHILD_ATTRIBUTES = ("env", "_env")
_MODEL_ARRAYS = (
    "body_pos",
    "body_quat",
    "site_pos",
    "site_quat",
    "geom_pos",
    "geom_quat",
    "eq_data",
    "cam_pos",
    "cam_quat",
    "cam_fovy",
)
_TASK_ATTRIBUTES = (
    "_last_rand_vec",
    "_target_pos",
    "goal",
    "obj_init_pos",
    "obj_init_qpos",
    "hand_init_pos",
    "_freeze_rand_vec",
)


def _safe_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(value))
    return text.strip("-") or "unknown"


def walk_environment(env) -> Iterable[Any]:
    """Walk Gym and project wrappers without assuming one wrapper convention."""
    queue = [env]
    seen = set()
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attribute in _CHILD_ATTRIBUTES:
            child = getattr(current, attribute, None)
            if child is not None and child is not current:
                queue.append(child)


def _find_callable(env, name: str):
    for item in reversed(list(walk_environment(env))):
        value = getattr(item, name, None)
        if callable(value):
            return item, value
    return None, None


def _find_sim(env):
    for item in reversed(list(walk_environment(env))):
        sim = getattr(item, "sim", None)
        if sim is not None:
            return sim
        getter = getattr(item, "get_mujoco_sim", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                pass
        generator = getattr(item, "pc_generator", None)
        if generator is not None and getattr(generator, "sim", None) is not None:
            return generator.sim
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_or_scalar(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (list, tuple)):
        return np.asarray(value).copy()
    if isinstance(value, (bool, int, float, str)):
        return value
    return None


def save_environment_replay_bundle(env, output_prefix: Path) -> Dict[str, Any]:
    """Save a trusted, internal bundle capable of exact same-task replay.

    The pickle contains the environment's native ``get_env_state`` object.
    The NPZ independently stores mutable MuJoCo model arrays and task
    randomization attributes so target/body placements are restored as well as
    qpos/qvel. Pickles must only be loaded from this trusted experiment tree.
    """
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pickle_path = output_prefix.with_suffix(".pkl")
    arrays_path = output_prefix.with_suffix(".npz")
    metadata_path = output_prefix.with_suffix(".json")

    metadata: Dict[str, Any] = {
        "schema_version": 1,
        "trusted_internal_pickle": True,
        "strict_replay_scope": "same task and compatible MuJoCo/MetaWorld/Adroit code",
    }
    state_owner, state_getter = _find_callable(env, "get_env_state")
    if state_getter is None:
        metadata["native_state_available"] = False
        metadata["native_state_error"] = "No get_env_state method found in wrapper graph."
    else:
        try:
            state = state_getter()
            with pickle_path.open("wb") as handle:
                pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            metadata.update({
                "native_state_available": True,
                "native_state_owner": (
                    f"{state_owner.__class__.__module__}."
                    f"{state_owner.__class__.__name__}"),
                "native_state_pickle": str(pickle_path),
                "native_state_pickle_sha256": _sha256(pickle_path),
            })
        except Exception as exc:
            metadata["native_state_available"] = False
            metadata["native_state_error"] = repr(exc)

    arrays: Dict[str, np.ndarray] = {}
    sim = _find_sim(env)
    if sim is not None:
        model = getattr(sim, "model", None)
        if model is not None:
            for name in _MODEL_ARRAYS:
                value = getattr(model, name, None)
                if value is not None:
                    arrays[f"model__{name}"] = np.asarray(value).copy()
        data = getattr(sim, "data", None)
        if data is not None:
            for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
                value = getattr(data, name, None)
                if value is not None:
                    arrays[f"data__{name}"] = np.asarray(value).copy()

    attribute_owners = {}
    canonical_attributes = {}
    for index, item in enumerate(walk_environment(env)):
        owner_name = _safe_name(
            f"{item.__class__.__module__}.{item.__class__.__name__}")
        for name in _TASK_ATTRIBUTES:
            if not hasattr(item, name):
                continue
            value = _array_or_scalar(getattr(item, name))
            if isinstance(value, np.ndarray):
                key = f"attribute__{index}__{owner_name}__{name}"
                arrays[key] = value
                attribute_owners[key] = {
                    "wrapper_index": index,
                    "class": owner_name,
                    "attribute": name,
                    "kind": "array",
                }
                canonical_attributes[name] = value.copy()
            elif value is not None:
                key = f"attribute__{index}__{owner_name}__{name}"
                attribute_owners[key] = {
                    "wrapper_index": index,
                    "class": owner_name,
                    "attribute": name,
                    "kind": "scalar",
                    "value": value,
                }
                if isinstance(value, (bool, int, float)):
                    canonical_attributes[name] = np.asarray(value)

    for name, value in canonical_attributes.items():
        arrays[f"task_canonical__{name}"] = np.asarray(value).copy()

    np.savez_compressed(arrays_path, **arrays)
    metadata.update({
        "arrays_file": str(arrays_path),
        "arrays_sha256": _sha256(arrays_path),
        "array_keys": sorted(arrays),
        "attribute_owners": attribute_owners,
        "canonical_task_attributes": sorted(canonical_attributes),
    })
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metadata


def _copy_into(destination, source) -> bool:
    try:
        destination[...] = source
        return True
    except Exception:
        return False


def restore_environment_replay_bundle(
        env,
        metadata_path: Path,
        verify_hashes: bool = True) -> Dict[str, Any]:
    """Restore a bundle written by :func:`save_environment_replay_bundle`."""
    metadata_path = Path(metadata_path)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    arrays_path = Path(metadata["arrays_file"])
    if not arrays_path.is_absolute():
        arrays_path = metadata_path.parent / arrays_path
    pickle_path = Path(metadata.get("native_state_pickle", ""))
    if pickle_path and not pickle_path.is_absolute():
        pickle_path = metadata_path.parent / pickle_path

    if verify_hashes:
        if _sha256(arrays_path) != metadata["arrays_sha256"]:
            raise RuntimeError(f"Replay array hash mismatch: {arrays_path}")
        if metadata.get("native_state_available"):
            if _sha256(pickle_path) != metadata["native_state_pickle_sha256"]:
                raise RuntimeError(f"Replay state hash mismatch: {pickle_path}")

    wrapper_graph = list(walk_environment(env))
    arrays = np.load(arrays_path, allow_pickle=False)
    sim = _find_sim(env)
    restored = {
        "native_state": False,
        "model_arrays": [],
        "task_attributes": [],
    }
    if metadata.get("native_state_available"):
        _, setter = _find_callable(env, "set_env_state")
        if setter is None:
            raise RuntimeError("Replay target has no set_env_state method.")
        with pickle_path.open("rb") as handle:
            state = pickle.load(handle)
        setter(state)
        restored["native_state"] = True

    if sim is not None:
        model = getattr(sim, "model", None)
        if model is not None:
            for name in _MODEL_ARRAYS:
                key = f"model__{name}"
                if key in arrays and _copy_into(getattr(model, name, None), arrays[key]):
                    restored["model_arrays"].append(name)
        # Native set_env_state implementations vary in whether they include
        # actuator and mocap buffers. Reapply every captured data array so the
        # independent NPZ is the final source of truth in either case.
        data = getattr(sim, "data", None)
        if data is not None:
            for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
                key = f"data__{name}"
                if key in arrays:
                    _copy_into(getattr(data, name, None), arrays[key])

    for key, descriptor in metadata.get("attribute_owners", {}).items():
        index = int(descriptor["wrapper_index"])
        if index >= len(wrapper_graph):
            continue
        owner = wrapper_graph[index]
        name = descriptor["attribute"]
        value = arrays[key] if descriptor["kind"] == "array" else descriptor["value"]
        try:
            setattr(owner, name, value.copy() if isinstance(value, np.ndarray) else value)
            restored["task_attributes"].append(name)
        except Exception:
            pass

    if sim is not None and callable(getattr(sim, "forward", None)):
        sim.forward()
    return restored


def compare_replay_arrays(
        reference_metadata_path: Path,
        candidate_metadata_path: Path) -> Tuple[bool, Dict[str, float]]:
    """Compare replay-critical arrays from two independently captured states."""
    def load_arrays(metadata_file: Path):
        with Path(metadata_file).open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        return np.load(record["arrays_file"], allow_pickle=False)

    reference = load_arrays(reference_metadata_path)
    candidate = load_arrays(candidate_metadata_path)
    differences = {}
    common = sorted(set(reference.files).intersection(candidate.files))
    for key in common:
        left = reference[key]
        right = candidate[key]
        if left.shape != right.shape or not np.issubdtype(left.dtype, np.number):
            continue
        differences[key] = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
    return bool(differences) and max(differences.values()) <= 1.0e-9, differences
