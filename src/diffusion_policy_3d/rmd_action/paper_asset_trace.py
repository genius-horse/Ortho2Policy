import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    return int(value)


def _safe_name(value: Any) -> str:
    text = str(value).strip().replace("_", "-")
    text = re.sub(r"[^A-Za-z0-9.+-]+", "-", text)
    return text.strip("-") or "unknown"


def _json_value(value: Any):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if torch.is_tensor(value):
        if value.numel() == 1:
            return _json_value(value.detach().cpu().item())
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


class RMDPaperAssetTrace:
    """Default-off, provenance-oriented trace for real policy intermediates.

    Tensor references remain on their original device while inference runs.
    They are copied to CPU only in ``finalize`` after the caller has stopped
    its inference timer. This keeps compression and host synchronization out of
    the recorded network latency. The tracer never samples random numbers.
    """

    SUMMARY_FIELDS = (
        "trace_id",
        "task",
        "train_seed",
        "env_seed",
        "episode",
        "environment_step",
        "success",
        "realized_path",
        "coarse_nfe",
        "fine_nfe",
        "total_nfe",
        "inference_latency_sec",
        "npz_file",
        "metadata_file",
        "is_draft",
    )

    def __init__(self, root: str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.start_call = max(0, _env_int("RMD_PAPER_TRACE_START_CALL", 0))
        self.max_calls = _env_int("RMD_PAPER_TRACE_MAX_CALLS", 1)
        self.stride = max(1, _env_int("RMD_PAPER_TRACE_STRIDE", 1))
        self.seen_calls = 0
        self.saved_calls = 0
        self.active = False
        self.context: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        self.events = []
        self.tensors: Dict[str, Any] = {}
        self.last_files: Optional[Dict[str, str]] = None
        self.saved_files = []
        self.last_outcome_pending = False

    @classmethod
    def from_environment(cls) -> Optional["RMDPaperAssetTrace"]:
        root = os.environ.get("RMD_PAPER_TRACE_DIR", "").strip()
        return cls(root) if root else None

    def set_context(self, **context):
        self.context.update({key: value for key, value in context.items() if value is not None})

    def _should_capture(self, call_index: int) -> bool:
        if call_index < self.start_call:
            return False
        if (call_index - self.start_call) % self.stride:
            return False
        return self.max_calls <= 0 or self.saved_calls < self.max_calls

    def begin(self, obs_dict: Dict[str, Any], **tensors) -> bool:
        call_index = self.seen_calls
        self.seen_calls += 1
        self.active = self._should_capture(call_index)
        if not self.active:
            return False

        self.events = []
        self.tensors = {}
        self.metadata = {
            "schema_version": 1,
            "trace_kind": "real_rmdaction_policy_inference",
            "call_index": call_index,
            "task": self.context.get("task", os.environ.get("TASK", "unknown_task")),
            "train_seed": self.context.get("train_seed", _env_int("SEED", 0)),
            "env_seed": self.context.get("env_seed", _env_int("RMD_PAPER_ENV_SEED", 0)),
            "episode_seed": self.context.get(
                "episode_seed", self.context.get(
                    "env_seed", _env_int("RMD_PAPER_ENV_SEED", 0))),
            "episode": self.context.get("episode", 0),
            "environment_step": self.context.get("environment_step", call_index),
            "checkpoint_path_internal": self.context.get(
                "checkpoint_path_internal", os.environ.get("RMD_PAPER_CHECKPOINT", "")),
            "checkpoint_hash": self.context.get(
                "checkpoint_hash", os.environ.get("RMD_PAPER_CHECKPOINT_SHA256", "")),
            "config_path": self.context.get(
                "config_path", os.environ.get("RMD_PAPER_CONFIG_PATH", "")),
            "capture_command": os.environ.get("RMD_PAPER_CAPTURE_COMMAND", ""),
            "gate_status": "draft_gate_trace",
            "model_input_note": "RGB is not a model input; point_cloud and agent_pos are model observations.",
        }
        for key, value in obs_dict.items():
            if torch.is_tensor(value):
                self.tensors[f"observation_{_safe_name(key).replace('-', '_')}"] = value.detach()
        self.record("conditioning", tensors=tensors)
        return True

    def record(
            self,
            event: str,
            tensors: Optional[Dict[str, Any]] = None,
            metadata: Optional[Dict[str, Any]] = None):
        if not self.active:
            return
        sequence = len(self.events)
        prefix = f"event_{sequence:03d}_{_safe_name(event).replace('-', '_')}"
        tensor_keys = []
        for key, value in (tensors or {}).items():
            if value is None:
                continue
            tensor_key = f"{prefix}_{_safe_name(key).replace('-', '_')}"
            if torch.is_tensor(value):
                self.tensors[tensor_key] = value.detach()
            elif isinstance(value, np.ndarray):
                self.tensors[tensor_key] = value
            elif isinstance(value, (int, float, bool, np.generic)):
                self.tensors[tensor_key] = np.asarray(value)
            else:
                continue
            tensor_keys.append(tensor_key)
        self.events.append({
            "sequence": sequence,
            "event": event,
            "tensor_keys": tensor_keys,
            "metadata": _json_value(metadata or {}),
        })

    def _array_dict(self) -> Dict[str, np.ndarray]:
        arrays = {}
        for key, value in self.tensors.items():
            if torch.is_tensor(value):
                arrays[key] = value.detach().cpu().numpy()
            else:
                arrays[key] = np.asarray(value)
        return arrays

    def _trace_stem(self) -> str:
        task = _safe_name(self.metadata.get("task", "unknown-task"))
        return (
            f"architecture_RMDAction_{task}"
            f"_trainseed{int(self.metadata.get('train_seed', 0))}"
            f"_envseed{int(self.metadata.get('env_seed', 0))}"
            f"_ep{int(self.metadata.get('episode', 0))}"
            f"_step{int(self.metadata.get('environment_step', 0))}"
            f"_call{int(self.metadata.get('call_index', 0))}_fulltrace")

    def finalize(
            self,
            final_tensors: Optional[Dict[str, Any]] = None,
            rmd_info: Optional[Dict[str, Any]] = None,
            inference_latency_sec: Optional[float] = None,
            success: Optional[bool] = None,
            extra_metadata: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, str]]:
        if not self.active:
            return None
        self.record("final_action", tensors=final_tensors)
        info = dict(rmd_info or {})
        coarse_nfe = int(round(float(info.get("coarse_steps", 0))))
        fine_nfe = int(round(float(info.get("fine_steps", 0))))
        total_nfe = int(round(float(info.get("nfe", coarse_nfe + fine_nfe))))
        self.metadata.update({
            "events": self.events,
            "success": success,
            "realized_path": f"{coarse_nfe}+{fine_nfe}",
            "coarse_nfe": coarse_nfe,
            "fine_nfe": fine_nfe,
            "total_nfe": total_nfe,
            "inference_latency_sec": inference_latency_sec,
            "inference_latency_note": (
                "Timer stops before tensor CPU transfer and compression; trace tensor bookkeeping "
                "is enabled, so use trace-off benchmark runs for reported latency."),
            "rmd_info": _json_value(info),
        })
        if extra_metadata:
            self.metadata.update(_json_value(extra_metadata))

        stem = self._trace_stem()
        task_dir = self.root / _safe_name(self.metadata["task"])
        task_dir.mkdir(parents=True, exist_ok=True)
        npz_path = task_dir / f"{stem}.npz"
        json_path = task_dir / f"{stem}.json"
        np.savez_compressed(npz_path, **self._array_dict())
        npz_sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        trace_id = npz_sha256[:16]
        self.metadata["trace_id"] = trace_id
        self.metadata["npz_sha256"] = npz_sha256
        self.metadata["npz_file"] = str(npz_path)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(self.metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")

        summary_path = self.root / "trace_summary.csv"
        npz_summary_path = npz_path.relative_to(self.root).as_posix()
        json_summary_path = json_path.relative_to(self.root).as_posix()
        row = {
            "trace_id": trace_id,
            "task": self.metadata["task"],
            "train_seed": self.metadata["train_seed"],
            "env_seed": self.metadata["env_seed"],
            "episode": self.metadata["episode"],
            "environment_step": self.metadata["environment_step"],
            "success": success,
            "realized_path": self.metadata["realized_path"],
            "coarse_nfe": coarse_nfe,
            "fine_nfe": fine_nfe,
            "total_nfe": total_nfe,
            "inference_latency_sec": inference_latency_sec,
            "npz_file": npz_summary_path,
            "metadata_file": json_summary_path,
            "is_draft": True,
        }
        write_header = not summary_path.exists() or summary_path.stat().st_size == 0
        with summary_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.SUMMARY_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        self.saved_calls += 1
        self.active = False
        self.last_files = {
            "npz": str(npz_path),
            "json": str(json_path),
            "summary": str(summary_path),
            "trace_id": trace_id,
            "episode": int(self.metadata.get("episode", 0)),
            "env_seed": int(self.metadata.get("env_seed", 0)),
        }
        self.saved_files.append(dict(self.last_files))
        self.last_outcome_pending = True
        return self.last_files

    def update_last_outcome(self, success: bool, **metadata) -> bool:
        """Patch the most recently finalized JSON after the environment step."""
        if not self.last_files or not self.last_outcome_pending:
            return False
        json_path = Path(self.last_files["json"])
        if not json_path.exists():
            return False
        with json_path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["success"] = bool(success)
        if metadata:
            record.setdefault("environment_outcome", {}).update(_json_value(metadata))
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        summary_path = Path(self.last_files["summary"])
        if summary_path.exists():
            with summary_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                if row.get("trace_id") == self.last_files["trace_id"]:
                    row["success"] = str(bool(success))
            with summary_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.SUMMARY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
        self.last_outcome_pending = False
        return True

    def finalize_episode_outcome(
            self, episode: int, env_seed: int, success: bool,
            trajectory_reward: float) -> int:
        """Attach the terminal episode outcome to every trace from that episode."""
        selected = [
            files for files in self.saved_files
            if files.get("episode") == int(episode)
            and files.get("env_seed") == int(env_seed)
        ]
        trace_ids = {files["trace_id"] for files in selected}
        for files in selected:
            json_path = Path(files["json"])
            if not json_path.exists():
                continue
            with json_path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
            record["success"] = bool(success)
            record["terminal_episode_outcome"] = {
                "success": bool(success),
                "trajectory_reward": float(trajectory_reward),
            }
            with json_path.open("w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True)
                handle.write("\n")
        summary_paths = {Path(files["summary"]) for files in selected}
        for summary_path in summary_paths:
            if not summary_path.exists():
                continue
            with summary_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                if row.get("trace_id") in trace_ids:
                    row["success"] = str(bool(success))
            with summary_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.SUMMARY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
        return len(selected)
