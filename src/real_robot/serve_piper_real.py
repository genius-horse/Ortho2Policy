"""Loopback-only observation-to-action inference. No robot/device access."""
import argparse
import base64
import threading
from contextlib import contextmanager, nullcontext
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REQUEST_SCHEMA = "piper_observation_v1"
MAX_BODY = 512 * 1024


@contextmanager
def gpu_reservation(index):
    import fcntl

    if index < 0:
        raise ValueError("Invalid physical GPU index")
    with open("/tmp/rmd_v01_" + str(os.getuid()) + "_gpu" + str(index) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=uuid",
                                 "--format=csv,noheader"], check=True, capture_output=True,
                                text=True, timeout=10)
        uuid = result.stdout.strip()
        if not uuid.startswith("GPU-") or "\n" in uuid:
            raise RuntimeError("Cannot resolve one physical GPU")
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                 "--format=csv,noheader"], check=True, capture_output=True,
                                text=True, timeout=10)
        for row in csv.reader(result.stdout.splitlines()):
            if row and row[0].strip() == uuid:
                raise RuntimeError("GPU is occupied; existing jobs were not stopped")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        yield


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def validate_request(request):
    if not isinstance(request, dict) or request.get("schema") != REQUEST_SCHEMA:
        raise ValueError("Expected piper_observation_v1")
    allowed = {"schema", "session_id", "sequence", "observation_monotonic_ns",
               "point_cloud", "agent_pos", "seed", "observation_encoding"}
    if set(request) - allowed:
        raise ValueError("Unsupported request fields")
    session = request.get("session_id")
    if not isinstance(session, str) or not 1 <= len(session) <= 128:
        raise ValueError("Invalid session_id")
    sequence = request.get("sequence")
    if type(sequence) is not int or not 0 <= sequence < 2**53:
        raise ValueError("Invalid sequence")
    stamp = request.get("observation_monotonic_ns")
    if not isinstance(stamp, str) or not stamp.isascii() or not stamp.isdecimal() or len(stamp) > 20:
        raise ValueError("observation_monotonic_ns must be a decimal string")
    seed = request.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Invalid seed; omit during live inference")
    encoding = request.get("observation_encoding", "json")
    if encoding not in ("json", "float32_le_base64"):
        raise ValueError("Unsupported observation encoding")
    arrays = {}
    for name, shape in (("point_cloud", (2, 512, 3)), ("agent_pos", (2, 7))):
        if encoding == "float32_le_base64":
            encoded = request.get(name)
            if not isinstance(encoded, str):
                raise ValueError("Expected base64 string for " + name)
            decoded = base64.b64decode(encoded, validate=True)
            if len(decoded) != int(np.prod(shape)) * 4:
                raise ValueError("Invalid encoded byte length for " + name)
            original = np.frombuffer(decoded, dtype="<f4").reshape(shape).copy()
        else:
            original = np.asarray(request.get(name))
        if original.shape != shape or original.dtype.kind not in "fiu":
            raise ValueError("Invalid numeric shape for " + name)
        with np.errstate(over="ignore", invalid="ignore"):
            value = original.astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite " + name)
        arrays[name] = value
    return arrays


class PolicyRuntime:
    def __init__(self, checkpoint, device="cpu"):
        import hydra
        from omegaconf import OmegaConf
        import torch

        self.torch = torch
        self._predict_lock = threading.Lock()
        self.device = torch.device(device)
        checkpoint = Path(checkpoint).resolve()
        receipt = json.loads((checkpoint.parent / "complete.json").read_text())
        if not receipt.get("complete") or checkpoint.name not in ("best.pt", "final.pt"):
            raise ValueError("A completed best.pt/final.pt export is required")
        checkpoint_hash = digest(checkpoint)
        if checkpoint_hash != receipt[checkpoint.stem + "_sha256"]:
            raise ValueError("Checkpoint hash differs from completion receipt")
        saved = torch.load(checkpoint, map_location="cpu")
        if saved.get("format") != "piper_real_policy_v1" or saved["method"] != receipt["method"]:
            raise ValueError("Not a matching real7D policy export")
        if saved["dataset_manifest_sha256"] != receipt["dataset_manifest_sha256"]:
            raise ValueError("Dataset manifest differs from completion receipt")
        self.policy = hydra.utils.instantiate(OmegaConf.create(saved["policy_config"]))
        self.policy.load_state_dict(saved["state_dicts"]["model"], strict=True)
        self.policy.to(self.device).eval()
        recipe = saved["recipe"]
        self.contract = {
            "schema": "piper_inference_contract_v1", "method": saved["method"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
            "checkpoint_completed_epochs": saved["completed_epochs"],
            "formal_training_epochs": receipt["epochs"],
            "dataset_manifest_sha256": saved["dataset_manifest_sha256"],
            "teacher_sha256": saved.get("teacher_sha256"), "nfe": saved["nfe"],
            "device": str(self.device), "task": recipe["task"],
            "observation_shapes": {"point_cloud": [2, 512, 3], "agent_pos": [2, 7]},
            "action_shape": [3, 7], "action_semantics": "absolute_joint_positions_and_gripper_width",
            "joint_unit": "radian", "gripper_unit": "meter", "point_unit": "meter",
            "point_frame": recipe["point_frame"], "sample_hz": recipe["sampling_hz"],
            "camera_serial": recipe["expected_camera_serial"],
            "depth_pixel_roi": recipe["depth_pixel_roi"],
            "hardware_accepted": False, "commands_sent": False,
            "control_endpoints": [], "request_schema": REQUEST_SCHEMA,
            "request_max_bytes": MAX_BODY,
            "observation_transports": ["json", "float32_le_base64"],
            "http_persistent_connections": True, "predict_serialized": True,
            "timestamps": "client monotonic nanoseconds echoed verbatim; never compared with server clock",
        }

    def predict(self, request):
        # torch.random.fork_rng and this GPU model have exactly one owner.
        with self._predict_lock:
            return self._predict(request)

    def _predict(self, request):
        arrays = validate_request(request)
        torch = self.torch
        obs = {key: torch.from_numpy(value[None]).to(self.device) for key, value in arrays.items()}
        seed = request.get("seed")
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        context = torch.random.fork_rng(devices=devices) if seed is not None else nullcontext()
        started = time.perf_counter()
        with context, torch.no_grad():
            if seed is not None:
                torch.manual_seed(seed)
            action = self.policy.predict_action(obs)["action"].detach().cpu().numpy()
        if action.shape != (1, 3, 7) or not np.isfinite(action).all():
            raise RuntimeError("Invalid model output")
        values = action[0]
        return {
            "schema": "piper_prediction_v1", "session_id": request["session_id"],
            "sequence": request["sequence"],
            "observation_monotonic_ns": request["observation_monotonic_ns"],
            "method": self.contract["method"],
            "checkpoint_sha256": self.contract["checkpoint_sha256"],
            "action_joints_rad_and_gripper_m": values.tolist(),
            "gripper_out_of_nominal": ((values[:, 6] < 0) | (values[:, 6] > .1)).tolist(),
            "sample_hz": 20, "nfe": self.contract["nfe"],
            "server_forward_wall_ms": (time.perf_counter() - started) * 1000,
            "server_forward_wall_ms_is_benchmark": False,
            "hardware_accepted": False, "commands_sent": False,
        }


def handler_for(runtime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # JSON headers and body must not incur Nagle/delayed-ACK latency.
        disable_nagle_algorithm = True

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def send_json(self, code, value):
            data = json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if code >= 400:
                self.close_connection = True
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"ready": True, "commands_sent": False,
                                     "method": runtime.contract["method"]})
            elif self.path == "/contract":
                self.send_json(200, runtime.contract)
            else:
                self.send_json(404, {"error": "No such inference endpoint"})

        def do_POST(self):
            if self.path != "/predict":
                self.send_json(404, {"error": "No such inference endpoint"})
                return
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Chunked requests are unsupported")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Invalid body size")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Truncated request")
                request = json.loads(body)
                validate_request(request)
            except (ValueError, TypeError, OverflowError):
                self.send_json(400, {"error": "Invalid observation request"})
                return
            try:
                self.send_json(200, runtime.predict(request))
            except Exception as error:
                print("Prediction failed: " + repr(error), flush=True)
                self.send_json(500, {"error": "Prediction failed; no command was sent"})

    return Handler


class InferenceServer(ThreadingHTTPServer):
    request_queue_size = 8
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--port", type=int, default=28765)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gpu-index", type=int)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.device not in ("cpu", "cuda:0") or (args.device == "cuda:0") != (args.gpu_index is not None):
        ap.error("Use --device cpu, or --device cuda:0 --gpu-index N for an explicitly reserved idle card")
    if not 1 <= args.port <= 65535 or args.threads < 1:
        ap.error("Invalid port or thread count")
    reservation = gpu_reservation(args.gpu_index) if args.device == "cuda:0" else nullcontext()
    with reservation:
        import torch
        torch.set_num_threads(args.threads)
        runtime = PolicyRuntime(args.checkpoint, args.device)
        print(json.dumps(runtime.contract), flush=True)
        with InferenceServer(("127.0.0.1", args.port), handler_for(runtime)) as server:
            print("Read-only inference listening on loopback port " + str(args.port), flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
