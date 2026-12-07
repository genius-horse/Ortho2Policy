if __name__ == "__main__":
    import sys
    import os
    import pathlib

    __file__ = str(pathlib.Path(__file__).resolve())
    ROOT_DIR = str(pathlib.Path(__file__).parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import copy
import json
import os
import fcntl
import pathlib
import random
import threading
import time

import dill
import hydra
import numpy as np
import torch
import tqdm
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader

from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.model.common.lr_scheduler import get_scheduler
from diffusion_policy_3d.policy.rmd_action_dp3 import RMDActionDP3
from diffusion_policy_3d.rmd_action.distiller import RMDActionDistiller


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return f"<{value.__class__.__name__}>"


def _safe_append_jsonl(path, record):
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe(record), ensure_ascii=True) + "\n")
    except OSError as exc:
        cprint(
            f"[RMDAction] Warning: failed to write jsonl log {path}: {exc}",
            "yellow")


class TrainRMDActionWorkspace:
    include_keys = ["global_step", "epoch"]
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: RMDActionDP3 = hydra.utils.instantiate(cfg.policy)
        self.optimizer = None
        self._pending_optimizer_state = None
        self.global_step = 0
        self.epoch = 0

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def _load_model_state(self, ckpt_path, strict=True):
        with open(ckpt_path, "rb") as f:
            payload = torch.load(f, pickle_module=dill, map_location="cpu")
        model_state = payload["state_dicts"]["model"]
        result = self.model.load_state_dict(model_state, strict=strict)
        return payload, result

    def _initialize_from_teacher(self, teacher_ckpt_path):
        cprint(f"[RMDAction] Loading teacher checkpoint: {teacher_ckpt_path}", "cyan")
        _payload, result = self._load_model_state(teacher_ckpt_path, strict=False)
        copied = self.model.initialize_coarse_from_fine()
        if hasattr(self.model, "initialize_v3_velocity_from_teacher"):
            self.model.initialize_v3_velocity_from_teacher()
        missing = len(getattr(result, "missing_keys", []))
        unexpected = len(getattr(result, "unexpected_keys", []))
        cprint(
            f"[RMDAction] teacher load strict=False, missing={missing}, "
            f"unexpected={unexpected}, coarse_init_keys={copied}",
            "cyan")

    def _make_teacher_policy(self):
        teacher_policy = copy.deepcopy(self.model)
        teacher_policy.rmd_config.enabled = False
        teacher_policy.requires_grad_(False)
        teacher_policy.eval()
        return teacher_policy

    def _configure_optimizer(self, device):
        if not self.model.rmd_config.train_obs_encoder:
            self.model.obs_encoder.requires_grad_(False)
        self.model.normalizer.requires_grad_(False)

        trainable_params = (self.model.training_parameters() if hasattr(self.model, "training_parameters")
                            else [p for p in self.model.parameters() if p.requires_grad])
        self.optimizer = hydra.utils.instantiate(self.cfg.optimizer, params=trainable_params)
        if self._pending_optimizer_state is not None:
            self.optimizer.load_state_dict(self._pending_optimizer_state)
            self._pending_optimizer_state = None
        optimizer_to(self.optimizer, device)

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        output_dir = pathlib.Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dir.joinpath("checkpoints").mkdir(parents=True, exist_ok=True)

        resume_path = cfg.get("resume_from_rmd_ckpt", None)
        teacher_ckpt_path = cfg.get("teacher_ckpt_path", None)
        latest_path = self.get_checkpoint_path(tag="latest")

        if resume_path:
            cprint(f"[RMDAction] Resuming RMDAction checkpoint: {resume_path}", "magenta")
            self._load_model_state(resume_path, strict=True)
        elif latest_path.is_file() and cfg.training.resume:
            cprint(f"[RMDAction] Resuming local checkpoint: {latest_path}", "magenta")
            self.load_checkpoint(path=latest_path,
                                 include_keys=self.include_keys if (hasattr(self.model, "compute_v4_loss")
                                     or getattr(self.model, "completed_epoch_resume", False)) else None)
            if hasattr(self.model, "compute_v4_loss") or getattr(self.model, "completed_epoch_resume", False):
                # Latest V4 checkpoints are atomic, completed-epoch snapshots.
                self.epoch += 1
        elif teacher_ckpt_path:
            self._initialize_from_teacher(teacher_ckpt_path)
        else:
            raise ValueError("RMDAction training needs teacher_ckpt_path or resume_from_rmd_ckpt")

        dataset: BaseDataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseDataset), f"dataset must be BaseDataset, got {type(dataset)}"
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        if self.model.rmd_config.refresh_normalizer_from_dataset:
            self.model.set_normalizer(dataset.get_normalizer())

        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        device = torch.device(cfg.training.device)
        self.model.to(device)
        self._configure_optimizer(device)

        teacher_policy = None
        if hasattr(self.model, "compute_v2_loss"):
            from diffusion_policy_3d.rmd_action.teacher_bridge import load_frozen_teacher, check_teacher_coordinates
            if not teacher_ckpt_path:
                raise ValueError("V2 resume also requires the original teacher_ckpt_path")
            teacher_policy = load_frozen_teacher(cfg.get("v2_teacher_reference_path") or teacher_ckpt_path, device)
            check_teacher_coordinates(self.model, teacher_policy)
        elif self.model.rmd_config.target_source in ("teacher", "hybrid"):
            teacher_policy = self._make_teacher_policy().to(device)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs)
                // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1,
        )

        env_runner: BaseRunner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        if env_runner is not None:
            assert isinstance(env_runner, BaseRunner)

        cfg.logging.name = str(cfg.logging.name)
        cprint("-----------------------------", "yellow")
        cprint(f"[WandB] group: {cfg.logging.group}", "yellow")
        cprint(f"[WandB] name: {cfg.logging.name}", "yellow")
        cprint("-----------------------------", "yellow")
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging)
        wandb.config.update({"output_dir": self.output_dir})

        distiller = RMDActionDistiller(self.model.rmd_config)
        train_sampling_batch = None
        log_jsonl = output_dir.joinpath("rmd_action_step_logs.jsonl")

        target_num_epochs = int(cfg.training.num_epochs)
        if hasattr(self.model, "v4_stage_epochs") and target_num_epochs != sum(self.model.v4_stage_epochs):
            raise ValueError("V4 num_epochs must equal the three configured stage lengths")
        active_stage = None
        while self.epoch < target_num_epochs:
            self.model.train()
            if hasattr(self.model, "training_stage_bounds"):
                stage, start, end = self.model.training_stage_bounds(self.epoch)
                self.model.set_training_stage(self.epoch)
                if stage != active_stage:
                    for parameter in list(self.optimizer.state):
                        if not parameter.requires_grad:
                            del self.optimizer.state[parameter]
                    steps_per_epoch = len(train_dataloader)
                    if cfg.training.max_train_steps is not None:
                        steps_per_epoch = min(steps_per_epoch, int(cfg.training.max_train_steps))
                    steps_per_epoch //= cfg.training.gradient_accumulate_every
                    lr_scheduler = get_scheduler(
                        cfg.training.lr_scheduler, optimizer=self.optimizer,
                        num_warmup_steps=min(int(cfg.training.lr_warmup_steps),
                                             max(1, (end-start)*steps_per_epoch//10)),
                        num_training_steps=(end-start)*steps_per_epoch,
                        last_epoch=(self.epoch-start)*steps_per_epoch-1)
                    active_stage = stage
                    cprint(f"[V4] stage={stage} epochs=[{start},{end}) frozen predecessors", "cyan")
            train_losses = []
            step_log = {}
            epoch_started = time.monotonic()
            processed_examples = 0

            with tqdm.tqdm(
                    train_dataloader,
                    desc=f"RMDAction epoch {self.epoch}",
                    leave=False,
                    mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    processed_examples += len(batch["action"])
                    if train_sampling_batch is None:
                        train_sampling_batch = batch

                    loss, loss_dict = distiller.compute_loss(
                        policy=self.model,
                        batch=batch,
                        teacher_policy=teacher_policy,
                        global_step=self.global_step,
                        epoch=self.epoch)
                    loss = loss / cfg.training.gradient_accumulate_every
                    loss.backward()

                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            cfg.training.max_grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()

                    raw_loss = float(loss.detach().cpu()) * cfg.training.gradient_accumulate_every
                    train_losses.append(raw_loss)
                    step_log = {
                        "train_loss": raw_loss,
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "lr": lr_scheduler.get_last_lr()[0],
                    }
                    step_log.update(loss_dict)
                    tepoch.set_postfix(
                        total=loss_dict["rmd_total_loss"],
                        action=loss_dict["rmd_action_loss"],
                        low=loss_dict["rmd_low_loss"],
                        refresh=False)

                    if self.global_step % self.model.rmd_config.log_every_steps == 0:
                        wandb_run.log(step_log, step=self.global_step)
                        _safe_append_jsonl(log_jsonl, step_log)

                    self.global_step += 1
                    if (cfg.training.max_train_steps is not None
                            and batch_idx >= cfg.training.max_train_steps - 1):
                        break

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            step_log["train_loss"] = train_loss
            if getattr(self.model, "completed_epoch_resume", False):
                elapsed = time.monotonic() - epoch_started
                step_log.update(v10_epoch_seconds=elapsed, v10_epoch_examples=processed_examples,
                                v10_training_batch_size=int(cfg.dataloader.batch_size))
            if hasattr(self.model, "v5_source_temperature"):
                elapsed = time.monotonic()-epoch_started
                step_log.update(v5_training_batch_size=int(cfg.dataloader.batch_size),
                                v5_epoch_examples=processed_examples,
                                v5_train_epoch_seconds=elapsed,
                                v5_train_samples_per_second=processed_examples/max(elapsed, 1e-9),
                                v5_peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
                                if device.type == "cuda" else 0)

            self.model.eval()
            if (self.epoch % cfg.training.sample_every) == 0 and train_sampling_batch is not None:
                with torch.no_grad():
                    batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                    result = self.model.predict_action(batch["obs"])
                    pred_action = result["action_pred"]
                    gt_action = batch["action"]
                    step_log["train_action_mse_error"] = torch.nn.functional.mse_loss(
                        pred_action, gt_action).item()

            rollout_every = cfg.training.get("rollout_every", None)
            rollout_at_epoch_zero = cfg.training.get("rollout_at_epoch_zero", False)
            should_rollout = (
                env_runner is not None
                and rollout_every is not None
                and int(rollout_every) > 0
                and (self.epoch % int(rollout_every)) == 0
                and (self.epoch > 0 or rollout_at_epoch_zero)
            )
            if should_rollout:
                t0 = time.time()
                runner_log = env_runner.run(self.model)
                step_log.update(runner_log)
                step_log["rollout_wall_time"] = time.time() - t0

            if env_runner is None:
                step_log["test_mean_score"] = -train_loss

            checkpoint_every = int(cfg.training.get("checkpoint_every", 0) or 0)
            is_last_epoch = (self.epoch + 1) >= int(cfg.training.num_epochs)
            should_save_latest = (
                cfg.checkpoint.save_last_ckpt
                and checkpoint_every > 0
                and (((self.epoch + 1) % checkpoint_every) == 0 or is_last_epoch)
            )
            if should_save_latest:
                ckpt_path = self.save_checkpoint(tag="latest")
                step_log["latest_ckpt_path"] = ckpt_path

            wandb_run.log(step_log, step=self.global_step)
            _safe_append_jsonl(log_jsonl, step_log)
            self.epoch += 1
            stop_after = cfg.training.get("stop_after_epoch")
            if stop_after is not None and self.epoch >= int(stop_after):
                break

        wandb_run.finish()

    def save_checkpoint(
            self,
            path=None,
            tag="latest",
            exclude_keys=None,
            include_keys=None,
            use_thread=False):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if (getattr(self.model, "completed_epoch_resume", False)
                and self.epoch + 1 >= int(self.cfg.training.num_epochs)):
            exclude_keys = tuple(exclude_keys) + ("optimizer",)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ("_output_dir",)

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": self.cfg,
            "state_dicts": {},
            "pickles": {},
        }
        for key, value in self.__dict__.items():
            if hasattr(value, "state_dict") and hasattr(value, "load_state_dict"):
                if key not in exclude_keys:
                    payload["state_dicts"][key] = value.state_dict()
            elif key in include_keys:
                payload["pickles"][key] = dill.dumps(value)

        tmp_path = path.with_name(f"{path.name}.tmp-{os.getpid()}")

        def _atomic_save():
            io_lock = None
            if getattr(self.model, "completed_epoch_resume", False):
                # Serialize only durable writes, keeping GPU pipelines independent.
                io_lock = open(f"/tmp/rmd_v10_snapshot_{os.getuid()}.lock", "a")
                fcntl.flock(io_lock, fcntl.LOCK_EX)
            try:
                with tmp_path.open("wb") as f:
                    torch.save(payload, f, pickle_module=dill)
                    if getattr(self.model, "completed_epoch_resume", False):
                        f.flush()
                        os.fsync(f.fileno())
                os.replace(str(tmp_path), str(path))
                if getattr(self.model, "completed_epoch_resume", False):
                    directory_fd = os.open(str(path.parent), os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                if io_lock is not None:
                    io_lock.close()

        if use_thread:
            self._saving_thread = threading.Thread(
                target=_atomic_save)
            self._saving_thread.start()
        else:
            _atomic_save()
        return str(path.absolute())

    def eval(self):
        cfg = copy.deepcopy(self.cfg)
        device = torch.device(cfg.training.device)

        explicit_ckpt = cfg.get("eval_checkpoint_path")
        latest_ckpt_path = pathlib.Path(explicit_ckpt) if explicit_ckpt else self.get_checkpoint_path(tag="latest")
        if not latest_ckpt_path.is_file():
            raise FileNotFoundError(f"missing RMDAction checkpoint: {latest_ckpt_path}")

        cprint(f"Resuming RMDAction from checkpoint {latest_ckpt_path}", "magenta")
        try:
            self.load_checkpoint(path=latest_ckpt_path, exclude_keys=("optimizer",),
                                 include_keys=self.include_keys if hasattr(self.model, "compute_v4_loss") else None)
        except RuntimeError as exc:
            if "PytorchStreamReader" in str(exc):
                raise RuntimeError(
                    "RMDAction checkpoint looks incomplete/corrupted while reading. "
                    "This can happen if the old non-atomic save was interrupted. "
                    "Resume training once with the updated code to write a fresh latest.ckpt."
                ) from exc
            raise

        env_runner: BaseRunner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseRunner)

        policy = self.model
        policy.eval()
        policy.to(device)
        if hasattr(policy, "reset_rmd_runtime_stats"):
            policy.reset_rmd_runtime_stats()

        runner_log = env_runner.run(policy)
        if hasattr(policy, "v3_runtime_diagnostics"):
            runner_log.update(policy.v3_runtime_diagnostics())
        rmd_info = getattr(policy, "last_rmd_info", {})
        if rmd_info:
            runner_log["rmd_sampling_steps_nfe"] = float(
                rmd_info.get("nfe_mean", rmd_info.get("nfe", 0)))
            runner_log["rmd_sampling_steps_nfe_last"] = float(rmd_info.get("nfe", 0))
            runner_log["rmd_sampling_steps_nfe_min"] = float(
                rmd_info.get("nfe_min", rmd_info.get("nfe", 0)))
            runner_log["rmd_sampling_steps_nfe_max"] = float(
                rmd_info.get("nfe_max", rmd_info.get("nfe", 0)))
            runner_log["rmd_candidate_steps"] = float(rmd_info.get("candidate_steps", 0))
            runner_log["rmd_coarse_steps"] = float(
                rmd_info.get("coarse_mean", rmd_info.get("coarse_steps", 0)))
            runner_log["rmd_fine_steps"] = float(
                rmd_info.get("fine_mean", rmd_info.get("fine_steps", 0)))
            runner_log["rmd_coarse_steps_last"] = float(rmd_info.get("coarse_steps", 0))
            runner_log["rmd_fine_steps_last"] = float(rmd_info.get("fine_steps", 0))
            runner_log["rmd_coarse_steps_min"] = float(
                rmd_info.get("coarse_min", rmd_info.get("coarse_steps", 0)))
            runner_log["rmd_coarse_steps_max"] = float(
                rmd_info.get("coarse_max", rmd_info.get("coarse_steps", 0)))
            runner_log["rmd_fine_steps_min"] = float(
                rmd_info.get("fine_min", rmd_info.get("fine_steps", 0)))
            runner_log["rmd_fine_steps_max"] = float(
                rmd_info.get("fine_max", rmd_info.get("fine_steps", 0)))
            runner_log["rmd_k_low"] = float(rmd_info.get("k_low", 0))
            runner_log["rmd_k_high"] = float(rmd_info.get("k_high", 0))
            runner_log["rmd_action_dim"] = float(rmd_info.get("action_dim", 0))
            runner_log["rmd_reinject_alpha"] = float(rmd_info.get("reinject_alpha", 0))
            runner_log["rmd_reinject_sigma_scale"] = float(rmd_info.get("reinject_sigma_scale", 0))
            runner_log["rmd_logsnr_boundary"] = float(rmd_info.get("logsnr_boundary", 0))
            runner_log["rmd_dynamic_logsnr_boundary"] = float(
                rmd_info.get("dynamic_logsnr_boundary", rmd_info.get("logsnr_boundary", 0)))
            runner_log["rmd_dynamic_boundary_observer_score_mean"] = float(
                rmd_info.get("dynamic_boundary_observer_score_mean", 0))
            runner_log["rmd_dynamic_boundary_source_score_mean"] = float(
                rmd_info.get("dynamic_boundary_source_score_mean", 0))
            runner_log["rmd_dynamic_boundary_raw_source_score_mean"] = float(
                rmd_info.get("dynamic_boundary_raw_source_score_mean", 0))
            runner_log["rmd_dynamic_boundary_formula_min"] = float(
                rmd_info.get("dynamic_boundary_formula_min", 0))
            runner_log["rmd_dynamic_boundary_formula_max"] = float(
                rmd_info.get("dynamic_boundary_formula_max", 0))
            runner_log["rmd_v23_gate1_motion_need"] = float(
                rmd_info.get("v23_gate1_motion_need", 0))
            runner_log["rmd_v23_gate1_contact_need"] = float(
                rmd_info.get("v23_gate1_contact_need", 0))
            runner_log["rmd_v23_gate1_global_need"] = float(
                rmd_info.get("v23_gate1_global_need", 0))
            runner_log["rmd_v23_gate1_coarse_need"] = float(
                rmd_info.get("v23_gate1_coarse_need", 0))
            runner_log["rmd_v23_gate1_fine_need"] = float(
                rmd_info.get("v23_gate1_fine_need", 0))
            runner_log["rmd_v23_gate1_chosen_coarse_steps"] = float(
                rmd_info.get("v23_gate1_chosen_coarse_steps", 0))
            runner_log["rmd_v23_gate1_chosen_fine_candidates"] = float(
                rmd_info.get("v23_gate1_chosen_fine_candidates", 0))
            runner_log["rmd_v23_gate1_chosen_utility"] = float(
                rmd_info.get("v23_gate1_chosen_utility", 0))
            runner_log["rmd_v23_gate1_chosen_coarse_gain"] = float(
                rmd_info.get("v23_gate1_chosen_coarse_gain", 0))
            runner_log["rmd_v23_gate1_chosen_fine_gain"] = float(
                rmd_info.get("v23_gate1_chosen_fine_gain", 0))
            runner_log["rmd_v23_gate1_handoff_risk"] = float(
                rmd_info.get("v23_gate1_handoff_risk", 0))
            runner_log["rmd_v23_gate1_chosen_coarse_coverage"] = float(
                rmd_info.get("v23_gate1_chosen_coarse_coverage", 0))
            runner_log["rmd_v23_gate1_chosen_fine_coverage"] = float(
                rmd_info.get("v23_gate1_chosen_fine_coverage", 0))
            runner_log["rmd_v23_gate1_chosen_coarse_phase_fit"] = float(
                rmd_info.get("v23_gate1_chosen_coarse_phase_fit", 0))
            runner_log["rmd_v23_gate1_chosen_fine_phase_fit"] = float(
                rmd_info.get("v23_gate1_chosen_fine_phase_fit", 0))
            runner_log["rmd_v23_gate1_chosen_under_refine_risk"] = float(
                rmd_info.get("v23_gate1_chosen_under_refine_risk", 0))
            runner_log["rmd_v23_gate1_utility_k1"] = float(
                rmd_info.get("v23_gate1_utility_k1", 0))
            runner_log["rmd_v23_gate1_utility_k2"] = float(
                rmd_info.get("v23_gate1_utility_k2", 0))
            runner_log["rmd_v23_gate1_utility_k3"] = float(
                rmd_info.get("v23_gate1_utility_k3", 0))
            runner_log["rmd_dynamic_nfe_enabled"] = float(
                int(rmd_info.get("dynamic_nfe_enabled", False)))
            runner_log["rmd_dynamic_nfe_score_mean"] = float(
                rmd_info.get("dynamic_nfe_score_mean", rmd_info.get("dynamic_nfe_score", 0)))
            runner_log["rmd_dynamic_nfe_score_threshold"] = float(
                rmd_info.get("dynamic_nfe_score_threshold", 0))
            runner_log["rmd_dynamic_nfe_high_threshold"] = float(
                rmd_info.get("dynamic_nfe_high_threshold", 0))
            runner_log["rmd_dynamic_nfe_min_steps"] = float(
                rmd_info.get("dynamic_nfe_min_steps", 0))
            runner_log["rmd_dynamic_nfe_max_steps"] = float(
                rmd_info.get("dynamic_nfe_max_steps", 0))
            runner_log["rmd_analytic_dual_gate_enabled"] = float(
                int(rmd_info.get("analytic_dual_gate_enabled", False)))
            runner_log["rmd_analytic_gate2_eligible_rate"] = float(
                rmd_info.get("analytic_gate2_eligible_rate", 0))
            runner_log["rmd_analytic_gate2_continue_rate_given_eligible"] = float(
                rmd_info.get("analytic_gate2_continue_rate_given_eligible", 0))
            for key in (
                    "analytic_gate1_continue_rate",
                    "analytic_gate1_score_mean",
                    "analytic_gate1_raw_score_mean",
                    "analytic_gate1_threshold_mean",
                    "analytic_gate1_margin_mean",
                    "analytic_gate2_continue_rate",
                    "analytic_gate2_score_mean",
                    "analytic_gate2_raw_score_mean",
                    "analytic_gate2_threshold_mean",
                    "analytic_gate2_margin_mean"):
                runner_log[f"rmd_{key}"] = float(rmd_info.get(key, 0))
            for key in (
                    "analytic_coarse_kappa",
                    "analytic_coarse_kappa_step1",
                    "analytic_coarse_kappa_step2",
                    "analytic_coarse_stage1_ema_decay",
                    "analytic_coarse_stage1_ema_weight",
                    "analytic_coarse_stage2_raw_weight",
                    "analytic_coarse_persistence_weight",
                    "analytic_coarse_persistence_floor",
                    "analytic_coarse_persistence_raw_ceiling",
                    "analytic_coarse_persistence_temperature",
                    "analytic_coarse_span_persistence_weight",
                    "analytic_coarse_structure_weight",
                    "analytic_coarse_structure_cap",
                    "analytic_coarse_centered_structure_weight",
                    "analytic_coarse_structure_center",
                    "analytic_coarse_structure_scale",
                    "analytic_coarse_centered_temperature",
                    "analytic_coarse_inverse_structure_weight",
                    "analytic_fine_kappa",
                    "analytic_fine_kappa_step2",
                    "analytic_fine_kappa_step3",
                    "analytic_fine_handoff_weight",
                    "analytic_fine_noise_weight",
                    "analytic_fine_structure_weight",
                    "analytic_fine_structure_cap",
                    "analytic_fine_ema_decay",
                    "analytic_fine_centered_structure_weight",
                    "analytic_fine_structure_center",
                    "analytic_fine_structure_scale",
                    "analytic_fine_centered_temperature",
                    "analytic_fine_evidence_decay",
                    "analytic_fine_evidence_warmup",
                    "analytic_fine_evidence_gain",
                    "analytic_fine_evidence_step2_center",
                    "analytic_fine_evidence_step3_low",
                    "analytic_fine_evidence_step3_high",
                    "analytic_fine_evidence_gate1_low",
                    "analytic_fine_evidence_gate1_high",
                    "analytic_rho_step2",
                    "analytic_rho_step3"):
                runner_log[f"rmd_{key}"] = float(rmd_info.get(key, 0))
            for step in (1, 2):
                for suffix in (
                        "check",
                        "continued",
                        "score",
                        "raw_score",
                        "threshold",
                        "error_persistence",
                        "span_persistence",
                        "persistence_signal",
                        "persistence_soft_gate",
                        "structure"):
                    key = f"analytic_gate1_step{step}_{suffix}"
                    runtime_key = f"{key}_runtime_mean"
                    runner_log[f"rmd_{key}_mean"] = float(
                        rmd_info.get(runtime_key, rmd_info.get(key, 0)))
            for key in (
                    "analytic_fine_evidence_count",
                    "analytic_fine_evidence_gate1_score",
                    "analytic_fine_evidence_step2_rate",
                    "analytic_fine_evidence_step3_rate",
                    "analytic_fine_evidence_score",
                    "analytic_fine_evidence_need",
                    "analytic_fine_evidence_ready",
                    "analytic_fine_evidence_confidence",
                    "analytic_fine_evidence_threshold_scale",
                    "analytic_fine_evidence_branch_two_coarse",
                    "analytic_fine_evidence_branch_stage3",
                    "analytic_fine_evidence_branch_unresolved"):
                runner_log[f"rmd_{key}_mean"] = float(
                    rmd_info.get(f"{key}_runtime_mean", rmd_info.get(key, 0)))
            for step in (2, 3):
                for suffix in (
                        "check",
                        "continued",
                        "score",
                        "raw_score",
                        "threshold",
                        "structure",
                        "structure_multiplier"):
                    key = f"analytic_gate2_step{step}_{suffix}"
                    runtime_key = f"{key}_runtime_mean"
                    runner_log[f"rmd_{key}_mean"] = float(
                        rmd_info.get(runtime_key, rmd_info.get(key, 0)))
            for key in (
                    "analytic_coarse_ratio",
                    "analytic_coarse_ratio_step1",
                    "analytic_coarse_ratio_step2",
                    "analytic_coarse_ratio_step3",
                    "analytic_fine_ratio",
                    "analytic_coarse_error",
                    "analytic_coarse_error_step1",
                    "analytic_coarse_error_step2",
                    "analytic_coarse_error_step3",
                    "analytic_coarse_span",
                    "analytic_fine_disagreement",
                    "analytic_fine_high_delta",
                    "analytic_geometry",
                    "analytic_precision"):
                runner_log[f"rmd_{key}_mean"] = float(
                    rmd_info.get(f"{key}_runtime_mean", rmd_info.get(key, 0)))
            runner_log["rmd_difficulty_allocator_enabled"] = float(
                int(rmd_info.get("difficulty_allocator_enabled", False)))
            runner_log["rmd_difficulty_score_mean"] = float(
                rmd_info.get("difficulty_score_runtime_mean", rmd_info.get("difficulty_score_mean", 0)))
            runner_log["rmd_difficulty_hand_score_mean"] = float(
                rmd_info.get("difficulty_hand_score_runtime_mean", rmd_info.get("difficulty_hand_score_mean", 0)))
            runner_log["rmd_difficulty_boundary_delta_mean"] = float(
                rmd_info.get("difficulty_boundary_delta_mean", 0))
            runner_log["rmd_difficulty_rejection_delta_mean"] = float(
                rmd_info.get("difficulty_rejection_delta_mean", 0))
            runner_log["rmd_difficulty_local_density_score_mean"] = float(
                rmd_info.get("difficulty_local_density_score_mean", 0))
            runner_log["rmd_difficulty_point_spread_mean"] = float(
                rmd_info.get("difficulty_point_spread_mean", 0))
            runner_log["rmd_dynamic_logsnr_boundary_mean"] = float(
                rmd_info.get("dynamic_logsnr_boundary_mean", rmd_info.get("dynamic_logsnr_boundary", 0)))
            runner_log["rmd_runtime_calls"] = float(rmd_info.get("runtime_calls", 0))
            runner_log["rmd_use_predicted_noise_reinject"] = float(
                int(rmd_info.get("use_predicted_noise_reinject", False)))
            runner_log["rmd_custom_timesteps"] = float(
                int(rmd_info.get("custom_timesteps", False)))
            runner_log["rmd_warm_start_enabled"] = float(
                int(rmd_info.get("warm_start_enabled", False)))
            runner_log["rmd_warm_start_used"] = float(
                int(rmd_info.get("warm_start_used", False)))
            runner_log["rmd_warm_start_low_used"] = float(
                int(rmd_info.get("warm_start_low_used", False)))
            runner_log["rmd_warm_start_clean_used"] = float(
                int(rmd_info.get("warm_start_clean_used", False)))
            runner_log["rmd_warm_start_blend"] = float(
                rmd_info.get("warm_start_blend", 0))
            runner_log["rmd_contact_context_configured_scale"] = float(
                rmd_info.get("contact_context_configured_scale", 0))
            runner_log["rmd_contact_context_residual_ratio_mean"] = float(
                rmd_info.get("contact_context_residual_ratio_mean", 0))
            runner_log["rmd_contact_context_residual_norm_mean"] = float(
                rmd_info.get("contact_context_residual_norm_mean", 0))
            runner_log["rmd_warm_start_low_blend"] = float(
                rmd_info.get("warm_start_low_blend", 0))
            runner_log["rmd_warm_start_mse"] = float(
                rmd_info.get("warm_start_mse", 0))
            runner_log["rmd_warm_start_overlap_mse"] = float(
                rmd_info.get("warm_start_overlap_mse", 0))
            runner_log["rmd_adaptive_sigma_enabled"] = float(
                int(rmd_info.get("adaptive_sigma_enabled", False)))
            runner_log["rmd_adaptive_sigma_noise_to_clean_ratio"] = float(
                rmd_info.get("adaptive_sigma_noise_to_clean_ratio", 0))
            runner_log["rmd_effective_reinject_sigma_scale_mean"] = float(
                rmd_info.get("effective_reinject_sigma_scale_mean", 0))
            runner_log["rmd_effective_reinject_sigma_scale_min"] = float(
                rmd_info.get("effective_reinject_sigma_scale_min", 0))
            runner_log["rmd_effective_reinject_sigma_scale_max"] = float(
                rmd_info.get("effective_reinject_sigma_scale_max", 0))
            runner_log["rmd_geo_condition_enabled"] = float(
                int(rmd_info.get("geo_condition_enabled", False)))
            runner_log["rmd_geo_entropy_mean"] = float(
                rmd_info.get("geo_entropy_mean", 0))
            runner_log["rmd_geo_confidence_mean"] = float(
                rmd_info.get("geo_confidence_mean", 0))
            runner_log["rmd_rejection_enabled"] = float(
                int(rmd_info.get("rejection_enabled", False)))
            runner_log["rmd_rejection_score_mean"] = float(
                rmd_info.get("rejection_score_runtime_mean", rmd_info.get("rejection_score_mean", 0)))
            runner_log["rmd_rejection_blend_mean"] = float(
                rmd_info.get("rejection_blend_runtime_mean", rmd_info.get("rejection_blend_mean", 0)))
            runner_log["rmd_self_stopping_enabled"] = float(
                int(rmd_info.get("self_stopping_enabled", False)))
            runner_log["rmd_self_stopping_converged_rate"] = float(
                rmd_info.get("self_stopping_converged_rate", rmd_info.get("self_stopping_converged", 0)))
            runner_log["rmd_self_stopping_stop_reason_mean"] = float(
                rmd_info.get("self_stopping_stop_reason_runtime_mean", rmd_info.get("self_stopping_stop_reason_code", 0)))
            runner_log["rmd_self_stopping_action_delta_mean"] = float(
                rmd_info.get("self_stopping_action_delta_runtime_mean", rmd_info.get("self_stopping_action_delta_mean", 0)))
            runner_log["rmd_self_stopping_action_delta_max"] = float(
                rmd_info.get("self_stopping_action_delta_runtime_max", rmd_info.get("self_stopping_action_delta_max", 0)))
            runner_log["rmd_self_stopping_high_delta_mean"] = float(
                rmd_info.get("self_stopping_high_delta_runtime_mean", rmd_info.get("self_stopping_high_delta_mean", 0)))
            runner_log["rmd_self_stopping_high_delta_max"] = float(
                rmd_info.get("self_stopping_high_delta_runtime_max", rmd_info.get("self_stopping_high_delta_max", 0)))
            runner_log["rmd_self_stopping_high_delta_norm_mean"] = float(
                rmd_info.get("self_stopping_high_delta_norm_runtime_mean", rmd_info.get("self_stopping_high_delta_norm_mean", 0)))
            runner_log["rmd_self_stopping_high_delta_norm_max"] = float(
                rmd_info.get("self_stopping_high_delta_norm_runtime_max", rmd_info.get("self_stopping_high_delta_norm_max", 0)))
            runner_log["rmd_self_stopping_high_ratio_mean"] = float(
                rmd_info.get("self_stopping_high_ratio_runtime_mean", rmd_info.get("self_stopping_high_ratio_mean", 0)))
            runner_log["rmd_self_stopping_update_score_mean"] = float(
                rmd_info.get("self_stopping_update_score_runtime_mean", rmd_info.get("self_stopping_update_score_mean", 0)))
            runner_log["rmd_self_stopping_score_threshold_mean"] = float(
                rmd_info.get("self_stopping_score_threshold_runtime_mean", rmd_info.get("self_stopping_score_threshold_mean", 0)))
            runner_log["rmd_self_stopping_signal_to_noise_mean"] = float(
                rmd_info.get("self_stopping_signal_to_noise_runtime_mean", rmd_info.get("self_stopping_signal_to_noise_mean", 0)))
            runner_log["rmd_self_stopping_noise_floor_mean"] = float(
                rmd_info.get("self_stopping_noise_floor_runtime_mean", rmd_info.get("self_stopping_noise_floor_mean", 0)))
            runner_log["rmd_self_stopping_continue_gain_mean"] = float(
                rmd_info.get("self_stopping_continue_gain_runtime_mean", rmd_info.get("self_stopping_continue_gain_mean", 0)))
            runner_log["rmd_self_stopping_stop_risk_mean"] = float(
                rmd_info.get("self_stopping_stop_risk_runtime_mean", rmd_info.get("self_stopping_stop_risk_mean", 0)))
            runner_log["rmd_self_stopping_relative_noise_floor_mean"] = float(
                rmd_info.get("self_stopping_relative_noise_floor_runtime_mean", rmd_info.get("self_stopping_relative_noise_floor_mean", 0)))
            runner_log["rmd_self_stopping_relative_update_score_mean"] = float(
                rmd_info.get("self_stopping_relative_update_score_mean", 0))
            runner_log["rmd_self_stopping_relative_threshold_mean"] = float(
                rmd_info.get("self_stopping_relative_threshold_mean", 0))
            runner_log["rmd_self_stopping_high_delta_weight"] = float(
                rmd_info.get("self_stopping_high_delta_weight", 0))
            runner_log["rmd_self_stopping_tolerance_scale"] = float(
                rmd_info.get("self_stopping_tolerance_scale", 0))
            runner_log["rmd_self_stopping_difficulty_mean"] = float(
                rmd_info.get("self_stopping_difficulty_runtime_mean", rmd_info.get("self_stopping_difficulty_score", 0)))
            runner_log["rmd_self_stopping_contact_mean"] = float(
                rmd_info.get("self_stopping_contact_runtime_mean", rmd_info.get("self_stopping_contact_score", 0)))
            runner_log["rmd_self_stopping_action_threshold_mean"] = float(
                rmd_info.get("self_stopping_action_threshold_runtime_mean", rmd_info.get("self_stopping_action_delta_threshold", 0)))

        cprint("---------------- RMDAction Eval Results --------------", "magenta")
        for key, value in runner_log.items():
            if isinstance(value, (float, int, np.floating, np.integer)):
                cprint(f"{key}: {float(value):.4f}", "magenta")
        if rmd_info:
            cprint(f"rmd_logsnr_split_mode: {rmd_info.get('logsnr_split_mode')}", "magenta")
            cprint(f"rmd_reinject_mode: {rmd_info.get('reinject_mode')}", "magenta")
            cprint(f"rmd_warm_start_mode: {rmd_info.get('warm_start_mode')}", "magenta")
            cprint(f"rmd_adaptive_sigma_mode: {rmd_info.get('adaptive_sigma_mode')}", "magenta")
            cprint(f"rmd_dynamic_logsnr_boundary: {rmd_info.get('dynamic_logsnr_boundary')}", "magenta")
            cprint(f"rmd_dynamic_nfe_score_mean: {rmd_info.get('dynamic_nfe_score_mean')}", "magenta")
            cprint(f"rmd_difficulty_score_mean: {rmd_info.get('difficulty_score_runtime_mean', rmd_info.get('difficulty_score_mean'))}", "magenta")
            cprint(f"rmd_nfe_mean/min/max: {rmd_info.get('nfe_mean')}/{rmd_info.get('nfe_min')}/{rmd_info.get('nfe_max')}", "magenta")
            cprint(
                "rmd_analytic_dual_gate: "
                f"formula={rmd_info.get('analytic_dual_gate_formula')} "
                f"coarse={rmd_info.get('analytic_coarse_ratio_runtime_mean', rmd_info.get('analytic_coarse_ratio'))} "
                f"fine={rmd_info.get('analytic_fine_ratio_runtime_mean', rmd_info.get('analytic_fine_ratio'))}",
                "magenta")
            cprint(f"rmd_rejection_blend_mean: {rmd_info.get('rejection_blend_mean')}", "magenta")
            cprint(f"rmd_self_stopping: enabled={rmd_info.get('self_stopping_enabled')} converged_rate={rmd_info.get('self_stopping_converged_rate', rmd_info.get('self_stopping_converged'))} action_delta={rmd_info.get('self_stopping_action_delta_runtime_mean', rmd_info.get('self_stopping_action_delta_mean'))}", "magenta")
            cprint(f"rmd_timesteps: {rmd_info.get('timesteps')}", "magenta")
            cprint(f"rmd_logsnr: {[round(x, 4) for x in rmd_info.get('logsnr', [])]}", "magenta")

        return runner_log

    def get_checkpoint_path(self, tag="latest"):
        return pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload["pickles"].keys()

        for key, value in payload["state_dicts"].items():
            if key not in exclude_keys:
                target = self.__dict__.get(key, None)
                if key == "optimizer" and target is None:
                    self._pending_optimizer_state = value
                elif hasattr(target, "load_state_dict"):
                    target.load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload["pickles"]:
                self.__dict__[key] = dill.loads(payload["pickles"][key])

    def load_checkpoint(self, path=None, tag="latest", exclude_keys=None, include_keys=None, **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        with path.open("rb") as f:
            payload = torch.load(f, pickle_module=dill, map_location="cpu")
        self.load_payload(
            payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return payload


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        "diffusion_policy_3d", "config")))
def main(cfg):
    workspace = TrainRMDActionWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
