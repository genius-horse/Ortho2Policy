"""Frozen same-state DDIM endpoint targets (no teacher environment evaluation)."""
import dill
import hydra
import torch


def load_frozen_teacher(path, device):
    payload = torch.load(path, map_location="cpu", pickle_module=dill)
    config = payload["cfg"].policy
    if not str(config._target_).endswith(".DP3"):
        raise ValueError("V2 requires an original DP3 teacher, not a resumed student")
    teacher = hydra.utils.instantiate(config)
    component = "ema_model" if payload["cfg"].training.get("use_ema", False) else "model"
    if component not in payload["state_dicts"]:
        raise ValueError(f"Missing original teacher {component}; refusing a non-EMA substitute")
    teacher.load_state_dict(payload["state_dicts"][component], strict=True)
    teacher.rmd_reference_weight_component = component
    del payload
    return teacher.to(device).eval().requires_grad_(False)


def check_teacher_coordinates(student, teacher):
    left, right = student.normalizer.state_dict(), teacher.normalizer.state_dict()
    if left.keys() != right.keys() or any(not torch.equal(left[k].cpu(), right[k].cpu()) for k in left):
        raise ValueError("Student/teacher normalizers differ; same-state targets need identical coordinates")
    if (student.horizon, student.action_dim, student.n_obs_steps) != (
            teacher.horizon, teacher.action_dim, teacher.n_obs_steps):
        raise ValueError("Teacher/student trajectory shapes differ")
    if not torch.equal(student.noise_scheduler.alphas_cumprod.cpu(),
                       teacher.noise_scheduler.alphas_cumprod.cpu()):
        raise ValueError("Teacher/student forward noise schedules differ")
    if teacher.noise_scheduler.config.prediction_type != "sample":
        raise ValueError("Same-state endpoint distillation currently requires x0 prediction")


@torch.no_grad()
def teacher_condition(teacher, obs):
    normalized = teacher.normalizer.normalize(obs)
    if not teacher.use_pc_color:
        normalized["point_cloud"] = normalized["point_cloud"][..., :3]
    batch_size = next(iter(normalized.values())).shape[0]
    inputs = {k: v[:, :teacher.n_obs_steps].reshape(-1, *v.shape[2:]) for k, v in normalized.items()}
    return teacher.obs_encoder(inputs).reshape(batch_size, -1)


@torch.no_grad()
def teacher_endpoint(teacher, state, condition, start=25, stride=5):
    # Use the actual clipped DDIM map, rather than inverting an unclipped formula.
    schedule = list(range(int(start), -1, -int(stride)))
    if schedule[-1] != 0:
        schedule.append(0)
    ab = teacher.noise_scheduler.alphas_cumprod.to(state)
    cfg = teacher.noise_scheduler.config
    for index, timestep in enumerate(schedule):
        time_tensor = torch.tensor(timestep, device=state.device)
        raw = teacher.model(sample=state, timestep=time_tensor, global_cond=condition)
        clean = raw.clamp(-float(cfg.clip_sample_range), float(cfg.clip_sample_range)) if cfg.clip_sample else raw
        if index == len(schedule)-1:
            return clean
        alpha, sigma = ab[timestep].sqrt(), (1-ab[timestep]).sqrt()
        epsilon = (state-alpha*raw)/sigma
        next_ab = ab[schedule[index+1]]
        state = next_ab.sqrt()*clean + (1-next_ab).sqrt()*epsilon
