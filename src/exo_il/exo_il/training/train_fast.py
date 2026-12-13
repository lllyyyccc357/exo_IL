"""Stage 1 training runner for ``FastGaitTCN`` + ``LightweightVisionEncoder``.

Designed for single-GPU 4GB VRAM budgets (e.g. NVIDIA GTX 1650) using
micro-batching and gradient accumulation, AdamW, gradient clipping, checkpoint
save/load, and leak-free out-of-fold (OOF) phase prediction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any, Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..data.synthetic import SyntheticTrial
from ..models.fast_tcn import FastGaitTCN
from ..models.vision import LightweightVisionEncoder
from .augmentations import PhysicsAugmentationPipeline
from .dataset import Stage1FastDataset, snapshot_fingerprint, trial_group_id, trial_identity
from .losses import L_fast, binary, clean_pair


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def iter_accum_groups(loader: Any, accum_steps: int):
    """Yield explicit accumulation groups (lists of up to ``accum_steps`` microbatches)."""
    group: list[Any] = []
    for batch in loader:
        group.append(batch)
        if len(group) == accum_steps:
            yield group
            group = []
    if group:
        yield group


def accum_group_size(step_idx: int, num_batches: int, accum_steps: int) -> int:
    """Return the exact number of microbatches in the accumulation group containing ``step_idx`` (1-based)."""
    group_start = ((step_idx - 1) // accum_steps) * accum_steps + 1
    group_end = min(group_start + accum_steps - 1, num_batches)
    return max(1, group_end - group_start + 1)


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch (CPU + optional CUDA) RNG states for faithful checkpointing."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, Any] | None, device: torch.device) -> None:
    """Restore Python, NumPy, and PyTorch RNG states captured by ``capture_rng_state``."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = torch.as_tensor(state["torch_cpu"], dtype=torch.uint8).cpu()
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state and device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.as_tensor(state["torch_cuda"], dtype=torch.uint8).cpu()
        torch.cuda.set_rng_state(cuda_state, device)


@dataclass(frozen=True)
class Stage1Config:
    epochs: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    micro_batch_size: int = 16
    grad_accum_steps: int = 2
    vision_loss_weight: float = 0.5
    window_len: int = 32
    stride: int = 4
    device: str = "auto"
    seed: int = 7

    def __post_init__(self):
        if self.epochs < 1 or self.micro_batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("epochs, micro_batch_size, and grad_accum_steps must be >= 1")
        if self.lr <= 0 or self.grad_clip_norm <= 0:
            raise ValueError("lr and grad_clip_norm must be positive")


class Stage1FastModel(nn.Module):
    """Joint Stage 1 container for ``FastGaitTCN`` and ``LightweightVisionEncoder``."""

    def __init__(self):
        super().__init__()
        self.fast_tcn = FastGaitTCN()
        self.vision_encoder = LightweightVisionEncoder()
        self.vision_stair_head = nn.Linear(128, 1)

    def forward(
        self,
        imu: torch.Tensor,
        imu_valid: torch.Tensor | None = None,
        imu_age: torch.Tensor | None = None,
        vision_image: torch.Tensor | None = None,
        vision_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.fast_tcn(imu, valid=imu_valid, age=imu_age)
        if vision_image is not None:
            v_tokens = self.vision_encoder(vision_image, valid=vision_valid)
            v_prob = self.vision_stair_head(v_tokens.mean(dim=1)).sigmoid().squeeze(-1)
            out["vision_tokens"] = v_tokens
            out["vision_stair_prob"] = v_prob
        return out


class Stage1Trainer:
    """Stage 1 trainer with AdamW, gradient accumulation, clipping, and checkpoints."""

    def __init__(self, config: Stage1Config | None = None, model: Stage1FastModel | None = None):
        self.config = config or Stage1Config()
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        self.device = resolve_device(self.config.device)
        self.model = (model or Stage1FastModel()).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.epoch = 0
        self.history: list[dict[str, float]] = []
        self._loader_generator = torch.Generator()
        self._loader_generator.manual_seed(self.config.seed)

    def _compute_batch_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        ci = batch["controller_inputs"]
        tg = batch["targets"]
        imu = ci["imu"].to(self.device, non_blocking=True)
        imu_valid = ci["imu_valid"].to(self.device, non_blocking=True)
        imu_age = ci["imu_age"].to(self.device, non_blocking=True)
        vision_image = ci["vision_image"].to(self.device, non_blocking=True)
        vision_valid = ci["vision_valid"].to(self.device, non_blocking=True)

        out = self.model(
            imu=imu,
            imu_valid=imu_valid,
            imu_age=imu_age,
            vision_image=vision_image,
            vision_valid=vision_valid,
        )
        target = {
            "phase_unit": tg["phase_unit"].to(self.device, non_blocking=True),
            "toe_off_probability": tg["toe_off_probability"].to(self.device, non_blocking=True),
            "motion_class": tg["motion_class"].to(self.device, non_blocking=True),
        }
        valid = tg["valid"].to(self.device, non_blocking=True)
        motion_valid = tg["motion_valid"].to(self.device, non_blocking=True)
        vision_target = tg["vision_stair_target"].to(self.device, non_blocking=True)

        loss_fast = L_fast(out, target, valid=valid, motion_valid=motion_valid)
        loss_vision = binary(out["vision_stair_prob"], vision_target, mask=vision_valid)
        total = loss_fast + self.config.vision_loss_weight * loss_vision
        return total, {
            "loss": float(total.detach().item()),
            "fast_loss": float(loss_fast.detach().item()),
            "vision_loss": float(loss_vision.detach().item()),
        }

    def _compute_batch_loss_weighted(
        self,
        batch: dict[str, Any],
        group_valid_den: int,
        group_motion_den: int,
        group_vision_den: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ci = batch["controller_inputs"]
        tg = batch["targets"]
        imu = ci["imu"].to(self.device, non_blocking=True)
        imu_valid = ci["imu_valid"].to(self.device, non_blocking=True)
        imu_age = ci["imu_age"].to(self.device, non_blocking=True)
        vision_image = ci["vision_image"].to(self.device, non_blocking=True)
        vision_valid = ci["vision_valid"].to(self.device, non_blocking=True).bool()

        out = self.model(
            imu=imu,
            imu_valid=imu_valid,
            imu_age=imu_age,
            vision_image=vision_image,
            vision_valid=vision_valid,
        )
        valid = tg["valid"].to(self.device, non_blocking=True).bool()
        motion_valid = tg["motion_valid"].to(self.device, non_blocking=True).bool()
        target_phase = tg["phase_unit"].to(self.device, non_blocking=True)
        target_toe = tg["toe_off_probability"].to(self.device, non_blocking=True)
        target_motion = tg["motion_class"].to(self.device, non_blocking=True)
        vision_target = tg["vision_stair_target"].to(self.device, non_blocking=True)

        p, t = clean_pair(out["phase_unit"], target_phase, valid)
        phase_err = 1.0 - F.cosine_similarity(p, t, dim=-1)
        phase_num = torch.where(valid, phase_err, torch.zeros_like(phase_err)).sum()

        toe_p, toe_t = clean_pair(out["toe_off_probability"], target_toe, valid)
        toe_err = F.binary_cross_entropy(toe_p.clamp(1e-6, 1.0 - 1e-6), toe_t, reduction="none")
        toe_num = torch.where(valid, toe_err, torch.zeros_like(toe_err)).sum()

        logits = torch.where(motion_valid[..., None], out["motion_logits"], 0.0)
        labels = torch.where(motion_valid, target_motion, 0)
        motion_err = F.cross_entropy(
            logits.reshape(-1, 5), labels.reshape(-1).long(), reduction="none"
        ).reshape_as(labels)
        motion_num = torch.where(motion_valid, motion_err, torch.zeros_like(motion_err)).sum()

        vp, vt = clean_pair(out["vision_stair_prob"], vision_target, vision_valid)
        vis_err = F.binary_cross_entropy(vp.clamp(1e-6, 1.0 - 1e-6), vt, reduction="none")
        vision_num = torch.where(vision_valid, vis_err, torch.zeros_like(vis_err)).sum()

        fast_contrib = (
            phase_num / float(group_valid_den)
            + toe_num / float(group_valid_den)
            + motion_num / float(group_motion_den)
        )
        vision_contrib = vision_num / float(group_vision_den)
        total_contrib = fast_contrib + self.config.vision_loss_weight * vision_contrib
        return total_contrib, {
            "loss": float(total_contrib.detach().item()),
            "fast_loss": float(fast_contrib.detach().item()),
            "vision_loss": float(vision_contrib.detach().item()),
        }

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.config.grad_accum_steps
        totals = {"loss": 0.0, "fast_loss": 0.0, "vision_loss": 0.0}
        sample_count = 0
        grad_norm_last = 0.0
        use_exact_terms = getattr(self._compute_batch_loss, "__func__", None) is Stage1Trainer._compute_batch_loss

        for group in iter_accum_groups(loader, accum):
            group_samples = sum(int(b["controller_inputs"]["imu"].shape[0]) for b in group)
            group_samples_safe = max(group_samples, 1)
            group_metrics = {"loss": 0.0, "fast_loss": 0.0, "vision_loss": 0.0}

            if use_exact_terms:
                group_valid_den = max(
                    sum(int(b["targets"]["valid"].bool().sum().item()) for b in group), 1
                )
                group_motion_den = max(
                    sum(int(b["targets"]["motion_valid"].bool().sum().item()) for b in group), 1
                )
                group_vision_den = max(
                    sum(int(b["controller_inputs"]["vision_valid"].bool().sum().item()) for b in group), 1
                )
                for batch in group:
                    contrib, metrics = self._compute_batch_loss_weighted(
                        batch, group_valid_den, group_motion_den, group_vision_den
                    )
                    if not torch.isfinite(contrib):
                        raise FloatingPointError("non-finite Stage 1 loss encountered")
                    contrib.backward()
                    for k, v in metrics.items():
                        group_metrics[k] += v
            else:
                for batch in group:
                    loss, metrics = self._compute_batch_loss(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite Stage 1 loss encountered")
                    bsz = int(batch["controller_inputs"]["imu"].shape[0])
                    weight = float(bsz) / float(group_samples_safe)
                    (loss * weight).backward()
                    for k, v in metrics.items():
                        group_metrics[k] += v * weight

            for k, v in group_metrics.items():
                totals[k] += v * group_samples
            sample_count += group_samples

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip_norm
            )
            grad_norm_last = float(grad_norm.item())
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        self.epoch += 1
        denom = max(sample_count, 1)
        avg = {k: (v / denom) for k, v in totals.items()}
        avg["grad_norm"] = grad_norm_last
        avg["epoch"] = float(self.epoch)
        self.history.append(avg)
        return avg

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        phase_num = 0.0
        toe_num = 0.0
        valid_den = 0.0
        motion_num = 0.0
        motion_den = 0.0
        vision_num = 0.0
        vision_den = 0.0

        for batch in loader:
            ci = batch["controller_inputs"]
            tg = batch["targets"]
            imu = ci["imu"].to(self.device, non_blocking=True)
            imu_valid = ci["imu_valid"].to(self.device, non_blocking=True)
            imu_age = ci["imu_age"].to(self.device, non_blocking=True)
            vision_image = ci["vision_image"].to(self.device, non_blocking=True)
            vision_valid = ci["vision_valid"].to(self.device, non_blocking=True).bool()

            out = self.model(
                imu=imu,
                imu_valid=imu_valid,
                imu_age=imu_age,
                vision_image=vision_image,
                vision_valid=vision_valid,
            )
            valid = tg["valid"].to(self.device, non_blocking=True).bool()
            motion_valid = tg["motion_valid"].to(self.device, non_blocking=True).bool()
            target_phase = tg["phase_unit"].to(self.device, non_blocking=True)
            target_toe = tg["toe_off_probability"].to(self.device, non_blocking=True)
            target_motion = tg["motion_class"].to(self.device, non_blocking=True)
            vision_target = tg["vision_stair_target"].to(self.device, non_blocking=True)

            p, t = clean_pair(out["phase_unit"], target_phase, valid)
            phase_err = 1.0 - F.cosine_similarity(p, t, dim=-1)
            phase_num += float(torch.where(valid, phase_err, torch.zeros_like(phase_err)).sum().item())

            toe_p, toe_t = clean_pair(out["toe_off_probability"], target_toe, valid)
            toe_err = F.binary_cross_entropy(toe_p.clamp(1e-6, 1.0 - 1e-6), toe_t, reduction="none")
            toe_num += float(torch.where(valid, toe_err, torch.zeros_like(toe_err)).sum().item())
            valid_den += float(valid.sum().item())

            logits = torch.where(motion_valid[..., None], out["motion_logits"], 0.0)
            labels = torch.where(motion_valid, target_motion, 0)
            motion_err = F.cross_entropy(
                logits.reshape(-1, 5), labels.reshape(-1).long(), reduction="none"
            ).reshape_as(labels)
            motion_num += float(torch.where(motion_valid, motion_err, torch.zeros_like(motion_err)).sum().item())
            motion_den += float(motion_valid.sum().item())

            vp, vt = clean_pair(out["vision_stair_prob"], vision_target, vision_valid)
            vis_err = F.binary_cross_entropy(vp.clamp(1e-6, 1.0 - 1e-6), vt, reduction="none")
            vision_num += float(torch.where(vision_valid, vis_err, torch.zeros_like(vis_err)).sum().item())
            vision_den += float(vision_valid.sum().item())

        fast_loss = (
            (phase_num / max(valid_den, 1.0))
            + (toe_num / max(valid_den, 1.0))
            + (motion_num / max(motion_den, 1.0))
        )
        vision_loss = vision_num / max(vision_den, 1.0)
        total_loss = fast_loss + self.config.vision_loss_weight * vision_loss
        return {
            "loss": total_loss,
            "fast_loss": fast_loss,
            "vision_loss": vision_loss,
        }

    def fit(
        self,
        train_dataset: Stage1FastDataset,
        val_dataset: Stage1FastDataset | None = None,
        epochs: int | None = None,
    ) -> list[dict[str, float]]:
        num_epochs = self.config.epochs if epochs is None else int(epochs)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            generator=self._loader_generator,
        )
        val_loader = (
            DataLoader(val_dataset, batch_size=self.config.micro_batch_size, shuffle=False)
            if val_dataset is not None
            else None
        )
        records: list[dict[str, float]] = []
        for _ in range(num_epochs):
            rec = self.train_epoch(train_loader)
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                rec = {**rec, **{f"val_{k}": v for k, v in val_metrics.items()}}
            records.append(rec)
        return records

    def save_checkpoint(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": "stage1_fast",
            "epoch": self.epoch,
            "config": asdict(self.config),
            "model_state_dict": self.model.state_dict(),
            "fast_tcn_state_dict": self.model.fast_tcn.state_dict(),
            "vision_encoder_state_dict": self.model.vision_encoder.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "rng_state": capture_rng_state(self.device),
            "loader_rng_state": self._loader_generator.get_state(),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("stage") != "stage1_fast":
            raise ValueError(f"expected stage1_fast checkpoint, got {payload.get('stage')!r}")
        if "config" in payload and isinstance(payload["config"], dict):
            cfg_dict = dict(payload["config"])
            cfg_dict["device"] = str(self.device)
            self.config = Stage1Config(**cfg_dict)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.epoch = int(payload.get("epoch", 0))
        self.history = list(payload.get("history", []))
        restore_rng_state(payload.get("rng_state"), self.device)
        if "loader_rng_state" in payload and payload["loader_rng_state"] is not None:
            self._loader_generator.set_state(
                torch.as_tensor(payload["loader_rng_state"], dtype=torch.uint8).cpu()
            )
        else:
            self._loader_generator.manual_seed(self.config.seed + self.epoch)
        return payload


@torch.no_grad()
def predict_phase_dataset(
    model: Stage1FastModel,
    dataset: Stage1FastDataset,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run inference over a ``Stage1FastDataset`` and return numpy predictions."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    phase_units, toe_offs, motion_logits, t_ns_list = [], [], [], []
    scenarios, trial_ids, group_ids, sample_ids = [], [], [], []
    for batch in loader:
        ci = batch["controller_inputs"]
        out = model(
            imu=ci["imu"].to(device),
            imu_valid=ci["imu_valid"].to(device),
            imu_age=ci["imu_age"].to(device),
            vision_image=ci["vision_image"].to(device),
            vision_valid=ci["vision_valid"].to(device),
        )
        phase_units.append(out["phase_unit"].cpu().numpy())
        toe_offs.append(out["toe_off_probability"].cpu().numpy())
        motion_logits.append(out["motion_logits"].cpu().numpy())
        t_ns_list.append(batch["meta"]["t_ns"].numpy())
        scenarios.extend(list(batch["meta"]["scenario"]))
        trial_ids.extend(list(batch["meta"]["trial_id"]))
        group_ids.extend(list(batch["meta"]["group_id"]))
        sample_ids.extend(list(batch["meta"]["sample_id"]))
    return {
        "phase_unit": np.concatenate(phase_units, axis=0) if phase_units else np.zeros((0, 2, 2), dtype=np.float32),
        "toe_off_probability": np.concatenate(toe_offs, axis=0) if toe_offs else np.zeros((0, 2), dtype=np.float32),
        "motion_logits": np.concatenate(motion_logits, axis=0) if motion_logits else np.zeros((0, 5), dtype=np.float32),
        "t_ns": np.concatenate(t_ns_list, axis=0) if t_ns_list else np.zeros((0,), dtype=np.int64),
        "scenarios": scenarios,
        "trial_ids": trial_ids,
        "group_ids": group_ids,
        "sample_ids": sample_ids,
    }


def out_of_fold_phase_predictions(
    trials: Sequence[SyntheticTrial],
    config: Stage1Config | None = None,
    n_folds: int = 3,
    augmentation: PhysicsAugmentationPipeline | None = None,
) -> dict[str, Any]:
    """Generate leak-free grouped out-of-fold phase predictions across trials.

    Trials are grouped by stable group identity (``subject_id`` when present, else
    ``trial_id``). Duplicate trial identities or cross-fold group leakage raise
    ``ValueError``. Predictions for every group come strictly from a model trained
    on the remaining ``n_folds - 1`` folds.
    """
    trials = list(trials)
    if n_folds < 2 or len(trials) < n_folds:
        raise ValueError(f"need at least n_folds={n_folds} trials, got {len(trials)}")

    seen_obj_ids: set[int] = set()
    trial_ids: list[str] = []
    group_ids: list[str] = []
    trial_snap_obj_ids: list[set[int]] = []
    trial_snap_fps: list[set[str]] = []
    for tr in trials:
        if id(tr) in seen_obj_ids:
            raise ValueError(f"duplicate trial object detected in OOF split: {tr.name!r}")
        seen_obj_ids.add(id(tr))
        trial_ids.append(trial_identity(tr))
        group_ids.append(trial_group_id(tr))
        trial_snap_obj_ids.append({id(s) for s in tr.snapshots})
        trial_snap_fps.append({snapshot_fingerprint(s) for s in tr.snapshots})

    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("duplicate trial_id detected in OOF split; refusing to leak across folds")

    # Verify snapshot-level disjointness across all trials so overlapping slices
    # of the same trial (even without explicit shared trial_id/subject_id) cannot leak.
    for i in range(len(trials)):
        for j in range(i + 1, len(trials)):
            if (trial_snap_obj_ids[i] & trial_snap_obj_ids[j]) or (
                trial_snap_fps[i] & trial_snap_fps[j]
            ):
                raise ValueError(
                    f"Overlapping snapshots detected across trials/folds: "
                    f"{trial_ids[i]!r} and {trial_ids[j]!r}"
                )

    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        group_to_indices.setdefault(gid, []).append(idx)

    if len(group_to_indices) < n_folds:
        raise ValueError(
            f"need at least n_folds={n_folds} distinct groups (subject_id/trial_id), "
            f"got {len(group_to_indices)}"
        )

    # Deterministic balanced greedy group-to-fold assignment
    sorted_groups = sorted(group_to_indices.keys(), key=lambda g: (-len(group_to_indices[g]), g))
    fold_loads = [0] * n_folds
    group_to_fold: dict[str, int] = {}
    for gid in sorted_groups:
        target_fold = min(range(n_folds), key=lambda f: (fold_loads[f], f))
        group_to_fold[gid] = target_fold
        fold_loads[target_fold] += len(group_to_indices[gid])

    fold_ids = [group_to_fold[gid] for gid in group_ids]
    cfg = config or Stage1Config(epochs=2)

    all_phase, all_toe, all_motion, all_t_ns = [], [], [], []
    all_scenarios, all_trial_ids, all_group_ids, all_sample_ids, all_folds = [], [], [], [], []
    fold_metrics: list[dict[str, float]] = []

    for fold in range(n_folds):
        train_idx = [i for i, f in enumerate(fold_ids) if f != fold]
        val_idx = [i for i, f in enumerate(fold_ids) if f == fold]
        train_groups = {group_ids[i] for i in train_idx}
        val_groups = {group_ids[i] for i in val_idx}
        train_tids = {trial_ids[i] for i in train_idx}
        val_tids = {trial_ids[i] for i in val_idx}
        if (train_groups & val_groups) or (train_tids & val_tids):
            raise ValueError("cross-fold group or trial leakage detected in OOF split")
        train_snap_objs = set().union(*(trial_snap_obj_ids[i] for i in train_idx))
        val_snap_objs = set().union(*(trial_snap_obj_ids[i] for i in val_idx))
        train_snap_hashes = set().union(*(trial_snap_fps[i] for i in train_idx))
        val_snap_hashes = set().union(*(trial_snap_fps[i] for i in val_idx))
        if (train_snap_objs & val_snap_objs) or (train_snap_hashes & val_snap_hashes):
            raise ValueError("Overlapping snapshots detected across trials/folds")

        train_trials = [trials[i] for i in train_idx]
        val_trials = [trials[i] for i in val_idx]
        train_ds = Stage1FastDataset(
            train_trials,
            window_len=cfg.window_len,
            stride=cfg.stride,
            augmentation=augmentation,
            seed=cfg.seed + fold * 101,
        )
        val_ds = Stage1FastDataset(
            val_trials,
            window_len=cfg.window_len,
            stride=cfg.stride,
            augmentation=None,
            seed=cfg.seed + fold * 101,
        )
        trainer = Stage1Trainer(config=Stage1Config(**{**asdict(cfg), "seed": cfg.seed + fold}))
        hist = trainer.fit(train_ds, val_ds)
        fold_metrics.append(hist[-1])
        preds = predict_phase_dataset(trainer.model, val_ds, trainer.device, batch_size=cfg.micro_batch_size)
        all_phase.append(preds["phase_unit"])
        all_toe.append(preds["toe_off_probability"])
        all_motion.append(preds["motion_logits"])
        all_t_ns.append(preds["t_ns"])
        all_scenarios.extend(preds["scenarios"])
        all_trial_ids.extend(preds["trial_ids"])
        all_group_ids.extend(preds["group_ids"])
        all_sample_ids.extend(preds["sample_ids"])
        all_folds.extend([fold] * len(preds["scenarios"]))

    return {
        "phase_unit": np.concatenate(all_phase, axis=0),
        "toe_off_probability": np.concatenate(all_toe, axis=0),
        "motion_logits": np.concatenate(all_motion, axis=0),
        "t_ns": np.concatenate(all_t_ns, axis=0),
        "scenarios": all_scenarios,
        "trial_ids": all_trial_ids,
        "group_ids": all_group_ids,
        "sample_ids": all_sample_ids,
        "fold_ids": np.asarray(all_folds, dtype=np.int64),
        "fold_metrics": fold_metrics,
    }
