"""Stage 2 offline masked teacher feature cache & ``TinyIMUStudent`` distillation.

Uses ``IMUDINOTeacherAdapter`` interface for frozen teacher extraction and trains
``TinyIMUStudent`` with:
    L_KD = L_cosine + 0.25 * L_feature + 0.5 * L_task

Includes ``SyntheticMockTeacher`` strictly flagged as synthetic-only for
end-to-end pipeline smoke testing when external IMUDINO weights are absent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..models.imu_teacher import IMUDINOTeacherAdapter
from ..models.tiny_student import TinyIMUStudent
from .dataset import Stage2DistillDataset
from .losses import clean_pair, kd_loss
from .train_fast import accum_group_size, capture_rng_state, iter_accum_groups, resolve_device, restore_rng_state


def _teacher_fingerprint(teacher: IMUDINOTeacherAdapter) -> str:
    """Compute a deterministic fingerprint of teacher class, dimensions, weights path, and parameters."""
    h = hashlib.sha256()
    h.update(teacher.__class__.__name__.encode("utf-8"))
    h.update(b"|")
    h.update(str(int(getattr(teacher, "feature_dim", 0))).encode("utf-8"))
    h.update(b"|")
    h.update(str(getattr(teacher, "weights_path", "")).encode("utf-8"))
    h.update(b"|")
    is_mock = bool(
        getattr(teacher, "is_synthetic_mock", False)
        or getattr(getattr(teacher, "backend", None), "IS_SYNTHETIC_MOCK", False)
    )
    h.update(b"mock" if is_mock else b"real")
    for name, param in sorted(teacher.state_dict().items()):
        h.update(b"|")
        h.update(name.encode("utf-8"))
        arr = param.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


class SyntheticMockTeacher(nn.Module):
    """STRICTLY SYNTHETIC-ONLY mock backend implementing the IMUDINO teacher contract.

    Contract: ``forward(imu=[2B, 128, 6], patch_mask=[2B, 8]) -> [2B, 8, feature_dim]``.
    Honors ``patch_mask`` as an attention key mask and zeroes unobserved patches.
    NEVER use for real scientific evaluation or claim as pretrained IMUDINO.
    """

    IS_SYNTHETIC_MOCK: bool = True
    SYNTHETIC_ONLY_NOTICE: str = (
        "SYNTHETIC_MOCK_TEACHER_ONLY: for pipeline smoke testing only; "
        "not a pretrained IMUDINO foundation model."
    )

    def __init__(self, feature_dim: int = 192, num_heads: int = 4):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by num_heads")
        self.feature_dim = int(feature_dim)
        self.patch_embed = nn.Linear(16 * 6, self.feature_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 8, self.feature_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=num_heads,
            dim_feedforward=self.feature_dim * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, imu: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        if imu.ndim != 3 or imu.shape[1:] != (128, 6):
            raise ValueError(f"expected imu [N, 128, 6], got {tuple(imu.shape)}")
        if patch_mask.shape != (imu.shape[0], 8):
            raise ValueError(f"expected patch_mask [N, 8], got {tuple(patch_mask.shape)}")
        mask = patch_mask.bool()
        patches = imu.reshape(imu.shape[0], 8, 96)
        h = self.patch_embed(patches) + self.pos_embed
        safe = mask.clone()
        safe[~safe.any(dim=-1), 0] = True
        h = self.encoder(h, src_key_padding_mask=~safe)
        return h.masked_fill(~mask[..., None], 0.0)


def build_synthetic_mock_teacher_adapter(
    weights_dir: str | Path,
    feature_dim: int = 192,
    seed: int = 7,
) -> IMUDINOTeacherAdapter:
    """Create a strictly flagged synthetic-only ``IMUDINOTeacherAdapter`` for smoke tests."""
    torch.manual_seed(seed)
    backend = SyntheticMockTeacher(feature_dim=feature_dim)
    weights_path = Path(weights_dir) / f"synthetic_mock_imudino_d{feature_dim}_s{seed}.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backend.state_dict(), weights_path)
    adapter = IMUDINOTeacherAdapter(
        backend=SyntheticMockTeacher(feature_dim=feature_dim),
        weights_path=weights_path,
        feature_dim=feature_dim,
    )
    adapter.is_synthetic_mock = True
    return adapter


class OfflineTeacherFeatureCache:
    """Offline cache of frozen masked teacher patch tokens and task targets,
    bound to stable sample keys and dataset/augmentation/teacher fingerprints.
    """

    def __init__(
        self,
        teacher_tokens: torch.Tensor,
        patch_mask: torch.Tensor,
        teacher_task: torch.Tensor,
        metadata: dict[str, Any] | None = None,
        sample_keys: tuple[str, ...] | list[str] | None = None,
    ):
        self.teacher_tokens = teacher_tokens.detach().cpu()
        self.patch_mask = patch_mask.detach().cpu().bool()
        self.teacher_task = teacher_task.detach().cpu()
        self.metadata = dict(metadata or {})
        raw_keys = sample_keys if sample_keys is not None else self.metadata.get("sample_keys")
        if raw_keys is None:
            raise ValueError("OfflineTeacherFeatureCache requires explicit stable sample_keys")
        self.sample_keys: tuple[str, ...] = tuple(str(k) for k in raw_keys)
        if len(self.sample_keys) != int(self.teacher_tokens.shape[0]):
            raise ValueError(
                f"sample_keys length ({len(self.sample_keys)}) != teacher_tokens rows ({self.teacher_tokens.shape[0]})"
            )
        if len(set(self.sample_keys)) != len(self.sample_keys):
            raise ValueError("duplicate sample_keys detected in OfflineTeacherFeatureCache")
        self._key_to_idx: dict[str, int] = {k: i for i, k in enumerate(self.sample_keys)}
        self.metadata["sample_keys"] = list(self.sample_keys)

    @property
    def feature_dim(self) -> int:
        return int(self.teacher_tokens.shape[-1])

    def __len__(self) -> int:
        return int(self.teacher_tokens.shape[0])

    def validate_dataset(self, dataset: Stage2DistillDataset) -> None:
        """Strictly verify dataset length, fingerprint, and ordered sample_keys against this cache."""
        if len(dataset) != len(self):
            raise ValueError(
                f"teacher cache size ({len(self)}) does not match dataset size ({len(dataset)})"
            )
        expected_fp = self.metadata.get("dataset_fingerprint")
        actual_fp = dataset.fingerprint()
        if not expected_fp or expected_fp != actual_fp:
            raise ValueError(
                f"teacher cache dataset_fingerprint mismatch: cache={expected_fp!r}, dataset={actual_fp!r}"
            )
        if tuple(dataset.sample_keys) != self.sample_keys:
            raise ValueError("teacher cache sample_keys order/identity does not match dataset")

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        teacher: IMUDINOTeacherAdapter,
        dataset: Stage2DistillDataset,
        batch_size: int = 32,
        device: str = "auto",
        save_path: str | Path | None = None,
    ) -> "OfflineTeacherFeatureCache":
        dev = resolve_device(device)
        teacher = teacher.to(dev).eval()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        tokens_list, masks_list, tasks_list, keys_list = [], [], [], []
        for batch in loader:
            ci = batch["controller_inputs"]
            tg = batch["targets"]
            imu = ci["imu"].to(dev)
            imu_mask = ci["imu_mask"].to(dev)
            out = teacher(imu, imu_mask)
            tokens_list.append(out["tokens"].cpu())
            masks_list.append(out["patch_mask"].cpu())
            tasks_list.append(tg["task_target"].cpu())
            keys_list.extend(list(batch["sample_key"]))

        teacher_tokens = torch.cat(tokens_list, dim=0)
        patch_mask = torch.cat(masks_list, dim=0)
        teacher_task = torch.cat(tasks_list, dim=0)
        is_mock = bool(
            getattr(teacher, "is_synthetic_mock", False)
            or getattr(getattr(teacher, "backend", None), "IS_SYNTHETIC_MOCK", False)
        )
        cache = cls(
            teacher_tokens=teacher_tokens,
            patch_mask=patch_mask,
            teacher_task=teacher_task,
            sample_keys=keys_list,
            metadata={
                "num_samples": int(teacher_tokens.shape[0]),
                "feature_dim": int(teacher_tokens.shape[-1]),
                "synthetic_only": is_mock,
                "dataset_fingerprint": dataset.fingerprint(),
                "teacher_fingerprint": _teacher_fingerprint(teacher),
            },
        )
        if save_path is not None:
            cache.save(save_path)
        return cache

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "teacher_tokens": self.teacher_tokens,
                "patch_mask": self.patch_mask,
                "teacher_task": self.teacher_task,
                "sample_keys": list(self.sample_keys),
                "metadata": self.metadata,
            },
            out_path,
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "OfflineTeacherFeatureCache":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            teacher_tokens=payload["teacher_tokens"],
            patch_mask=payload["patch_mask"],
            teacher_task=payload["teacher_task"],
            metadata=payload.get("metadata", {}),
            sample_keys=payload.get("sample_keys"),
        )


@dataclass(frozen=True)
class Stage2Config:
    epochs: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    micro_batch_size: int = 16
    grad_accum_steps: int = 2
    w_cosine: float = 1.0
    w_feature: float = 0.25
    w_task: float = 0.5
    torque_scale: float = 1.0
    device: str = "auto"
    seed: int = 13


class StudentDistillWrapper(nn.Module):
    """Wraps ``TinyIMUStudent`` with feature alignment projection and bilateral task head."""

    def __init__(self, teacher_feature_dim: int = 192, student: TinyIMUStudent | None = None):
        super().__init__()
        self.student = student or TinyIMUStudent()
        self.teacher_feature_dim = int(teacher_feature_dim)
        self.feature_proj = (
            nn.Identity()
            if self.teacher_feature_dim == 192
            else nn.Linear(192, self.teacher_feature_dim)
        )
        self.task_head = nn.Linear(128, 1)

    def forward(self, imu: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.student(imu, mask)
        patch_mask = out["patch_mask"]
        aligned = self.feature_proj(out["tokens"]).masked_fill(~patch_mask[..., None], 0.0)
        # Pool observed patches per leg -> [B, 2, 128] -> [B, 2]
        denom = patch_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(out["projected"].dtype)
        pooled = out["projected"].sum(dim=2) / denom
        task_pred = self.task_head(pooled).squeeze(-1)
        return {
            **out,
            "aligned_tokens": aligned,
            "task_pred": task_pred,
        }


class Stage2DistillationTrainer:
    """Stage 2 distillation trainer minimizing ``L_KD = L_cosine + 0.25 L_feature + 0.5 L_task``."""

    def __init__(
        self,
        teacher_feature_dim: int = 192,
        config: Stage2Config | None = None,
        student: TinyIMUStudent | None = None,
    ):
        self.config = config or Stage2Config()
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        self.device = resolve_device(self.config.device)
        self.model = StudentDistillWrapper(teacher_feature_dim=teacher_feature_dim, student=student).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.epoch = 0
        self.history: list[dict[str, float]] = []
        self._loader_generator = torch.Generator()
        self._loader_generator.manual_seed(self.config.seed)

    def _resolve_cache_indices(
        self, batch: dict[str, Any], cache: OfflineTeacherFeatureCache
    ) -> torch.Tensor:
        if "sample_key" not in batch:
            raise ValueError("batch missing required stable 'sample_key' for teacher cache validation")
        sample_ids = batch["sample_id"].long().tolist()
        sample_keys = list(batch["sample_key"])
        if len(sample_ids) != len(sample_keys):
            raise ValueError("batch sample_id and sample_key length mismatch")
        for sid, skey in zip(sample_ids, sample_keys):
            if sid < 0 or sid >= len(cache):
                raise ValueError(f"sample_id {sid} out of range for teacher cache of size {len(cache)}")
            if cache.sample_keys[sid] != skey:
                raise ValueError(
                    f"teacher cache sample_key mismatch at sample_id={sid}: "
                    f"expected {cache.sample_keys[sid]!r}, got {skey!r}"
                )
        return torch.tensor(sample_ids, dtype=torch.long)

    def _batch_loss(self, batch: dict[str, Any], cache: OfflineTeacherFeatureCache) -> torch.Tensor:
        ci = batch["controller_inputs"]
        tg = batch["targets"]
        sample_ids = self._resolve_cache_indices(batch, cache)

        imu = ci["imu"].to(self.device, non_blocking=True)
        imu_mask = ci["imu_mask"].to(self.device, non_blocking=True)
        teacher_tokens = cache.teacher_tokens[sample_ids].to(self.device, non_blocking=True)
        teacher_mask = cache.patch_mask[sample_ids].to(self.device, non_blocking=True)
        teacher_task = cache.teacher_task[sample_ids].to(self.device, non_blocking=True)
        task_valid = tg["task_valid"].to(self.device, non_blocking=True)

        out = self.model(imu, imu_mask)
        valid_patches = out["patch_mask"] & teacher_mask
        return kd_loss(
            student=out["aligned_tokens"],
            teacher=teacher_tokens,
            student_task=out["task_pred"],
            teacher_task=teacher_task,
            valid=valid_patches,
            task_valid=task_valid,
            torque_scale=self.config.torque_scale,
            w_cosine=self.config.w_cosine,
            w_feature=self.config.w_feature,
            w_task=self.config.w_task,
        )

    def _batch_loss_weighted(
        self,
        batch: dict[str, Any],
        cache: OfflineTeacherFeatureCache,
        sample_ids: torch.Tensor,
        group_cos_den: int,
        group_feat_den: int,
        group_task_den: int,
    ) -> torch.Tensor:
        ci = batch["controller_inputs"]
        tg = batch["targets"]

        imu = ci["imu"].to(self.device, non_blocking=True)
        imu_mask = ci["imu_mask"].to(self.device, non_blocking=True)
        teacher_tokens = cache.teacher_tokens[sample_ids].to(self.device, non_blocking=True)
        teacher_mask = cache.patch_mask[sample_ids].to(self.device, non_blocking=True)
        teacher_task = cache.teacher_task[sample_ids].to(self.device, non_blocking=True)
        task_valid = tg["task_valid"].to(self.device, non_blocking=True).bool()

        out = self.model(imu, imu_mask)
        valid_patches = (out["patch_mask"] & teacher_mask).bool()
        s, t = clean_pair(out["aligned_tokens"], teacher_tokens.detach(), valid_patches)

        cos_err = 1.0 - F.cosine_similarity(s, t, dim=-1)
        cos_num = torch.where(valid_patches, cos_err, torch.zeros_like(cos_err)).sum()

        feat_mask = valid_patches.unsqueeze(-1).expand_as(s)
        feat_err = (s - t).square()
        feat_num = torch.where(feat_mask, feat_err, torch.zeros_like(feat_err)).sum()

        st, tt = clean_pair(out["task_pred"], teacher_task.detach(), task_valid)
        t_mask = task_valid.unsqueeze(-1).expand_as(st) if task_valid.ndim < st.ndim else task_valid
        t_err = ((st - tt) / self.config.torque_scale).square()
        task_num = torch.where(t_mask, t_err, torch.zeros_like(t_err)).sum()

        return (
            self.config.w_cosine * (cos_num / float(group_cos_den))
            + self.config.w_feature * (feat_num / float(group_feat_den))
            + self.config.w_task * (task_num / float(group_task_den))
        )

    def train_epoch(self, loader: DataLoader, cache: OfflineTeacherFeatureCache) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.config.grad_accum_steps
        total_loss = 0.0
        sample_count = 0
        grad_norm_last = 0.0
        use_exact_terms = getattr(self._batch_loss, "__func__", None) is Stage2DistillationTrainer._batch_loss
        task_dim = int(cache.teacher_task.shape[-1]) if cache.teacher_task.ndim > 1 else 1

        for group in iter_accum_groups(loader, accum):
            group_samples = sum(int(b["controller_inputs"]["imu"].shape[0]) for b in group)
            group_samples_safe = max(group_samples, 1)
            group_loss = 0.0

            if use_exact_terms:
                resolved_ids = [self._resolve_cache_indices(b, cache) for b in group]
                cos_den_sum = 0
                task_den_sum = 0
                for b, sids in zip(group, resolved_ids):
                    imu_mask = b["controller_inputs"]["imu_mask"].bool()
                    student_pm = imu_mask.reshape(imu_mask.shape[0], 2, 8, 16).any(dim=-1)
                    teacher_pm = cache.patch_mask[sids].bool()
                    cos_den_sum += int((student_pm & teacher_pm).sum().item())
                    tv = b["targets"]["task_valid"].bool()
                    if tv.ndim == 1:
                        task_den_sum += int(tv.sum().item()) * task_dim
                    else:
                        task_den_sum += int(tv.sum().item())
                group_cos_den = max(cos_den_sum, 1)
                group_feat_den = max(cos_den_sum * cache.feature_dim, 1)
                group_task_den = max(task_den_sum, 1)

                for b, sids in zip(group, resolved_ids):
                    contrib = self._batch_loss_weighted(
                        b, cache, sids, group_cos_den, group_feat_den, group_task_den
                    )
                    if not torch.isfinite(contrib):
                        raise FloatingPointError("non-finite Stage 2 KD loss encountered")
                    contrib.backward()
                    group_loss += float(contrib.detach().item())
            else:
                for b in group:
                    loss = self._batch_loss(b, cache)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite Stage 2 KD loss encountered")
                    bsz = int(b["controller_inputs"]["imu"].shape[0])
                    weight = float(bsz) / float(group_samples_safe)
                    (loss * weight).backward()
                    group_loss += float(loss.detach().item()) * weight

            total_loss += group_loss * group_samples
            sample_count += group_samples

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip_norm
            )
            grad_norm_last = float(grad_norm.item())
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        self.epoch += 1
        rec = {
            "epoch": float(self.epoch),
            "kd_loss": total_loss / max(sample_count, 1),
            "grad_norm": grad_norm_last,
        }
        self.history.append(rec)
        return rec

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, cache: OfflineTeacherFeatureCache) -> dict[str, float]:
        """Batch-size-invariant evaluation accumulating exact weighted numerators and denominators."""
        self.model.eval()
        cos_num = 0.0
        cos_den = 0.0
        feat_num = 0.0
        feat_den = 0.0
        task_num = 0.0
        task_den = 0.0

        for batch in loader:
            ci = batch["controller_inputs"]
            tg = batch["targets"]
            sample_ids = self._resolve_cache_indices(batch, cache)
            imu = ci["imu"].to(self.device, non_blocking=True)
            imu_mask = ci["imu_mask"].to(self.device, non_blocking=True)
            teacher_tokens = cache.teacher_tokens[sample_ids].to(self.device, non_blocking=True)
            teacher_mask = cache.patch_mask[sample_ids].to(self.device, non_blocking=True)
            teacher_task = cache.teacher_task[sample_ids].to(self.device, non_blocking=True)
            task_valid = tg["task_valid"].to(self.device, non_blocking=True).bool()

            out = self.model(imu, imu_mask)
            valid_patches = (out["patch_mask"] & teacher_mask).bool()
            s, t = clean_pair(out["aligned_tokens"], teacher_tokens, valid_patches)

            cos_err = 1.0 - F.cosine_similarity(s, t, dim=-1)
            cos_num += float(torch.where(valid_patches, cos_err, torch.zeros_like(cos_err)).sum().item())
            cos_den += float(valid_patches.sum().item())

            feat_mask = valid_patches.unsqueeze(-1).expand_as(s)
            feat_err = (s - t).square()
            feat_num += float(torch.where(feat_mask, feat_err, torch.zeros_like(feat_err)).sum().item())
            feat_den += float(feat_mask.sum().item())

            st, tt = clean_pair(out["task_pred"], teacher_task, task_valid)
            t_mask = task_valid.unsqueeze(-1).expand_as(st) if task_valid.ndim < st.ndim else task_valid
            t_err = ((st - tt) / self.config.torque_scale).square()
            task_num += float(torch.where(t_mask, t_err, torch.zeros_like(t_err)).sum().item())
            task_den += float(t_mask.sum().item())

        cosine = cos_num / max(cos_den, 1.0)
        feature = feat_num / max(feat_den, 1.0)
        task = task_num / max(task_den, 1.0)
        total = (
            self.config.w_cosine * cosine
            + self.config.w_feature * feature
            + self.config.w_task * task
        )
        return {
            "kd_loss": total,
            "cosine_loss": cosine,
            "feature_loss": feature,
            "task_loss": task,
        }

    def fit(
        self,
        dataset: Stage2DistillDataset,
        cache: OfflineTeacherFeatureCache,
        epochs: int | None = None,
    ) -> list[dict[str, float]]:
        cache.validate_dataset(dataset)
        num_epochs = self.config.epochs if epochs is None else int(epochs)
        loader = DataLoader(
            dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            generator=self._loader_generator,
        )
        return [self.train_epoch(loader, cache) for _ in range(num_epochs)]

    def save_checkpoint(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "stage": "stage2_distill",
                "epoch": self.epoch,
                "config": asdict(self.config),
                "teacher_feature_dim": self.model.teacher_feature_dim,
                "model_state_dict": self.model.state_dict(),
                "student_state_dict": self.model.student.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
                "rng_state": capture_rng_state(self.device),
                "loader_rng_state": self._loader_generator.get_state(),
            },
            ckpt_path,
        )
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("stage") != "stage2_distill":
            raise ValueError(f"expected stage2_distill checkpoint, got {payload.get('stage')!r}")
        ckpt_dim = int(payload.get("teacher_feature_dim", self.model.teacher_feature_dim))
        if ckpt_dim != self.model.teacher_feature_dim:
            raise ValueError(
                f"checkpoint teacher_feature_dim ({ckpt_dim}) != model ({self.model.teacher_feature_dim})"
            )
        if "config" in payload and isinstance(payload["config"], dict):
            cfg_dict = dict(payload["config"])
            cfg_dict["device"] = str(self.device)
            self.config = Stage2Config(**cfg_dict)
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
