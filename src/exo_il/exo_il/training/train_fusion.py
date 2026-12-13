"""Stage 3 causal multimodal fusion trainer for dual-candidate regression and
conditional flow matching heads.

Training schedule:
1. Phase 1 (Template phase): Train causal fusion backbone, applicability heads,
   and template parameters ``(w, a, d)`` while the residual channel ``r`` is closed.
2. Phase 2 (Residual phase): Freeze template weights and open the bounded residual
   head ``|r| <= residual_limit_nm`` (default 1.0 N m).

Includes a pre-registered comparison report generator comparing
``DualCandidateRegressionHead`` and ``ConditionalFlowMatchingHead`` (2/4/8 Euler steps).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..models.flow import ConditionalFlowMatchingHead
from ..models.fusion import CausalMultimodalFusion
from ..models.heads import ApplicabilityHeads
from ..models.tiny_student import TinyIMUStudent
from ..models.vision import HandheldEncoder, LightweightVisionEncoder
from .dataset import Stage3FusionDataset
from .losses import L_FM, L_fusion, binary, clean_pair, regression
from .train_fast import accum_group_size, capture_rng_state, iter_accum_groups, resolve_device, restore_rng_state


def latent_to_physical_template(
    latent: torch.Tensor,
    max_amplitude: float = 10.0,
    max_phase_offset: float = 0.25,
) -> torch.Tensor:
    """Map unconstrained 3-channel latent template logits ``(..., 3)`` to valid physical
    ``(w, a, d)`` parameters matching ``DualCandidateRegressionHead`` constraints:
    ``w in (0, 1)``, ``a in (0, max_amplitude)``, ``d in (-max_phase_offset, max_phase_offset)``.
    """
    w = torch.sigmoid(latent[..., 0])
    a = torch.sigmoid(latent[..., 1]) * max_amplitude
    d = torch.tanh(latent[..., 2]) * max_phase_offset
    return torch.stack((w, a, d), dim=-1)


def physical_to_latent_template(
    physical: torch.Tensor,
    max_amplitude: float = 10.0,
    max_phase_offset: float = 0.25,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Invert ``latent_to_physical_template`` from physical ``(w, a, d)`` to unconstrained latent space."""
    w_clamped = physical[..., 0].clamp(eps, 1.0 - eps)
    a_clamped = (physical[..., 1] / max_amplitude).clamp(eps, 1.0 - eps)
    d_clamped = (physical[..., 2] / max_phase_offset).clamp(-1.0 + eps, 1.0 - eps)
    z_w = torch.logit(w_clamped)
    z_a = torch.logit(a_clamped)
    z_d = torch.atanh(d_clamped)
    return torch.stack((z_w, z_a, z_d), dim=-1)


@dataclass(frozen=True)
class Stage3Config:
    head_type: str = "regression"  # "regression" or "flow_matching"
    template_epochs: int = 2
    residual_epochs: int = 2
    lr: float = 1e-3
    residual_lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    residual_limit_nm: float = 1.0
    flow_steps: int = 8
    torque_scale: tuple[float, float, float, float] = (1.0, 10.0, 0.25, 1.0)
    freeze_encoders: bool = False
    device: str = "auto"
    seed: int = 23

    def __post_init__(self):
        if self.head_type not in ("regression", "flow_matching"):
            raise ValueError(f"unsupported head_type: {self.head_type}")
        if self.template_epochs < 0 or self.residual_epochs < 0:
            raise ValueError("epoch counts must be non-negative")
        if self.residual_limit_nm <= 0:
            raise ValueError("residual_limit_nm must be positive")
        if len(self.torque_scale) != 4 or any(x <= 0 for x in self.torque_scale):
            raise ValueError("torque_scale must be 4 positive floats")


class Stage3FusionModel(nn.Module):
    """4-block causal multimodal fusion with torque-conditioned history and
    pluggable ``DualCandidateRegressionHead`` or ``ConditionalFlowMatchingHead``.
    """

    def __init__(
        self,
        head_type: str = "regression",
        residual_limit_nm: float = 1.0,
        flow_steps: int = 8,
        student: TinyIMUStudent | None = None,
        vision: LightweightVisionEncoder | None = None,
    ):
        super().__init__()
        if head_type not in ("regression", "flow_matching"):
            raise ValueError(f"unsupported head_type: {head_type}")
        self.head_type = head_type
        self.residual_limit_nm = float(residual_limit_nm)
        self.residual_open = False
        self.max_amplitude = 10.0
        self.max_phase_offset = 0.25

        self.student = student or TinyIMUStudent()
        self.vision = vision or LightweightVisionEncoder()
        self.handheld = HandheldEncoder(input_dim=4)
        self.torque_encoder = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 128),
        )
        self.fusion = CausalMultimodalFusion()

        if head_type == "regression":
            self.applicability = ApplicabilityHeads(input_dim=128)
            self.flow_head = None
            self.prob_head = None
            self.lead_embed = None
        else:
            self.applicability = None
            self.prob_head = nn.Linear(128, 2)
            # Per-lead 24-D template flow (4 knots * 2 joints * 3 template params: w, a, d)
            # in unconstrained latent space; residual channel r is handled separately in Phase 2.
            self.lead_embed = nn.Embedding(2, 128)
            self.flow_head = ConditionalFlowMatchingHead(
                condition_dim=128, action_dim=24, steps=flow_steps
            )

        # Dedicated bounded residual head opened only in Phase 2 after freezing template weights.
        self.residual_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 16),
        )
        # Initialize residual output near zero so opening residual starts smoothly.
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def template_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [
            self.student,
            self.vision,
            self.handheld,
            self.torque_encoder,
            self.fusion,
        ]
        if self.head_type == "regression":
            mods.append(self.applicability)
        else:
            mods.extend([self.prob_head, self.lead_embed, self.flow_head])
        return mods

    def set_phase(self, residual_open: bool, freeze_encoders: bool = False) -> None:
        """Configure Phase 1 (template open, residual closed) or Phase 2 (template frozen, residual open)."""
        self.residual_open = bool(residual_open)
        if not residual_open:
            for m in self.template_modules():
                m.requires_grad_(True)
            if freeze_encoders:
                self.student.requires_grad_(False)
                self.vision.requires_grad_(False)
            self.residual_head.requires_grad_(False)
        else:
            for m in self.template_modules():
                m.requires_grad_(False)
            self.residual_head.requires_grad_(True)

    def encode_context(self, controller_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Assemble 4 causal multimodal blocks [B, 4, 19, 128], fuse causally,
        and condition on causal torque history -> context [B, 128].
        """
        imu_blocks = controller_inputs["imu_blocks"]  # [B, 4, 2, 128, 6]
        imu_masks = controller_inputs["imu_masks"]  # [B, 4, 2, 128]
        vision_images = controller_inputs["vision_images"]  # [B, 4, 3, H, W]
        vision_valid = controller_inputs["vision_valid"]  # [B, 4]
        handheld_features = controller_inputs["handheld_features"]  # [B, 4, 4]
        torque_history = controller_inputs["torque_history"]  # [B, 4, 2]

        b = imu_blocks.shape[0]
        imu_flat = imu_blocks.reshape(b * 4, 2, 128, 6)
        imu_mask_flat = imu_masks.reshape(b * 4, 2, 128)
        st_out = self.student(imu_flat, imu_mask_flat)
        imu_tokens = st_out["projected"].reshape(b, 4, 16, 128)
        imu_tok_valid = st_out["patch_mask"].reshape(b, 4, 16)

        vis_flat = vision_images.reshape(b * 4, *vision_images.shape[2:])
        vis_val_flat = vision_valid.reshape(b * 4)
        vis_tokens = self.vision(vis_flat, valid=vis_val_flat).reshape(b, 4, 2, 128)
        vis_tok_valid = vision_valid.bool().unsqueeze(-1).expand(b, 4, 2)

        hh_tokens = self.handheld(handheld_features.reshape(b * 4, 4)).reshape(b, 4, 1, 128)
        hh_tok_valid = (handheld_features[..., 3] > 0.5).unsqueeze(-1)

        tokens = torch.cat((imu_tokens, vis_tokens, hh_tokens), dim=2)  # [B, 4, 19, 128]
        valid = torch.cat((imu_tok_valid, vis_tok_valid, hh_tok_valid), dim=2)  # [B, 4, 19]

        fused = self.fusion(tokens, valid=valid)  # [B, 4, 19, 128]
        last_valid = valid[:, -1].unsqueeze(-1).to(fused.dtype)
        pooled = (fused[:, -1] * last_valid).sum(dim=1) / last_valid.sum(dim=1).clamp_min(1.0)
        torque_ctx = self.torque_encoder(torque_history.reshape(b, 8))
        return pooled + torque_ctx

    def raw_residual(self, context: torch.Tensor) -> torch.Tensor:
        """Compute dimensionless raw residual ``r`` [B, 2, 4, 2] for AssistanceDecoder contract.

        When ``residual_open`` is False, returns exact zeros so ``rho * tanh(0) == 0``.
        """
        if not self.residual_open:
            return context.new_zeros((context.shape[0], 2, 4, 2))
        return self.residual_head(context).reshape(-1, 2, 4, 2)

    def bounded_residual(self, context: torch.Tensor) -> torch.Tensor:
        """Compute physical bounded residual [B, 2, 4, 2] in N m, strictly in
        ``[-residual_limit_nm, +residual_limit_nm]``, matching ``AssistanceDecoder``.
        """
        return self.residual_limit_nm * torch.tanh(self.raw_residual(context))

    def _lead_conditions(self, context: torch.Tensor) -> torch.Tensor:
        """Build per-lead conditioning vectors ``[2*B, 128]`` for flow matching."""
        b = context.shape[0]
        lead_ids = torch.arange(2, device=context.device).unsqueeze(0).expand(b, 2)
        return (context.unsqueeze(1) + self.lead_embed(lead_ids)).reshape(b * 2, -1)

    def forward(
        self,
        controller_inputs: dict[str, torch.Tensor],
        flow_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        context = self.encode_context(controller_inputs)
        raw_res = self.raw_residual(context)
        residual = self.residual_limit_nm * torch.tanh(raw_res)

        if self.head_type == "regression":
            out = self.applicability(context)
            base_cand = out["candidates"]
            # Channel 3 is dimensionless raw r so AssistanceDecoder applies rho * tanh(r) once.
            candidates = torch.cat((base_cand[..., :3], raw_res.unsqueeze(-1)), dim=-1)
            return {
                "context": context,
                "p_prepare": out["p_prepare"],
                "p_applicable": out["p_applicable"],
                "candidates": candidates,
                "residual": residual,
            }

        probs = self.prob_head(context).sigmoid()
        lead_cond = self._lead_conditions(context)
        sampled_latent = self.flow_head.sample(
            lead_cond, steps=flow_steps, generator=generator
        ).reshape(context.shape[0], 2, 4, 2, 3)
        template_phys = latent_to_physical_template(
            sampled_latent,
            max_amplitude=self.max_amplitude,
            max_phase_offset=self.max_phase_offset,
        )
        candidates = torch.cat((template_phys, raw_res.unsqueeze(-1)), dim=-1)
        return {
            "context": context,
            "p_prepare": probs[:, 0],
            "p_applicable": probs[:, 1],
            "candidates": candidates,
            "residual": residual,
        }


class Stage3FusionTrainer:
    """Stage 3 causal fusion trainer implementing template-first then bounded-residual schedule."""

    def __init__(
        self,
        config: Stage3Config | None = None,
        model: Stage3FusionModel | None = None,
    ):
        self.config = config or Stage3Config()
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        self.device = resolve_device(self.config.device)
        self.model = (
            model
            or Stage3FusionModel(
                head_type=self.config.head_type,
                residual_limit_nm=self.config.residual_limit_nm,
                flow_steps=self.config.flow_steps,
            )
        ).to(self.device)
        self.torque_scale = torch.tensor(self.config.torque_scale, device=self.device, dtype=torch.float32)
        self.epoch = 0
        self.template_epochs_done = 0
        self.residual_epochs_done = 0
        self.optimizer: torch.optim.Optimizer | None = None
        self._optimizer_phase: str | None = None
        self.history: list[dict[str, float]] = []
        self._loader_generator = torch.Generator()
        self._loader_generator.manual_seed(self.config.seed)

    def _move_batch(self, batch: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        ci = {k: v.to(self.device, non_blocking=True) for k, v in batch["controller_inputs"].items()}
        tg = {k: v.to(self.device, non_blocking=True) for k, v in batch["targets"].items()}
        return ci, tg

    def _compute_loss(self, ci: dict[str, torch.Tensor], tg: dict[str, torch.Tensor], residual_open: bool) -> torch.Tensor:
        if not residual_open:
            # Phase 1: Train template channels (w, a, d) + applicability; mask out residual channel 3
            cand_mask = tg["candidate_valid"].clone()
            cand_mask[..., 3] = False
            if self.config.head_type == "regression":
                out = self.model(ci)
                return L_fusion(
                    out,
                    tg,
                    valid=tg["valid"],
                    candidate_valid=cand_mask,
                    torque_scale=self.torque_scale,
                )
            # Flow matching template phase in unconstrained 24-D per-lead latent space
            context = self.model.encode_context(ci)
            probs = self.model.prob_head(context).sigmoid()
            loss_app = (
                binary(probs[:, 0], tg["p_prepare"], tg["valid"])
                + binary(probs[:, 1], tg["p_applicable"], tg["valid"])
            )
            b = context.shape[0]
            lead_cond = self.model._lead_conditions(context)  # [2B, 128]
            tpl_phys = tg["candidates"][..., :3].reshape(b * 2, 4, 2, 3)
            tpl_mask = cand_mask[..., :3].reshape(b * 2, 4, 2, 3)
            lead_valid = tpl_mask.any(dim=(-3, -2, -1))  # [2B]
            if not lead_valid.any():
                loss_fm = context.sum() * 0.0
            else:
                active_cond = lead_cond[lead_valid]
                active_phys = tpl_phys[lead_valid]
                active_mask = tpl_mask[lead_valid].reshape(-1, 24)
                x1 = physical_to_latent_template(
                    active_phys,
                    max_amplitude=self.model.max_amplitude,
                    max_phase_offset=self.model.max_phase_offset,
                ).reshape(-1, 24)
                x0 = torch.randn_like(x1)
                s = torch.rand(x1.shape[0], device=self.device, dtype=x1.dtype)
                loss_fm = L_FM(
                    self.model.flow_head,
                    x0,
                    x1,
                    s,
                    active_cond,
                    valid=active_mask,
                    torque_scale=1.0,
                )
            return loss_app + loss_fm

        # Phase 2: Template frozen; supervise physical bounded residual rho * tanh(r) in N m
        context = self.model.encode_context(ci)
        pred_res_nm = self.model.bounded_residual(context)
        target_res_nm = self.model.residual_limit_nm * torch.tanh(tg["candidates"][..., 3])
        res_mask = tg["candidate_valid"][..., 3]
        return regression(pred_res_nm, target_res_nm, mask=res_mask, scale=self.model.residual_limit_nm)

    def _compute_loss_weighted(
        self,
        ci: dict[str, torch.Tensor],
        tg: dict[str, torch.Tensor],
        residual_open: bool,
        group_valid_den: int,
        group_tpl_den: int,
        group_res_den: int,
    ) -> torch.Tensor:
        if not residual_open:
            valid = tg["valid"].bool()
            cand_mask = tg["candidate_valid"].bool().clone()
            cand_mask[..., 3] = False
            if self.config.head_type == "regression":
                out = self.model(ci)
                p_prep, t_prep = clean_pair(out["p_prepare"], tg["p_prepare"], valid)
                prep_err = F.binary_cross_entropy(p_prep.clamp(1e-6, 1.0 - 1e-6), t_prep, reduction="none")
                prep_num = torch.where(valid, prep_err, torch.zeros_like(prep_err)).sum()

                p_app, t_app = clean_pair(out["p_applicable"], tg["p_applicable"], valid)
                app_err = F.binary_cross_entropy(p_app.clamp(1e-6, 1.0 - 1e-6), t_app, reduction="none")
                app_num = torch.where(valid, app_err, torch.zeros_like(app_err)).sum()

                c_pred, c_targ = clean_pair(out["candidates"], tg["candidates"], cand_mask)
                c_err = ((c_pred - c_targ) / self.torque_scale).square()
                c_num = torch.where(cand_mask, c_err, torch.zeros_like(c_err)).sum()
                return (
                    prep_num / float(group_valid_den)
                    + app_num / float(group_valid_den)
                    + c_num / float(group_tpl_den)
                )

            # Flow matching template phase in unconstrained 24-D per-lead latent space
            context = self.model.encode_context(ci)
            probs = self.model.prob_head(context).sigmoid()
            p_prep, t_prep = clean_pair(probs[:, 0], tg["p_prepare"], valid)
            prep_err = F.binary_cross_entropy(p_prep.clamp(1e-6, 1.0 - 1e-6), t_prep, reduction="none")
            prep_num = torch.where(valid, prep_err, torch.zeros_like(prep_err)).sum()

            p_app, t_app = clean_pair(probs[:, 1], tg["p_applicable"], valid)
            app_err = F.binary_cross_entropy(p_app.clamp(1e-6, 1.0 - 1e-6), t_app, reduction="none")
            app_num = torch.where(valid, app_err, torch.zeros_like(app_err)).sum()
            loss_app = (prep_num + app_num) / float(group_valid_den)

            b = context.shape[0]
            lead_cond = self.model._lead_conditions(context)  # [2B, 128]
            tpl_phys = tg["candidates"][..., :3].reshape(b * 2, 4, 2, 3)
            tpl_mask = cand_mask[..., :3].reshape(b * 2, 4, 2, 3)
            lead_valid = tpl_mask.any(dim=(-3, -2, -1))  # [2B]
            if not lead_valid.any():
                loss_fm = context.sum() * 0.0
            else:
                active_cond = lead_cond[lead_valid]
                active_phys = tpl_phys[lead_valid]
                active_mask = tpl_mask[lead_valid].reshape(-1, 24)
                x1 = physical_to_latent_template(
                    active_phys,
                    max_amplitude=self.model.max_amplitude,
                    max_phase_offset=self.model.max_phase_offset,
                ).reshape(-1, 24)
                x0 = torch.randn_like(x1)
                s = torch.rand(x1.shape[0], device=self.device, dtype=x1.dtype)
                x0_c, x1_c = clean_pair(x0, x1, active_mask)
                xs, velocity = self.model.flow_head.path(x0_c, x1_c, s)
                pred_v = self.model.flow_head(xs, s, active_cond)
                pv, tv = clean_pair(pred_v, velocity, active_mask)
                fm_err = (pv - tv).square()
                fm_num = torch.where(active_mask, fm_err, torch.zeros_like(fm_err)).sum()
                loss_fm = fm_num / float(group_tpl_den)
            return loss_app + loss_fm

        # Phase 2: Template frozen; supervise physical bounded residual rho * tanh(r) in N m
        context = self.model.encode_context(ci)
        pred_res_nm = self.model.bounded_residual(context)
        target_res_nm = self.model.residual_limit_nm * torch.tanh(tg["candidates"][..., 3])
        res_mask = tg["candidate_valid"][..., 3].bool()
        pr, tr = clean_pair(pred_res_nm, target_res_nm, res_mask)
        res_err = ((pr - tr) / self.model.residual_limit_nm).square()
        res_num = torch.where(res_mask, res_err, torch.zeros_like(res_err)).sum()
        return res_num / float(group_res_den)

    def _train_phase(
        self,
        loader: DataLoader,
        epochs: int,
        residual_open: bool,
        lr: float,
    ) -> list[dict[str, float]]:
        self.model.set_phase(residual_open=residual_open, freeze_encoders=self.config.freeze_encoders)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable or epochs <= 0:
            return []
        phase_name = "residual" if residual_open else "template"
        if self.optimizer is None or self._optimizer_phase != phase_name:
            self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=self.config.weight_decay)
            self._optimizer_phase = phase_name
        optimizer = self.optimizer
        accum = self.config.grad_accum_steps
        records: list[dict[str, float]] = []
        use_exact_terms = getattr(self._compute_loss, "__func__", None) is Stage3FusionTrainer._compute_loss

        for _ in range(epochs):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            sample_count = 0
            grad_norm_last = 0.0
            for group in iter_accum_groups(loader, accum):
                group_samples = sum(int(b["controller_inputs"]["imu_blocks"].shape[0]) for b in group)
                group_samples_safe = max(group_samples, 1)
                group_loss = 0.0

                if use_exact_terms:
                    group_valid_den = max(
                        sum(int(b["targets"]["valid"].bool().sum().item()) for b in group), 1
                    )
                    group_tpl_den = max(
                        sum(int(b["targets"]["candidate_valid"][..., :3].bool().sum().item()) for b in group),
                        1,
                    )
                    group_res_den = max(
                        sum(int(b["targets"]["candidate_valid"][..., 3].bool().sum().item()) for b in group),
                        1,
                    )
                    for batch in group:
                        ci, tg = self._move_batch(batch)
                        contrib = self._compute_loss_weighted(
                            ci,
                            tg,
                            residual_open=residual_open,
                            group_valid_den=group_valid_den,
                            group_tpl_den=group_tpl_den,
                            group_res_den=group_res_den,
                        )
                        if not torch.isfinite(contrib):
                            raise FloatingPointError(f"non-finite Stage 3 {phase_name} loss encountered")
                        contrib.backward()
                        group_loss += float(contrib.detach().item())
                else:
                    for batch in group:
                        ci, tg = self._move_batch(batch)
                        loss = self._compute_loss(ci, tg, residual_open=residual_open)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"non-finite Stage 3 {phase_name} loss encountered")
                        bsz = int(ci["imu_blocks"].shape[0])
                        weight = float(bsz) / float(group_samples_safe)
                        (loss * weight).backward()
                        group_loss += float(loss.detach().item()) * weight

                total_loss += group_loss * group_samples
                sample_count += group_samples

                gn = torch.nn.utils.clip_grad_norm_(trainable, self.config.grad_clip_norm)
                grad_norm_last = float(gn.item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            self.epoch += 1
            if residual_open:
                self.residual_epochs_done += 1
            else:
                self.template_epochs_done += 1
            rec = {
                "epoch": float(self.epoch),
                "phase": phase_name,
                "loss": total_loss / max(sample_count, 1),
                "grad_norm": grad_norm_last,
            }
            self.history.append(rec)
            records.append(rec)
        return records

    def fit(self, dataset: Stage3FusionDataset) -> list[dict[str, float]]:
        loader = DataLoader(
            dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            generator=self._loader_generator,
        )
        out: list[dict[str, float]] = []
        if not self.model.residual_open:
            rem_tpl = max(0, self.config.template_epochs - self.template_epochs_done)
            if rem_tpl > 0:
                out.extend(self._train_phase(loader, rem_tpl, residual_open=False, lr=self.config.lr))
        rem_res = max(0, self.config.residual_epochs - self.residual_epochs_done)
        if rem_res > 0:
            out.extend(self._train_phase(loader, rem_res, residual_open=True, lr=self.config.residual_lr))
        return out

    @torch.no_grad()
    def evaluate(
        self,
        dataset: Stage3FusionDataset,
        flow_steps: int | None = None,
    ) -> dict[str, float]:
        self.model.eval()
        loader = DataLoader(dataset, batch_size=self.config.micro_batch_size, shuffle=False)
        prep_num = 0.0
        app_num = 0.0
        valid_den = 0.0
        tpl_num = 0.0
        tpl_den = 0.0
        res_num = 0.0
        res_den = 0.0
        cand_num = 0.0
        cand_den = 0.0
        max_abs_res = 0.0

        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.config.seed)
        rho = self.model.residual_limit_nm
        phys_scale = torch.tensor(
            (self.config.torque_scale[0], self.config.torque_scale[1], self.config.torque_scale[2], rho),
            device=self.device,
            dtype=torch.float32,
        )

        for batch in loader:
            ci, tg = self._move_batch(batch)
            out = self.model(ci, flow_steps=flow_steps, generator=gen)
            valid = tg["valid"].bool()
            cand_valid = tg["candidate_valid"].bool()

            p_prep, t_prep = clean_pair(out["p_prepare"], tg["p_prepare"], valid)
            prep_err = F.binary_cross_entropy(p_prep.clamp(1e-6, 1.0 - 1e-6), t_prep, reduction="none")
            prep_num += float(torch.where(valid, prep_err, torch.zeros_like(prep_err)).sum().item())

            p_app, t_app = clean_pair(out["p_applicable"], tg["p_applicable"], valid)
            app_err = F.binary_cross_entropy(p_app.clamp(1e-6, 1.0 - 1e-6), t_app, reduction="none")
            app_num += float(torch.where(valid, app_err, torch.zeros_like(app_err)).sum().item())
            valid_den += float(valid.sum().item())

            pred_res_nm = out["residual"]
            target_res_nm = rho * torch.tanh(tg["candidates"][..., 3])
            pred_phys = torch.cat((out["candidates"][..., :3], pred_res_nm.unsqueeze(-1)), dim=-1)
            target_phys = torch.cat((tg["candidates"][..., :3], target_res_nm.unsqueeze(-1)), dim=-1)

            c_pred, c_targ = clean_pair(pred_phys, target_phys, cand_valid)
            sq_err = ((c_pred - c_targ) / phys_scale).square()
            sq_err_masked = torch.where(cand_valid, sq_err, torch.zeros_like(sq_err))

            tpl_num += float(sq_err_masked[..., :3].sum().item())
            tpl_den += float(cand_valid[..., :3].sum().item())
            res_num += float(sq_err_masked[..., 3].sum().item())
            res_den += float(cand_valid[..., 3].sum().item())
            cand_num += float(sq_err_masked.sum().item())
            cand_den += float(cand_valid.sum().item())
            max_abs_res = max(max_abs_res, float(pred_res_nm.abs().max().item()))

        p_prepare_bce = prep_num / max(valid_den, 1.0)
        p_applicable_bce = app_num / max(valid_den, 1.0)
        template_mse = tpl_num / max(tpl_den, 1.0)
        residual_mse = res_num / max(res_den, 1.0)
        cand_mse = cand_num / max(cand_den, 1.0)
        return {
            "fusion_loss": p_prepare_bce + p_applicable_bce + cand_mse,
            "template_mse": template_mse,
            "residual_mse": residual_mse,
            "max_abs_residual": max_abs_res,
            "p_prepare_bce": p_prepare_bce,
            "p_applicable_bce": p_applicable_bce,
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "stage": "stage3_fusion",
                "head_type": self.config.head_type,
                "residual_open": self.model.residual_open,
                "residual_limit_nm": self.model.residual_limit_nm,
                "flow_steps": (
                    int(self.model.flow_head.steps)
                    if self.model.flow_head is not None
                    else int(self.config.flow_steps)
                ),
                "max_amplitude": float(self.model.max_amplitude),
                "max_phase_offset": float(self.model.max_phase_offset),
                "epoch": self.epoch,
                "template_epochs_done": self.template_epochs_done,
                "residual_epochs_done": self.residual_epochs_done,
                "config": asdict(self.config),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
                "optimizer_phase": self._optimizer_phase,
                "history": self.history,
                "rng_state": capture_rng_state(self.device),
                "loader_rng_state": self._loader_generator.get_state(),
            },
            ckpt_path,
        )
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("stage") != "stage3_fusion":
            raise ValueError(f"expected stage3_fusion checkpoint, got {payload.get('stage')!r}")
        ckpt_head = payload.get("head_type", self.model.head_type)
        if ckpt_head != self.model.head_type:
            raise ValueError(
                f"checkpoint head_type ({ckpt_head!r}) does not match model ({self.model.head_type!r})"
            )
        if "config" in payload and isinstance(payload["config"], dict):
            cfg_dict = dict(payload["config"])
            cfg_dict["device"] = str(self.device)
            if "torque_scale" in cfg_dict:
                cfg_dict["torque_scale"] = tuple(float(x) for x in cfg_dict["torque_scale"])
            self.config = Stage3Config(**cfg_dict)

        self.model.residual_limit_nm = float(
            payload.get("residual_limit_nm", self.config.residual_limit_nm)
        )
        if self.model.flow_head is not None:
            self.model.flow_head.steps = int(payload.get("flow_steps", self.config.flow_steps))
        self.model.max_amplitude = float(payload.get("max_amplitude", self.model.max_amplitude))
        self.model.max_phase_offset = float(payload.get("max_phase_offset", self.model.max_phase_offset))
        self.torque_scale = torch.tensor(self.config.torque_scale, device=self.device, dtype=torch.float32)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)

        residual_open = bool(payload.get("residual_open", False))
        self.model.set_phase(residual_open=residual_open, freeze_encoders=self.config.freeze_encoders)
        self.epoch = int(payload.get("epoch", 0))
        self.template_epochs_done = int(payload.get("template_epochs_done", 0))
        self.residual_epochs_done = int(payload.get("residual_epochs_done", 0))
        self.history = list(payload.get("history", []))

        opt_state = payload.get("optimizer_state_dict")
        opt_phase = payload.get("optimizer_phase")
        if opt_state is not None:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            lr = self.config.residual_lr if residual_open else self.config.lr
            self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=self.config.weight_decay)
            self.optimizer.load_state_dict(opt_state)
            self._optimizer_phase = opt_phase or ("residual" if residual_open else "template")
        else:
            self.optimizer = None
            self._optimizer_phase = None

        restore_rng_state(payload.get("rng_state"), self.device)
        if "loader_rng_state" in payload and payload["loader_rng_state"] is not None:
            self._loader_generator.set_state(
                torch.as_tensor(payload["loader_rng_state"], dtype=torch.uint8).cpu()
            )
        else:
            self._loader_generator.manual_seed(self.config.seed + self.epoch)
        return payload


def run_head_comparison(
    train_dataset: Stage3FusionDataset,
    val_dataset: Stage3FusionDataset,
    report_path: str | Path | None = None,
    template_epochs: int = 2,
    residual_epochs: int = 2,
    micro_batch_size: int = 8,
    device: str = "auto",
    seed: int = 23,
    flow_eval_steps: Sequence[int] = (2, 4, 8),
) -> dict[str, Any]:
    """Train both DualCandidateRegressionHead and ConditionalFlowMatchingHead on
    the same data/seed and emit a pre-registered comparison report JSON.
    """
    reg_cfg = Stage3Config(
        head_type="regression",
        template_epochs=template_epochs,
        residual_epochs=residual_epochs,
        micro_batch_size=micro_batch_size,
        device=device,
        seed=seed,
    )
    t0 = time.perf_counter()
    reg_trainer = Stage3FusionTrainer(config=reg_cfg)
    reg_history = reg_trainer.fit(train_dataset)
    reg_train_s = time.perf_counter() - t0
    reg_eval = reg_trainer.evaluate(val_dataset)

    fm_cfg = Stage3Config(
        head_type="flow_matching",
        template_epochs=template_epochs,
        residual_epochs=residual_epochs,
        micro_batch_size=micro_batch_size,
        flow_steps=max(flow_eval_steps),
        device=device,
        seed=seed,
    )
    t1 = time.perf_counter()
    fm_trainer = Stage3FusionTrainer(config=fm_cfg)
    fm_history = fm_trainer.fit(train_dataset)
    fm_train_s = time.perf_counter() - t1
    fm_eval_by_steps = {
        f"steps_{s}": fm_trainer.evaluate(val_dataset, flow_steps=int(s))
        for s in flow_eval_steps
    }

    report = {
        "schema_version": "exo_il.stage3_head_comparison.v1",
        "device": str(reg_trainer.device),
        "seed": int(seed),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "schedule": {
            "template_epochs": template_epochs,
            "residual_epochs": residual_epochs,
            "residual_limit_nm": reg_cfg.residual_limit_nm,
        },
        "dual_candidate_regression": {
            "param_count": sum(p.numel() for p in reg_trainer.model.parameters()),
            "train_wall_s": round(reg_train_s, 4),
            "history": reg_history,
            "eval": reg_eval,
        },
        "conditional_flow_matching": {
            "param_count": sum(p.numel() for p in fm_trainer.model.parameters()),
            "train_wall_s": round(fm_train_s, 4),
            "history": fm_history,
            "eval_by_euler_steps": fm_eval_by_steps,
        },
    }
    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return report
