"""PyTorch Dataset wrappers for Stages 1, 2, and 3 training.

Strict separation guarantee:
- Model inputs (``controller_inputs``) are constructed EXCLUSIVELY from
  ``ObservationSnapshot.controller_inputs``.
- Supervision targets (``targets``) are constructed EXCLUSIVELY from
  ``ObservationSnapshot.evaluation_labels`` and ``SyntheticTrial.labels``.
"""
from __future__ import annotations

from dataclasses import asdict
import base64
import hashlib
import json
from typing import Any, Sequence
import math
import numpy as np
import torch
from torch.utils.data import Dataset

from ..control.templates import PeriodicSplineTemplate
from ..data.synthetic import SyntheticTrial, SyntheticTrialGenerator
from .augmentations import (
    PhysicsAugmentationPipeline,
    apply_structured_imu_dropout,
    compute_age_from_valid,
)

# Motion classes matching FastGaitTCN docstring: flat/stair/stop/turn/pass
MOTION_FLAT = 0
MOTION_STAIR = 1
MOTION_STOP = 2
MOTION_TURN = 3
MOTION_PASS = 4


def snapshot_fingerprint(snap: Any) -> str:
    """Return a deterministic content digest for a single ``ObservationSnapshot``."""
    h = hashlib.sha256()
    ci = snap.controller_inputs
    h.update(str(int(snap.t_now)).encode("utf-8"))
    h.update(b"|")
    imu = np.ascontiguousarray(np.asarray(ci.get("imu", ()), dtype=np.float32))
    h.update(str(imu.shape).encode("utf-8"))
    h.update(imu.tobytes())
    h.update(b"|")
    h.update(b"1" if bool(ci.get("imu_valid", True)) else b"0")
    h.update(b"|")
    h.update(np.float32(float(ci.get("vision_stair_score", 0.0))).tobytes())
    h.update(b"1" if bool(ci.get("vision_valid", True)) else b"0")
    h.update(str(int(ci.get("vision_sample_ns", snap.t_now))).encode("utf-8"))
    h.update(b"|")
    h.update(b"1" if bool(ci.get("handheld_enable", False)) else b"0")
    h.update(b"1" if bool(ci.get("withdraw", False)) else b"0")
    h.update(b"1" if bool(ci.get("emergency", False)) else b"0")
    if "vision_image" in ci:
        vimg = np.ascontiguousarray(np.asarray(ci["vision_image"], dtype=np.float32))
        h.update(b"|vimg:")
        h.update(str(vimg.shape).encode("utf-8"))
        h.update(vimg.tobytes())
    return h.hexdigest()


def trial_identity(trial: SyntheticTrial) -> str:
    """Return a stable trial identifier from explicit metadata or full deterministic content digest."""
    explicit = getattr(trial, "trial_id", None)
    if explicit is None and isinstance(getattr(trial, "labels", None), dict):
        explicit = trial.labels.get("trial_id")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()

    h = hashlib.sha256()
    h.update(str(trial.name).encode("utf-8"))
    h.update(b"|")
    h.update(str(int(trial.duration_ns)).encode("utf-8"))
    h.update(b"|")
    snaps = trial.snapshots
    h.update(str(len(snaps)).encode("utf-8"))
    for snap in snaps:
        h.update(b"|")
        h.update(snapshot_fingerprint(snap).encode("ascii"))
    return f"{trial.name}:{h.hexdigest()[:12]}"


def trial_group_id(trial: SyntheticTrial) -> str:
    """Return the grouping identity for leak-free splits (subject_id if present, else trial_id)."""
    subject = getattr(trial, "subject_id", None)
    if subject is None and isinstance(getattr(trial, "labels", None), dict):
        subject = trial.labels.get("subject_id")
    if subject is not None and str(subject).strip():
        return f"subject:{str(subject).strip()}"
    return f"trial:{trial_identity(trial)}"


def synthesize_vision_frame(stair_score: float, valid: bool, size: int = 32) -> np.ndarray:
    """Deterministically render a synthetic [3, H, W] float32 RGB image in [0, 1]
    from controller_inputs['vision_stair_score'] when raw camera frames are absent.
    """
    if not valid:
        return np.zeros((3, size, size), dtype=np.float32)
    score = float(np.clip(stair_score, 0.0, 1.0))
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    # Horizontal stair-step stripe intensity scales with stair_score.
    stripes = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * yy)
    r = np.clip(0.15 + 0.70 * score * stripes, 0.0, 1.0)
    g = np.clip(0.20 + 0.50 * score * (1.0 - 0.3 * xx), 0.0, 1.0)
    b = np.full((size, size), float(np.clip(0.80 - 0.55 * score, 0.0, 1.0)), dtype=np.float32)
    return np.stack((r, g, b), axis=0).astype(np.float32)


def _real_image(ci: Any, size: int) -> np.ndarray | None:
    """Decode bound RGB tensors or ROS packed images, including row padding."""
    if "vision_image" in ci:
        value = ci["vision_image"]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        if array.ndim != 3:
            raise ValueError("vision_image must have three dimensions")
        if array.shape[0] != 3:
            array = array.transpose(2, 0, 1)
    elif ci.get("uvc_frame"):
        frame = ci["uvc_frame"]
        channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
        encoding = frame["encoding"].lower()
        if encoding not in channels:
            raise ValueError(f"unsupported camera encoding: {encoding}")
        width, height = int(frame["width"]), int(frame["height"])
        count = channels[encoding]
        step = int(frame.get("step", width * count))
        raw = np.frombuffer(base64.b64decode(frame["data_base64"], validate=True), dtype=np.uint8)
        array = raw.reshape(height, step)[:, :width * count].reshape(height, width, count)
        if count == 1:
            array = np.repeat(array, 3, axis=2)
        else:
            array = array[:, :, :3]
            if encoding.startswith("bgr"):
                array = array[:, :, ::-1]
        array = array.transpose(2, 0, 1)
    else:
        return None
    integer = np.issubdtype(array.dtype, np.integer)
    array = np.array(array, dtype=np.float32, copy=True)
    if array.shape[0] != 3 or not np.isfinite(array).all():
        raise ValueError("invalid RGB image")
    if integer or array.max(initial=0) > 1:
        array /= 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(np.clip(array, 0, 1)))
    return torch.nn.functional.interpolate(
        tensor[None], size=(size, size), mode="bilinear", align_corners=False,
    )[0].numpy()


def _extract_controller_series(trial: SyntheticTrial, image_size: int = 32) -> dict[str, np.ndarray]:
    """Extract ONLY controller_inputs arrays from a trial. Never accesses evaluation_labels."""
    snaps = trial.snapshots
    n = len(snaps)
    imu = np.zeros((2, n, 6), dtype=np.float32)
    imu_valid = np.zeros((2, n), dtype=bool)
    vision_score = np.zeros((n,), dtype=np.float32)
    vision_valid = np.zeros((n,), dtype=bool)
    vision_age = np.zeros((n,), dtype=np.float32)
    handheld = np.zeros((n, 4), dtype=np.float32)  # [enable, withdraw_edge, age_s, valid]
    torque_hist = np.zeros((n, 2), dtype=np.float32)
    t_ns = np.zeros((n,), dtype=np.int64)
    recorded = (type(trial).__name__ == "RecordedTrial"
                or trial.labels.get("source_kind") == "recorded"
                or any(s.controller_inputs.get("source_kind") == "recorded"
                       or "uvc_frame" in s.controller_inputs
                       or "rokid" in s.controller_inputs for s in snaps))
    vision_images = np.zeros((n, 3, image_size, image_size), dtype=np.float32)

    prev_withdraw = False
    camera = getattr(trial, "camera", None)
    frames = camera.frames() if camera is not None else None
    decoded_id = -1
    cached_image = None
    for idx, snap in enumerate(snaps):
        ci = snap.controller_inputs
        t_ns[idx] = int(snap.t_now)
        imu[:, idx, :] = np.asarray(ci["imu"], dtype=np.float32)
        v_imu = bool(ci.get("imu_valid", True))
        imu_valid[:, idx] = v_imu
        v_score = float(ci.get("vision_stair_score", 0.0))
        v_val = bool(ci.get("vision_valid", True))
        v_sample = int(ci.get("vision_sample_ns", snap.t_now))
        vision_score[idx] = v_score
        vision_valid[idx] = v_val
        vision_age[idx] = max(0.0, (int(snap.t_now) - v_sample) * 1e-9)
        if "uvc_frame_id" in ci:
            if frames is None:
                raise ValueError("missing camera video for recorded frame")
            target_id = ci["uvc_frame_id"]
            # Skip frames between ticks and resize each referenced frame just once.
            while decoded_id < target_id:
                pixels = next(frames, None)
                if pixels is None:
                    raise ValueError("camera video ended before referenced frame")
                decoded_id += 1
                if decoded_id == target_id:
                    cached_image = _real_image({"vision_image": pixels}, image_size)
            image = cached_image
        else:
            image = _real_image(ci, image_size)
        if image is not None:
            vision_images[idx] = image if v_val else 0.0
        elif recorded:
            vision_valid[idx] = False
        else:
            vision_images[idx] = synthesize_vision_frame(v_score, v_val, size=image_size)

        enable = 1.0 if bool(ci.get("handheld_enable", False)) else 0.0
        withdraw_now = bool(ci.get("withdraw", False)) or bool(ci.get("emergency", False))
        withdraw_edge = 1.0 if (withdraw_now and not prev_withdraw) else 0.0
        prev_withdraw = withdraw_now
        joy_stamp = ci.get("stream_receipt_ns", {}).get("joy")
        joy_age = max(0.0, (int(snap.t_now) - int(joy_stamp)) * 1e-9) if joy_stamp is not None else 0.0
        joy_valid = bool(ci.get("handheld_valid", True))
        if joy_stamp is not None and int(joy_stamp) > int(snap.t_now):
            joy_valid = False
        handheld[idx] = np.array([enable, withdraw_edge, joy_age, float(joy_valid)], dtype=np.float32)

        # Causal torque observation if provided by controller; otherwise zero-initialized proxy
        if "torque_nm" in ci:
            torque_hist[idx] = np.asarray(ci["torque_nm"], dtype=np.float32)
        else:
            torque_hist[idx] = 0.0

    period_s = (int(t_ns[1] - t_ns[0]) * 1e-9) if n > 1 else 0.01
    imu_age = compute_age_from_valid(imu_valid, period_s=period_s)
    return {
        "t_ns": t_ns,
        "period_s": np.array(period_s, dtype=np.float32),
        "imu": imu,
        "imu_valid": imu_valid,
        "imu_age": imu_age,
        "vision_score": vision_score,
        "vision_valid": vision_valid,
        "vision_age": vision_age,
        "vision_images": vision_images,
        "handheld": handheld,
        "torque_hist": torque_hist,
    }


def _extract_evaluation_series(trial: SyntheticTrial) -> dict[str, np.ndarray]:
    """Extract ONLY evaluation_labels and trial.labels for supervision targets."""
    snaps = trial.snapshots
    n = len(snaps)
    phase = np.zeros((2, n), dtype=np.float32)
    phase_valid = np.ones((2, n), dtype=bool)
    toe_off = np.zeros((2, n), dtype=np.float32)
    motion_class = np.zeros((n,), dtype=np.int64)
    p_prepare = np.zeros((n,), dtype=np.float32)
    p_applicable = np.zeros((n,), dtype=np.float32)

    scenario = str(trial.labels.get("scenario", trial.name))
    is_stair = bool(trial.labels.get("is_stair", False))
    first_step_ns = trial.labels.get("first_step_ns")
    lead = trial.labels.get("lead")
    stop_intervals = trial.labels.get("stop_turn_intervals_ns", [])

    def _in_stop_interval(t_val: int) -> bool:
        for lo, hi in stop_intervals:
            if lo <= t_val < hi:
                return True
        return False

    for idx, snap in enumerate(snaps):
        ev = snap.evaluation_labels
        t_val = int(snap.t_now)
        ph = np.asarray(ev.get("phase", [0.0, 0.5]), dtype=np.float32)
        phase[:, idx] = np.mod(ph, 1.0)
        if "phase_valid" in ev:
            mask = np.asarray(ev["phase_valid"])
            if mask.shape != (2,) or not np.isin(mask, [0, 1]).all():
                raise ValueError("phase_valid must be a bilateral bool/0-1 sequence")
            phase_valid[:, idx] = mask.astype(bool)
        # Toe-off event near 60% gait cycle (width +/- 0.04 cycles)
        dist = np.abs(((phase[:, idx] - 0.60 + 0.5) % 1.0) - 0.5)
        toe_off[:, idx] = (dist <= 0.04).astype(np.float32)

        if "toe_off" in ev:
            measured = np.asarray(ev["toe_off"])
            if measured.shape == (2,) and np.isin(measured, [0, 1]).all():
                event_valid = np.asarray(ev.get("toe_off_valid", [True, True]), dtype=bool)
                toe_off[:, idx] = np.where(event_valid, measured, toe_off[:, idx])

        stair_motion = bool(ev.get("stair_motion", False))
        in_stop = _in_stop_interval(t_val)
        if stair_motion:
            motion_class[idx] = MOTION_STAIR
        elif scenario in ("left_turn", "right_turn") and in_stop:
            motion_class[idx] = MOTION_TURN
        elif scenario == "pass_by" and in_stop:
            motion_class[idx] = MOTION_PASS
        elif in_stop:
            motion_class[idx] = MOTION_STOP
        else:
            motion_class[idx] = MOTION_FLAT

        # Prepare window: 700ms before first_step_ns up to first_step_ns (or active stair)
        if is_stair and first_step_ns is not None and not in_stop:
            if (first_step_ns - 700_000_000) <= t_val:
                p_prepare[idx] = 1.0
        p_applicable[idx] = 1.0 if stair_motion else 0.0

    rad = phase * (2.0 * np.pi)
    phase_unit = np.stack((np.cos(rad), np.sin(rad)), axis=-1).astype(np.float32)
    return {
        "phase": phase,
        "phase_unit": phase_unit,
        "phase_valid": phase_valid,
        "toe_off": toe_off,
        "motion_class": motion_class,
        "p_prepare": p_prepare,
        "p_applicable": p_applicable,
        "is_stair": np.array(is_stair, dtype=bool),
        "lead": np.array(-1 if lead is None else int(lead), dtype=np.int64),
    }


def _build_dual_candidate_target(
    is_stair: bool,
    p_applicable: float,
    lead: int,
    phase_at_t: np.ndarray,
    residual_limit_nm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [2, 4, 2, 4] dual-candidate target (w, a, d, r_raw) and [2, 4, 2, 4] validity mask.

    Axes: [lead_option (0=left, 1=right), knot (0..3), joint (0=left, 1=right), param (w, a, d, r)].
    Channel 3 (``r``) is stored in the unified AssistanceDecoder dimensionless raw contract
    so that ``residual_limit_nm * tanh(r)`` equals the physical residual torque in N m.
    """
    if residual_limit_nm <= 0 or not math.isfinite(residual_limit_nm):
        raise ValueError("residual_limit_nm must be positive and finite")
    candidates = np.zeros((2, 4, 2, 4), dtype=np.float32)
    mask = np.zeros((2, 4, 2, 4), dtype=bool)
    stair_tpl = PeriodicSplineTemplate.stair()
    max_ratio = 1.0 - 1e-4

    for lead_opt in (0, 1):
        for knot in range(4):
            knot_shift = 0.05 * knot
            for joint in range(2):
                is_lead_leg = (joint == lead_opt)
                w = 0.85 if p_applicable > 0.5 else 0.10
                amp = (6.0 if is_lead_leg else 4.5) if p_applicable > 0.5 else 0.5
                phase_off = 0.05 if is_lead_leg else -0.05
                # Small bounded physical residual target in N m, encoded as dimensionless raw r
                # so AssistanceDecoder applies residual_limit_nm * tanh(r) exactly once.
                tpl_val = float(stair_tpl(phase_at_t[joint] + knot_shift))
                res_nm = (
                    float(np.clip(0.25 * tpl_val, -max_ratio * residual_limit_nm, max_ratio * residual_limit_nm))
                    if p_applicable > 0.5
                    else 0.0
                )
                r_raw = float(np.arctanh(np.clip(res_nm / residual_limit_nm, -max_ratio, max_ratio)))
                candidates[lead_opt, knot, joint] = [w, amp, phase_off, r_raw]
        if is_stair and lead in (0, 1):
            if lead_opt == lead:
                mask[lead_opt] = True
        else:
            mask[lead_opt] = True
    return candidates, mask


def default_synthetic_trials(seed: int = 7, period_ns: int = 10_000_000) -> list[SyntheticTrial]:
    """Generate the standard 12 synthetic scenarios."""
    return SyntheticTrialGenerator(seed=seed, period_ns=period_ns).all()


class Stage1FastDataset(Dataset):
    """Windowed Stage 1 dataset for ``FastGaitTCN`` + ``LightweightVisionEncoder``."""

    def __init__(
        self,
        trials: Sequence[SyntheticTrial],
        window_len: int = 32,
        stride: int = 4,
        image_size: int = 32,
        augmentation: PhysicsAugmentationPipeline | None = None,
        seed: int = 7,
    ):
        self.window_len = int(window_len)
        self.stride = int(stride)
        self.image_size = int(image_size)
        self.augmentation = augmentation
        self.seed = int(seed)
        self._trials = list(trials)
        self._trial_ids = [trial_identity(tr) for tr in self._trials]
        self._group_ids = [trial_group_id(tr) for tr in self._trials]
        self._ctrl = [_extract_controller_series(tr, image_size=image_size) for tr in self._trials]
        self._eval = [_extract_evaluation_series(tr) for tr in self._trials]
        self._index: list[tuple[int, int]] = []
        for t_idx, ctrl in enumerate(self._ctrl):
            n = ctrl["imu"].shape[1]
            for end in range(self.window_len - 1, n, self.stride):
                self._index.append((t_idx, end))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t_idx, end = self._index[idx]
        start = end - self.window_len + 1
        ctrl = self._ctrl[t_idx]
        ev = self._eval[t_idx]

        sample: dict[str, Any] = {
            "imu": ctrl["imu"][:, start : end + 1, :].copy(),
            "imu_valid": ctrl["imu_valid"][:, start : end + 1].copy(),
            "imu_age": ctrl["imu_age"][:, start : end + 1].copy(),
            "vision_image": ctrl["vision_images"][end].copy(),
            "vision_valid": bool(ctrl["vision_valid"][end]),
            "vision_age": float(ctrl["vision_age"][end]),
            "vision_history": ctrl["vision_images"][start : end + 1].copy(),
            "vision_valid_history": ctrl["vision_valid"][start : end + 1].copy(),
            "phase": ev["phase"][:, start : end + 1].copy(),
            "phase_unit": ev["phase_unit"][:, start : end + 1, :].copy(),
            "toe_off": ev["toe_off"][:, start : end + 1].copy(),
            "motion_class": ev["motion_class"][start : end + 1].copy(),
        }
        if self.augmentation is not None:
            rng = np.random.default_rng(self.seed + idx * 1009)
            sample = self.augmentation(sample, rng=rng)

        imu_valid_last = sample["imu_valid"][:, -1]
        vision_stair_target = float(ev["p_prepare"][end] > 0.5 or ev["p_applicable"][end] > 0.5)

        return {
            "controller_inputs": {
                "imu": torch.from_numpy(np.ascontiguousarray(sample["imu"], dtype=np.float32)),
                "imu_valid": torch.from_numpy(np.ascontiguousarray(sample["imu_valid"], dtype=bool)),
                "imu_age": torch.from_numpy(np.ascontiguousarray(sample["imu_age"], dtype=np.float32)),
                "vision_image": torch.from_numpy(np.ascontiguousarray(sample["vision_image"], dtype=np.float32)),
                "vision_valid": torch.tensor(bool(sample["vision_valid"]), dtype=torch.bool),
                "vision_age": torch.tensor(float(sample["vision_age"]), dtype=torch.float32),
            },
            "targets": {
                "phase_unit": torch.from_numpy(np.ascontiguousarray(sample["phase_unit"][:, -1, :], dtype=np.float32)),
                "toe_off_probability": torch.from_numpy(np.ascontiguousarray(sample["toe_off"][:, -1], dtype=np.float32)),
                "motion_class": torch.tensor(int(sample["motion_class"][-1]), dtype=torch.long),
                "valid": torch.from_numpy(np.ascontiguousarray(imu_valid_last & ev["phase_valid"][:, end], dtype=bool)),
                "motion_valid": torch.tensor(bool(imu_valid_last.any()), dtype=torch.bool),
                "vision_stair_target": torch.tensor(vision_stair_target, dtype=torch.float32),
            },
            "meta": {
                "scenario": self._trials[t_idx].name,
                "trial_index": t_idx,
                "trial_id": self._trial_ids[t_idx],
                "group_id": self._group_ids[t_idx],
                "sample_id": f"{self._trial_ids[t_idx]}@{int(ctrl['t_ns'][end])}",
                "t_ns": int(ctrl["t_ns"][end]),
            },
        }


class Stage2DistillDataset(Dataset):
    """Windowed Stage 2 dataset producing 128-sample masked IMU pairs for teacher-student KD."""

    def __init__(
        self,
        trials: Sequence[SyntheticTrial],
        window_len: int = 128,
        stride: int = 8,
        augmentation: PhysicsAugmentationPipeline | None = None,
        mask_dropout_prob: float = 0.5,
        seed: int = 13,
    ):
        if window_len != 128:
            raise ValueError("IMUDINOTeacherAdapter and TinyIMUStudent require window_len=128")
        self.window_len = window_len
        self.stride = int(stride)
        self.augmentation = augmentation
        self.mask_dropout_prob = float(mask_dropout_prob)
        self.seed = int(seed)
        self._trials = list(trials)
        self._trial_ids = [trial_identity(tr) for tr in self._trials]
        self._group_ids = [trial_group_id(tr) for tr in self._trials]
        self._ctrl = [_extract_controller_series(tr, image_size=8) for tr in self._trials]
        self._eval = [_extract_evaluation_series(tr) for tr in self._trials]
        self._index: list[tuple[int, int]] = []
        sample_keys: list[str] = []
        for t_idx, ctrl in enumerate(self._ctrl):
            n = ctrl["imu"].shape[1]
            tid = self._trial_ids[t_idx]
            for end in range(self.window_len - 1, n, self.stride):
                self._index.append((t_idx, end))
                sample_keys.append(f"{tid}@{int(ctrl['t_ns'][end])}")
        self.sample_keys: tuple[str, ...] = tuple(sample_keys)

    def fingerprint(self) -> str:
        """Return a deterministic content-bound fingerprint for teacher cache binding.

        Hashes the complete training inputs (``imu`` windows), validity masks
        (``imu_valid``), auxiliary task targets (``task_target``), ``sample_keys``,
        and dataset/augmentation configuration so any mutation to any frame or
        label invalidates stale offline teacher caches.
        """
        aug_cfg = asdict(self.augmentation.config) if self.augmentation is not None else None
        payload = {
            "window_len": self.window_len,
            "stride": self.stride,
            "mask_dropout_prob": self.mask_dropout_prob,
            "seed": self.seed,
            "augmentation": aug_cfg,
            "sample_keys": list(self.sample_keys),
        }
        h = hashlib.sha256()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        h.update(encoded)
        for t_idx, end in self._index:
            start = end - self.window_len + 1
            ctrl = self._ctrl[t_idx]
            ev = self._eval[t_idx]
            imu_win = np.ascontiguousarray(ctrl["imu"][:, start : end + 1, :], dtype=np.float32)
            imu_val = np.ascontiguousarray(ctrl["imu_valid"][:, start : end + 1], dtype=np.bool_)
            phase_last = np.ascontiguousarray(ev["phase"][:, end], dtype=np.float32)
            task_target = np.ascontiguousarray(np.sin(2.0 * np.pi * phase_last), dtype=np.float32)
            h.update(b"|w:")
            h.update(np.float32(float(ctrl["period_s"])).tobytes())
            h.update(imu_win.tobytes())
            h.update(imu_val.tobytes())
            h.update(task_target.tobytes())
        return h.hexdigest()

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t_idx, end = self._index[idx]
        start = end - self.window_len + 1
        ctrl = self._ctrl[t_idx]
        ev = self._eval[t_idx]

        imu = ctrl["imu"][:, start : end + 1, :].copy()
        imu_mask = ctrl["imu_valid"][:, start : end + 1].copy()
        rng = np.random.default_rng(self.seed + idx * 977)

        if self.augmentation is not None:
            aug_out = self.augmentation({"imu": imu, "imu_valid": imu_mask}, rng=rng)
            imu = aug_out["imu"]
            imu_mask = aug_out["imu_valid"]
        elif rng.random() < self.mask_dropout_prob:
            imu, imu_mask, _ = apply_structured_imu_dropout(
                imu, imu_mask, rng=rng, min_ms=20.0, max_ms=100.0, period_s=float(ctrl["period_s"])
            )

        # Auxiliary task target: bilateral phase sin/cos projection proxy [2] (from evaluation_labels)
        phase_last = ev["phase"][:, end]
        task_target = np.sin(2.0 * np.pi * phase_last).astype(np.float32)
        task_valid = bool(imu_mask[:, -1].any())

        sample_key = self.sample_keys[idx]
        return {
            "controller_inputs": {
                "imu": torch.from_numpy(np.ascontiguousarray(imu, dtype=np.float32)),
                "imu_mask": torch.from_numpy(np.ascontiguousarray(imu_mask, dtype=bool)),
            },
            "targets": {
                "task_target": torch.from_numpy(task_target),
                "task_valid": torch.tensor(task_valid, dtype=torch.bool),
            },
            "sample_id": idx,
            "sample_key": sample_key,
            "meta": {
                "scenario": self._trials[t_idx].name,
                "trial_index": t_idx,
                "trial_id": self._trial_ids[t_idx],
                "group_id": self._group_ids[t_idx],
                "sample_key": sample_key,
                "t_ns": int(ctrl["t_ns"][end]),
            },
        }


class Stage3FusionDataset(Dataset):
    """Windowed Stage 3 dataset for 4-block causal multimodal fusion,
    torque-conditioned history, and dual-candidate action targets.
    """

    def __init__(
        self,
        trials: Sequence[SyntheticTrial],
        imu_window_len: int = 128,
        block_stride_ticks: int = 10,
        num_blocks: int = 4,
        stride: int = 10,
        image_size: int = 32,
        residual_limit_nm: float = 1.0,
    ):
        if imu_window_len != 128 or num_blocks != 4:
            raise ValueError("CausalMultimodalFusion requires imu_window_len=128 and num_blocks=4")
        self.imu_window_len = imu_window_len
        self.block_stride_ticks = int(block_stride_ticks)
        self.num_blocks = num_blocks
        self.stride = int(stride)
        self.image_size = int(image_size)
        self.residual_limit_nm = float(residual_limit_nm)

        self._trials = list(trials)
        self._trial_ids = [trial_identity(tr) for tr in self._trials]
        self._group_ids = [trial_group_id(tr) for tr in self._trials]
        self._ctrl = [_extract_controller_series(tr, image_size=image_size) for tr in self._trials]
        self._eval = [_extract_evaluation_series(tr) for tr in self._trials]
        self._index: list[tuple[int, int]] = []
        min_end = (self.imu_window_len - 1) + (self.num_blocks - 1) * self.block_stride_ticks
        for t_idx, ctrl in enumerate(self._ctrl):
            n = ctrl["imu"].shape[1]
            for end in range(min_end, n, self.stride):
                self._index.append((t_idx, end))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t_idx, end = self._index[idx]
        ctrl = self._ctrl[t_idx]
        ev = self._eval[t_idx]

        imu_blocks = np.zeros((4, 2, self.imu_window_len, 6), dtype=np.float32)
        imu_masks = np.zeros((4, 2, self.imu_window_len), dtype=bool)
        vision_images = np.zeros((4, 3, self.image_size, self.image_size), dtype=np.float32)
        vision_valid = np.zeros((4,), dtype=bool)
        handheld_features = np.zeros((4, 4), dtype=np.float32)
        torque_history = np.zeros((4, 2), dtype=np.float32)

        for b_idx in range(4):
            tick = end - (3 - b_idx) * self.block_stride_ticks
            w_start = tick - self.imu_window_len + 1
            imu_blocks[b_idx] = ctrl["imu"][:, w_start : tick + 1, :]
            imu_masks[b_idx] = ctrl["imu_valid"][:, w_start : tick + 1]
            vision_images[b_idx] = ctrl["vision_images"][tick]
            vision_valid[b_idx] = bool(ctrl["vision_valid"][tick])
            handheld_features[b_idx] = ctrl["handheld"][tick]
            # Strictly causal past torque history (at tick - 1, or 0 at tick 0)
            prev_tick = max(0, tick - 1)
            torque_history[b_idx] = ctrl["torque_hist"][prev_tick]

        candidates, candidate_valid = _build_dual_candidate_target(
            is_stair=bool(ev["is_stair"]),
            p_applicable=float(ev["p_applicable"][end]),
            lead=int(ev["lead"]),
            phase_at_t=ev["phase"][:, end],
            residual_limit_nm=self.residual_limit_nm,
        )

        phase_valid = ctrl["imu_valid"][:, end] & ev["phase_valid"][:, end]
        candidate_valid &= phase_valid[None, None, :, None]

        return {
            "controller_inputs": {
                "imu_blocks": torch.from_numpy(imu_blocks),
                "imu_masks": torch.from_numpy(imu_masks),
                "vision_images": torch.from_numpy(vision_images),
                "vision_valid": torch.from_numpy(vision_valid),
                "handheld_features": torch.from_numpy(handheld_features),
                "torque_history": torch.from_numpy(torque_history),
            },
            "targets": {
                "phase_unit": torch.from_numpy(ev["phase_unit"][:, end].copy()),
                "toe_off_probability": torch.from_numpy(ev["toe_off"][:, end].copy()),
                "phase_valid": torch.from_numpy(phase_valid.copy()),
                "p_prepare": torch.tensor(float(ev["p_prepare"][end]), dtype=torch.float32),
                "p_applicable": torch.tensor(float(ev["p_applicable"][end]), dtype=torch.float32),
                "candidates": torch.from_numpy(candidates),
                "valid": torch.tensor(True, dtype=torch.bool),
                "candidate_valid": torch.from_numpy(candidate_valid),
            },
            "meta": {
                "scenario": self._trials[t_idx].name,
                "trial_index": t_idx,
                "trial_id": self._trial_ids[t_idx],
                "group_id": self._group_ids[t_idx],
                "sample_id": f"{self._trial_ids[t_idx]}@{int(ctrl['t_ns'][end])}",
                "t_ns": int(ctrl["t_ns"][end]),
            },
        }
