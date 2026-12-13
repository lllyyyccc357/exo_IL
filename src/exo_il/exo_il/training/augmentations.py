"""Physics-consistent augmentations for bilateral IMU and multimodal windows.

Conventions match ``exo_il.contracts``:
- IMU layout: ``[2, T, 6]`` (legs [left, right], channels [ax, ay, az, gx, gy, gz])
  where acceleration is m/s^2 and angular velocity is rad/s.
- Phase is in cycles ``[0, 1)`` (1 cycle = 2*pi rad); ``phase_unit`` is ``[cos, sin]``.
- Time step defaults to ``period_s = 0.01`` (100 Hz, 10 ms per sample).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping
import numpy as np


@dataclass(frozen=True)
class AugmentationConfig:
    """Hyperparameters for physics-consistent IMU and multimodal augmentations."""
    rotation_min_deg: float = 5.0
    rotation_max_deg: float = 15.0
    rotation_prob: float = 0.8
    accel_noise_std: float = 0.05
    gyro_noise_std: float = 0.02
    noise_scale_range: tuple[float, float] = (0.5, 1.5)
    noise_prob: float = 0.8
    speed_scale_range: tuple[float, float] = (0.85, 1.15)
    speed_prob: float = 0.7
    dropout_min_ms: float = 20.0
    dropout_max_ms: float = 100.0
    dropout_prob: float = 0.5
    visual_delay_max_ms: float = 150.0
    visual_dropout_prob: float = 0.15
    visual_delay_prob: float = 0.5
    period_s: float = 0.01

    def __post_init__(self):
        if self.rotation_min_deg < 0 or self.rotation_max_deg < self.rotation_min_deg:
            raise ValueError("invalid rotation degree bounds")
        if self.speed_scale_range[0] <= 0 or self.speed_scale_range[0] > self.speed_scale_range[1]:
            raise ValueError("invalid speed_scale_range")
        if self.dropout_min_ms < 0 or self.dropout_max_ms < self.dropout_min_ms:
            raise ValueError("invalid dropout_ms bounds")
        if self.period_s <= 0:
            raise ValueError("period_s must be positive")


def rotation_matrix_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues' rotation formula returning an exact SO(3) matrix."""
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = axis / norm
    ux, uy, uz = u
    k = np.array([
        [0.0, -uz, uy],
        [uz, 0.0, -ux],
        [-uy, ux, 0.0],
    ], dtype=np.float64)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)


def sample_mounting_rotation(
    rng: np.random.Generator,
    min_deg: float = 5.0,
    max_deg: float = 15.0,
) -> np.ndarray:
    """Sample a random 3D mounting rotation matrix with angle in [min_deg, max_deg]."""
    axis = rng.normal(size=3)
    while np.linalg.norm(axis) < 1e-8:
        axis = rng.normal(size=3)
    sign = -1.0 if rng.random() < 0.5 else 1.0
    angle_deg = sign * rng.uniform(min_deg, max_deg)
    return rotation_matrix_from_axis_angle(axis, math.radians(angle_deg))


def apply_mounting_rotation(
    imu: np.ndarray,
    rng: np.random.Generator | None = None,
    min_deg: float = 5.0,
    max_deg: float = 15.0,
    rotations: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply consistent 3D mounting rotation per leg to both accel XYZ and gyro XYZ.

    Args:
        imu: Array of shape ``[2, T, 6]`` (or ``[..., 2, T, 6]``).
        rng: Random generator used when ``rotations`` is None.
        min_deg: Minimum rotation magnitude in degrees (default 5.0).
        max_deg: Maximum rotation magnitude in degrees (default 15.0).
        rotations: Optional explicit ``[2, 3, 3]`` rotation matrices per leg.

    Returns:
        ``(rotated_imu, rotations)`` with ``rotations`` of shape ``[2, 3, 3]``.
        Euclidean norms of accel ``[..., :3]`` and gyro ``[..., 3:6]`` are preserved.
    """
    arr = np.asarray(imu, dtype=np.float32)
    if arr.ndim < 3 or arr.shape[-3] != 2 or arr.shape[-1] != 6:
        raise ValueError(f"expected IMU shape [..., 2, T, 6], got {arr.shape}")
    if rotations is None:
        if rng is None:
            rng = np.random.default_rng()
        rotations = np.stack([sample_mounting_rotation(rng, min_deg, max_deg) for _ in range(2)], axis=0)
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.shape != (2, 3, 3):
        raise ValueError(f"expected rotations shape (2, 3, 3), got {rotations.shape}")

    out = arr.astype(np.float64, copy=True)
    for leg in range(2):
        r_t = rotations[leg].T  # row-vector multiplication v @ R^T == (R @ v^T)^T
        out[..., leg, :, 0:3] = out[..., leg, :, 0:3] @ r_t
        out[..., leg, :, 3:6] = out[..., leg, :, 3:6] @ r_t
    return out.astype(arr.dtype, copy=False), rotations


def apply_sensor_noise(
    imu: np.ndarray,
    rng: np.random.Generator,
    valid: np.ndarray | None = None,
    accel_std: float = 0.05,
    gyro_std: float = 0.02,
    scale_range: tuple[float, float] = (0.5, 1.5),
) -> np.ndarray:
    """Add Gaussian sensor noise scaled per window to valid IMU samples."""
    arr = np.asarray(imu, dtype=np.float32).copy()
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    noise = np.zeros_like(arr)
    noise[..., 0:3] = rng.normal(0.0, accel_std * scale, size=arr[..., 0:3].shape)
    noise[..., 3:6] = rng.normal(0.0, gyro_std * scale, size=arr[..., 3:6].shape)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)[..., None]
        noise = np.where(mask, noise, 0.0)
    return (arr + noise).astype(arr.dtype, copy=False)


def _warp_phase_cycles(phase: np.ndarray, src_grid: np.ndarray) -> np.ndarray:
    """Unwrap periodic phase in cycles [0, 1), interpolate, and re-wrap."""
    phase = np.asarray(phase, dtype=np.float64)
    t_len = phase.shape[-1]
    base = np.arange(t_len, dtype=np.float64)
    unwrapped = np.unwrap(phase * (2.0 * np.pi), axis=-1) / (2.0 * np.pi)
    if unwrapped.ndim == 1:
        return np.mod(np.interp(src_grid, base, unwrapped), 1.0)
    out = np.empty_like(unwrapped)
    for leg in range(unwrapped.shape[0]):
        out[leg] = np.mod(np.interp(src_grid, base, unwrapped[leg]), 1.0)
    return out


def apply_time_speed_warp(
    imu: np.ndarray,
    speed_scale: float,
    valid: np.ndarray | None = None,
    phase: np.ndarray | None = None,
    toe_off: np.ndarray | None = None,
    motion_class: np.ndarray | None = None,
    anchor: str = "end",
    period_s: float = 0.01,
) -> dict[str, Any]:
    """Time/speed scaling (e.g. 0.85–1.15x) with synchronized phase/event label warping.

    Args:
        imu: Array ``[2, T, 6]``.
        speed_scale: Speed multiplier (>1 faster, <1 slower).
        valid: Optional ``[2, T]`` bool array.
        phase: Optional ``[2, T]`` phase in cycles ``[0, 1)``.
        toe_off: Optional ``[2, T]`` float/binary toe-off event array.
        motion_class: Optional ``[T]`` int motion class labels.
        anchor: ``'end'`` (causal, keeps current tick T-1 aligned) or ``'start'``.
        period_s: Sampling period in seconds used to recompute ``imu_age`` when ``valid`` is provided.

    Returns:
        Dict containing warped ``imu``, ``speed_scale``, and any provided warped labels
        (plus ``phase_unit`` ``[2, T, 2]`` when ``phase`` is provided, and ``imu_age``
        when ``valid`` is provided).
    """
    if speed_scale <= 0 or not math.isfinite(speed_scale):
        raise ValueError("speed_scale must be positive and finite")
    arr = np.asarray(imu, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 2 or arr.shape[2] != 6:
        raise ValueError(f"expected IMU shape (2, T, 6), got {arr.shape}")
    t_len = arr.shape[1]
    base = np.arange(t_len, dtype=np.float64)
    if anchor == "end":
        src_grid = (t_len - 1.0) - speed_scale * ((t_len - 1.0) - base)
    elif anchor == "start":
        src_grid = speed_scale * base
    else:
        raise ValueError(f"unknown anchor: {anchor}")
    src_grid = np.clip(src_grid, 0.0, max(t_len - 1.0, 0.0))
    nearest_idx = np.rint(src_grid).astype(np.int64)

    idx0 = np.floor(src_grid).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, max(t_len - 1, 0))
    w1 = np.where(idx1 > idx0, src_grid - idx0, 0.0)
    w0 = 1.0 - w1

    src_finite = np.isfinite(arr).all(axis=-1)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != (2, t_len):
            raise ValueError(f"expected valid shape (2, {t_len}), got {v.shape}")
        src_valid = v & src_finite
    else:
        src_valid = src_finite

    ok0 = (~(w0 > 0.0))[None, :] | src_valid[:, idx0]
    ok1 = (~(w1 > 0.0))[None, :] | src_valid[:, idx1]
    out_valid = ok0 & ok1

    safe_arr = np.where(src_valid[..., None], arr, 0.0).astype(np.float64, copy=False)
    warped_f64 = w0[None, :, None] * safe_arr[:, idx0, :] + w1[None, :, None] * safe_arr[:, idx1, :]
    warped_imu = np.where(out_valid[..., None], warped_f64, 0.0).astype(arr.dtype, copy=False)

    result: dict[str, Any] = {"imu": warped_imu, "speed_scale": float(speed_scale)}
    if valid is not None:
        result["imu_valid"] = out_valid.copy()
        result["imu_age"] = compute_age_from_valid(out_valid, period_s=period_s)
    if phase is not None:
        warped_phase = _warp_phase_cycles(phase, src_grid).astype(np.float32)
        result["phase"] = warped_phase
        rad = warped_phase * (2.0 * np.pi)
        result["phase_unit"] = np.stack((np.cos(rad), np.sin(rad)), axis=-1).astype(np.float32)
    if toe_off is not None:
        t_arr = np.asarray(toe_off, dtype=np.float32)
        result["toe_off"] = t_arr[:, nearest_idx].copy()
    if motion_class is not None:
        m_arr = np.asarray(motion_class, dtype=np.int64)
        result["motion_class"] = m_arr[nearest_idx].copy()
    return result


def compute_age_from_valid(valid: np.ndarray, period_s: float = 0.01) -> np.ndarray:
    """Compute per-sample staleness age in seconds from a boolean validity mask ``[2, T]``."""
    v = np.asarray(valid, dtype=bool)
    age = np.zeros(v.shape, dtype=np.float32)
    for leg in range(v.shape[0]):
        running = 0.0
        for t in range(v.shape[1]):
            if v[leg, t]:
                running = 0.0
            else:
                running += period_s
            age[leg, t] = running
    return age


def apply_structured_imu_dropout(
    imu: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
    min_ms: float = 20.0,
    max_ms: float = 100.0,
    period_s: float = 0.01,
    leg_mode: str = "random",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a contiguous 20–100 ms IMU dropout span and update validity/age arrays.

    Args:
        imu: ``[2, T, 6]`` IMU array.
        valid: ``[2, T]`` boolean validity mask.
        rng: Random generator.
        min_ms: Minimum contiguous dropout duration in ms (default 20 ms).
        max_ms: Maximum contiguous dropout duration in ms (default 100 ms).
        period_s: Sampling period in seconds (default 0.01 s = 10 ms).
        leg_mode: ``'random'`` (one or both legs), ``'left'``, ``'right'``, or ``'both'``.

    Returns:
        ``(dropped_imu, new_valid, new_age_s)``
    """
    arr = np.asarray(imu, dtype=np.float32).copy()
    new_valid = np.asarray(valid, dtype=bool).copy()
    t_len = arr.shape[1]
    period_ms = period_s * 1000.0
    min_steps = max(1, int(round(min_ms / period_ms)))
    max_steps = max(min_steps, min(t_len, int(round(max_ms / period_ms))))
    span = int(rng.integers(min_steps, max_steps + 1))
    start = int(rng.integers(0, max(1, t_len - span + 1)))
    end = min(t_len, start + span)

    if leg_mode == "left":
        legs = (0,)
    elif leg_mode == "right":
        legs = (1,)
    elif leg_mode == "both":
        legs = (0, 1)
    elif leg_mode == "random":
        choice = int(rng.integers(0, 3))
        legs = (0,) if choice == 0 else ((1,) if choice == 1 else (0, 1))
    else:
        raise ValueError(f"unknown leg_mode: {leg_mode}")

    for leg in legs:
        new_valid[leg, start:end] = False
        arr[leg, start:end, :] = 0.0
    new_age = compute_age_from_valid(new_valid, period_s=period_s)
    return arr, new_valid, new_age


def apply_visual_delay_staleness(
    vision_history: np.ndarray,
    vision_valid_history: np.ndarray,
    rng: np.random.Generator,
    max_delay_ms: float = 150.0,
    dropout_prob: float = 0.15,
    period_s: float = 0.01,
    base_age_s: float = 0.0,
) -> tuple[np.ndarray, bool, float]:
    """Inject causal visual delay/staleness or dropout without leaking future frames.

    Args:
        vision_history: Sequence of past-to-current visual frames/scores ``[T, ...]``.
        vision_valid_history: Boolean validity flags ``[T]``.
        rng: Random generator.
        max_delay_ms: Maximum delay to inject in milliseconds.
        dropout_prob: Probability of complete visual dropout (invalid frame).
        period_s: Sample period in seconds.
        base_age_s: Existing visual staleness in seconds.

    Returns:
        ``(selected_frame, is_valid, age_s)``
    """
    hist = np.asarray(vision_history)
    v_hist = np.asarray(vision_valid_history, dtype=bool)
    t_len = hist.shape[0]
    if t_len == 0:
        raise ValueError("vision_history cannot be empty")

    if rng.random() < dropout_prob:
        return np.zeros_like(hist[-1]), False, float(base_age_s + max_delay_ms / 1000.0)

    max_delay_steps = min(t_len - 1, max(0, int(round((max_delay_ms / 1000.0) / period_s))))
    delay_steps = int(rng.integers(0, max_delay_steps + 1)) if max_delay_steps > 0 else 0
    idx = (t_len - 1) - delay_steps
    is_valid = bool(v_hist[idx])
    frame = hist[idx].copy() if is_valid else np.zeros_like(hist[-1])
    age_s = float(base_age_s + delay_steps * period_s)
    return frame, is_valid, age_s


class PhysicsAugmentationPipeline:
    """Composable physics-consistent augmentation pipeline for IMU & multimodal windows."""

    def __init__(self, config: AugmentationConfig | None = None, seed: int | None = None):
        self.config = config or AugmentationConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: Mapping[str, Any], rng: np.random.Generator | None = None) -> dict[str, Any]:
        g = self.rng if rng is None else rng
        cfg = self.config
        out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample.items()}
        imu = np.asarray(out["imu"], dtype=np.float32)
        valid = np.asarray(out.get("imu_valid", np.ones(imu.shape[:2], dtype=bool)), dtype=bool)

        # 1. Time/speed scaling with synchronized label warping
        if g.random() < cfg.speed_prob:
            speed = float(g.uniform(cfg.speed_scale_range[0], cfg.speed_scale_range[1]))
            warped = apply_time_speed_warp(
                imu=imu,
                speed_scale=speed,
                valid=valid,
                phase=out.get("phase"),
                toe_off=out.get("toe_off"),
                motion_class=out.get("motion_class"),
                anchor="end",
                period_s=cfg.period_s,
            )
            imu = warped["imu"]
            valid = warped["imu_valid"]
            for key in ("phase", "phase_unit", "toe_off", "motion_class"):
                if key in warped:
                    out[key] = warped[key]

        # 2. Consistent 3D mounting rotation per leg
        if g.random() < cfg.rotation_prob:
            imu, _ = apply_mounting_rotation(
                imu, rng=g, min_deg=cfg.rotation_min_deg, max_deg=cfg.rotation_max_deg
            )

        # 3. Gaussian sensor noise scaling
        if g.random() < cfg.noise_prob:
            imu = apply_sensor_noise(
                imu,
                rng=g,
                valid=valid,
                accel_std=cfg.accel_noise_std,
                gyro_std=cfg.gyro_noise_std,
                scale_range=cfg.noise_scale_range,
            )

        # 4. Structured contiguous IMU dropout (20–100 ms)
        if g.random() < cfg.dropout_prob:
            imu, valid, age = apply_structured_imu_dropout(
                imu,
                valid,
                rng=g,
                min_ms=cfg.dropout_min_ms,
                max_ms=cfg.dropout_max_ms,
                period_s=cfg.period_s,
            )
        else:
            age = compute_age_from_valid(valid, period_s=cfg.period_s)

        out["imu"] = imu
        out["imu_valid"] = valid
        out["imu_age"] = age

        # 5. Visual delay / staleness injection (if visual history is provided)
        if "vision_history" in out and "vision_valid_history" in out and g.random() < cfg.visual_delay_prob:
            frame, v_valid, v_age = apply_visual_delay_staleness(
                out["vision_history"],
                out["vision_valid_history"],
                rng=g,
                max_delay_ms=cfg.visual_delay_max_ms,
                dropout_prob=cfg.visual_dropout_prob,
                period_s=cfg.period_s,
                base_age_s=float(out.get("vision_age", 0.0)),
            )
            out["vision_image"] = frame
            out["vision_valid"] = v_valid
            out["vision_age"] = v_age

        return out
