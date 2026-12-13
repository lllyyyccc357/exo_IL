"""ROS 2 Jazzy dual-rate node with bounded queues, clock sync, and offline mock mode.

Runs a 100 Hz fast control loop and a 10 Hz slow vision/planning loop with
strictly bounded ``deque(maxlen=...)`` queues. Supports single-process ``dual``
mode as well as split-process ``fast`` / ``slow`` modes connected over ROS 2
``/exo_il/slow_plan`` (``UInt8MultiArray``). When ``rclpy`` is unavailable
(e.g., on development laptops or CI), ``ExoILDualRateNode`` runs cleanly in
offline/mock mode so all control, queueing, clock-mapping, and framing logic
can be unit-tested.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import sys
import time
from typing import Any

import numpy as np

from ..config import Config
from ..contracts import CandidatePlan, GateDecision, GateState, TorqueCommand, ns
from ..control.decoder import AssistanceDecoder
from ..control.safety import IndependentSafetyLayer
from ..control.state_machine import PrepareConfirmWithdrawRecoverFSM
from ..replay.engine import SyntheticBaselinePolicy
from ..timing.clock import ClockMapper, Timestamp
from .mcu_protocol import (
    CMD_FLAG_ESTOP,
    CMD_FLAG_HANDHELD_ENABLE,
    CMD_FLAG_NONE,
    CMD_FLAG_RESET_FAULT,
    CMD_FLAG_SOFT_STOP,
    EDGE_ESTOP_RISING,
    EDGE_WITHDRAW_RISING,
    HANDHELD_ESTOP,
    HANDHELD_WITHDRAW,
    TEL_FLAG_ESTOP_ACTIVE,
    TEL_FLAG_FAULT_LATCHED,
    McuCommandFrame,
    McuMode,
    McuTelemetryFrame,
    ProtocolError,
)

try:
    import rclpy  # type: ignore[import-not-found]
    from rclpy.node import Node as _RosNode  # type: ignore[import-not-found]
    from std_msgs.msg import UInt8MultiArray  # type: ignore[import-not-found]

    ROS2_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on machines without ROS 2
    rclpy = None
    _RosNode = None
    UInt8MultiArray = None
    ROS2_AVAILABLE = False

_UINT32_MASK = 0xFFFFFFFF
_UINT32_HALF = 0x80000000
_TRUSTED_VISION_CLOCK_DOMAINS = frozenset({"pi", "virtual"})


def _seq_is_newer(seq: int, ref: int) -> bool:
    """Return True iff uint32 ``seq`` is strictly newer than ``ref`` (modular arithmetic)."""
    delta = (seq - ref) & _UINT32_MASK
    return 0 < delta < _UINT32_HALF


def ros_msg_to_bytes(data: Any) -> bytes:
    """Convert ROS UInt8MultiArray / ByteMultiArray ``.data`` payload into raw bytes.

    Handles ``bytes``, ``bytearray``, ``memoryview``, integer sequences
    (``UInt8MultiArray`` / ``array('B')``), and single-byte ``bytes`` element
    sequences (``ByteMultiArray``).
    """
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if data is None:
        raise TypeError("ROS byte-array data cannot be None")
    out = bytearray()
    for item in data:
        if isinstance(item, (bytes, bytearray, memoryview)):
            b = bytes(item)
            if len(b) != 1:
                raise ValueError(f"expected single-byte element, got length {len(b)}")
            out.append(b[0])
        elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
            val = int(item)
            if not (0 <= val <= 255):
                raise ValueError(f"byte element out of range [0, 255]: {val}")
            out.append(val)
        else:
            raise TypeError(f"unsupported ROS byte-array element type: {type(item).__name__}")
    return bytes(out)


def bytes_to_ros_data(payload: bytes) -> list[int]:
    """Encode raw bytes into ``UInt8MultiArray.data`` integer list."""
    return list(bytes(payload))


def encode_slow_plan_payload(plan: CandidatePlan, slow_result: dict[str, Any]) -> bytes:
    """Serialize a ``CandidatePlan`` and applicability scores for ``/exo_il/slow_plan``."""
    payload = {
        "plan_id": plan.plan_id,
        "t_anchor": int(plan.t_anchor),
        "t_ready": int(plan.t_ready),
        "t_expire": int(plan.t_expire),
        "control_times_ns": [int(v) for v in plan.control_times_ns.tolist()],
        "candidates": plan.candidates.tolist(),
        "evidence_id": plan.evidence_id,
        "clock_domain": plan.clock_domain,
        "evidence_time_ns": int(plan.evidence_time_ns) if plan.evidence_time_ns is not None else None,
        "evidence_dependencies": list(plan.evidence_dependencies),
        "p_prepare": float(slow_result["p_prepare"]),
        "p_applicable": float(slow_result["p_applicable"]),
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")


def encode_slow_fault_payload(t_now_ns: int, reason: str) -> bytes:
    """Serialize a slow-loop fault notification for split-process ``/exo_il/slow_plan``."""
    payload = {
        "fault": True,
        "t_now_ns": int(ns(t_now_ns)),
        "reason": str(reason),
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")


def decode_slow_plan_payload(raw: bytes) -> tuple[CandidatePlan, dict[str, float]]:
    """Deserialize ``/exo_il/slow_plan`` bytes into ``(CandidatePlan, slow_result)``."""
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("slow plan payload must be a JSON object")
        t_anchor = int(ns(data["t_anchor"]))
        t_ready = int(ns(data["t_ready"]))
        t_expire = int(ns(data["t_expire"]))
        raw_control_times = data["control_times_ns"]
        if not isinstance(raw_control_times, list):
            raise ValueError("control_times_ns must be a list")
        control_times = np.array([ns(x) for x in raw_control_times], dtype=np.int64)
        raw_ev_time = data.get("evidence_time_ns")
        evidence_time_ns = None if raw_ev_time is None else int(ns(raw_ev_time))
        raw_deps = data.get("evidence_dependencies", ())
        if not isinstance(raw_deps, (list, tuple)):
            raise ValueError("evidence_dependencies must be a list")
        plan = CandidatePlan(
            plan_id=str(data["plan_id"]),
            t_anchor=t_anchor,
            t_ready=t_ready,
            t_expire=t_expire,
            control_times_ns=control_times,
            candidates=np.array(data["candidates"], dtype=float),
            evidence_id=str(data["evidence_id"]),
            clock_domain=str(data.get("clock_domain", "virtual")),
            evidence_time_ns=evidence_time_ns,
            evidence_dependencies=tuple(str(x) for x in raw_deps),
        )
        p_prepare = float(data["p_prepare"])
        p_applicable = float(data["p_applicable"])
        if not (math.isfinite(p_prepare) and math.isfinite(p_applicable)):
            raise ValueError("slow plan applicability probabilities must be finite")
        return plan, {"p_prepare": p_prepare, "p_applicable": p_applicable}
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"invalid slow plan payload: {exc}") from exc


def encode_vision_payload(
    t_sample_ns: int,
    frame_id: str,
    stair_score: float,
    *,
    clock_domain: str = "virtual",
    t_arrival_ns: int | None = None,
    valid: bool = True,
    evidence_id: str | None = None,
) -> bytes:
    """Serialize a structured vision message carrying trusted sample time and frame ID."""
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError("frame_id must be a non-empty string")
    if not isinstance(clock_domain, str) or not clock_domain:
        raise ValueError("clock_domain must be a non-empty string")
    score = float(stair_score)
    if not math.isfinite(score):
        raise ValueError("stair_score must be finite")
    payload: dict[str, Any] = {
        "t_sample_ns": int(ns(t_sample_ns)),
        "frame_id": frame_id,
        "clock_domain": clock_domain,
        "stair_score": score,
        "valid": bool(valid),
        "evidence_id": evidence_id if evidence_id is not None else frame_id,
    }
    if t_arrival_ns is not None:
        payload["t_arrival_ns"] = int(ns(t_arrival_ns))
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")


def decode_vision_payload(raw: bytes) -> dict[str, Any]:
    """Deserialize a structured ``/exo_il/vision`` payload with strict schema validation."""
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("vision payload must be a JSON object")
        frame_id = data["frame_id"]
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("vision payload requires non-empty string frame_id")
        clock_domain = data["clock_domain"]
        if not isinstance(clock_domain, str) or not clock_domain:
            raise ValueError("vision payload requires non-empty string clock_domain")
        t_sample_ns = int(ns(data["t_sample_ns"]))
        raw_arrival = data.get("t_arrival_ns")
        t_arrival_ns = None if raw_arrival is None else int(ns(raw_arrival))
        stair_score = float(data["stair_score"])
        if not math.isfinite(stair_score):
            raise ValueError("vision stair_score must be finite")
        valid = bool(data.get("valid", True))
        raw_ev_id = data.get("evidence_id")
        evidence_id = frame_id if not raw_ev_id else str(raw_ev_id)
        return {
            "t_sample_ns": t_sample_ns,
            "t_arrival_ns": t_arrival_ns,
            "frame_id": frame_id,
            "clock_domain": clock_domain,
            "stair_score": stair_score,
            "valid": valid,
            "evidence_id": evidence_id,
        }
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"invalid vision payload: {exc}") from exc


@dataclass(frozen=True)
class VisionSample:
    """Bounded slow-loop vision observation."""

    t_sample_ns: int
    t_arrival_ns: int
    stair_score: float
    valid: bool = True
    evidence_id: str = ""
    frame_id: str = ""
    clock_domain: str = "virtual"

    def __post_init__(self) -> None:
        t_sample = int(ns(self.t_sample_ns))
        t_arrival = int(ns(self.t_arrival_ns))
        if t_sample > t_arrival:
            raise ValueError(
                f"VisionSample t_sample_ns ({t_sample}) cannot exceed t_arrival_ns ({t_arrival})"
            )
        score = float(self.stair_score)
        if not math.isfinite(score):
            raise ValueError("VisionSample stair_score must be finite")
        object.__setattr__(self, "t_sample_ns", t_sample)
        object.__setattr__(self, "t_arrival_ns", t_arrival)
        object.__setattr__(self, "stair_score", score)


@dataclass(frozen=True)
class FastStepOutput:
    t_now_ns: int
    decision: GateDecision
    torque_command: TorqueCommand
    mcu_frame: McuCommandFrame


class _BoundedQueue:
    """Fixed-capacity FIFO queue that drops oldest items on overflow."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self._buf: deque[Any] = deque(maxlen=maxlen)
        self.maxlen = maxlen
        self.dropped = 0

    def push(self, item: Any) -> None:
        if len(self._buf) == self.maxlen:
            self.dropped += 1
        self._buf.append(item)

    def latest(self) -> Any | None:
        return self._buf[-1] if self._buf else None

    def items(self) -> tuple[Any, ...]:
        return tuple(self._buf)

    def pop_all(self) -> list[Any]:
        items = list(self._buf)
        self._buf.clear()
        return items

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


class _BoundedClockSync:
    """Bounded-error Pi <-> MCU clock mapper using RTT or explicit trusted sync.

    One-way telemetry arrival timestamps NEVER establish ``synced = True`` because
    an arbitrary initial transit delay would be absorbed into the clock offset.
    """

    def __init__(
        self,
        *,
        max_pairs: int = 32,
        max_drift_ppm: float = 5_000.0,
        clock_drift_bound_ppm: float = 200.0,
        max_transit_jitter_ns: int = 10_000_000,
        max_rtt_ns: int = 20_000_000,
        max_error_bound_ns: int = 10_000_000,
        max_runtime_error_bound_ns: int = 15_000_000,
    ) -> None:
        self.max_pairs = max(2, int(max_pairs))
        self.max_drift_ppm = float(max_drift_ppm)
        self.clock_drift_bound_ppm = float(clock_drift_bound_ppm)
        self.max_transit_jitter_ns = int(ns(max_transit_jitter_ns))
        self.max_rtt_ns = int(ns(max_rtt_ns))
        self.max_error_bound_ns = int(ns(max_error_bound_ns))
        self.max_runtime_error_bound_ns = max(
            self.max_error_bound_ns, int(ns(max_runtime_error_bound_ns))
        )
        self._pairs: deque[tuple[int, int]] = deque(maxlen=self.max_pairs)
        self._pi_to_mcu = ClockMapper("pi", "mcu")
        self._mcu_to_pi = ClockMapper("mcu", "pi")
        self._offset_pi_minus_mcu_ns: int | None = None
        self._last_sync_pi_ns: int | None = None
        self.error_bound_ns: int | None = None
        self.synced = False

    def reset(self) -> None:
        self._pairs.clear()
        self._pi_to_mcu = ClockMapper("pi", "mcu")
        self._mcu_to_pi = ClockMapper("mcu", "pi")
        self._offset_pi_minus_mcu_ns = None
        self._last_sync_pi_ns = None
        self.error_bound_ns = None
        self.synced = False

    def observe(self, pi_ns: int, mcu_ns: int) -> bool:
        """One-way observation cannot establish bounded-error clock sync."""
        int(ns(pi_ns))
        int(ns(mcu_ns))
        return False

    def update_rtt(
        self,
        t_pi_send_ns: int,
        t_mcu_rx_ns: int,
        t_mcu_tx_ns: int,
        t_pi_rx_ns: int,
    ) -> bool:
        """Update Pi <-> MCU clock sync from a 4-timestamp bounded-RTT exchange."""
        t_send = int(ns(t_pi_send_ns))
        t_m_rx = int(ns(t_mcu_rx_ns))
        t_m_tx = int(ns(t_mcu_tx_ns))
        t_rx = int(ns(t_pi_rx_ns))

        pi_elapsed = t_rx - t_send
        mcu_proc = t_m_tx - t_m_rx
        if pi_elapsed < 0 or mcu_proc < 0:
            return False
        rtt_ns = pi_elapsed - mcu_proc
        if not (0 <= rtt_ns <= self.max_rtt_ns):
            return False
        error_bound = (rtt_ns + 1) // 2
        if error_bound > self.max_error_bound_ns:
            return False

        pi_mid = (t_send + t_rx) // 2
        mcu_mid = (t_m_rx + t_m_tx) // 2

        candidate_pairs = list(self._pairs)
        candidate_pairs.append((pi_mid, mcu_mid))
        if len(candidate_pairs) > self.max_pairs:
            candidate_pairs = candidate_pairs[-self.max_pairs :]

        try:
            pi_to_mcu = ClockMapper("pi", "mcu")
            mcu_to_pi = ClockMapper("mcu", "pi")
            for p_val, m_val in candidate_pairs:
                pi_to_mcu.observe(Timestamp(p_val, "pi"), Timestamp(m_val, "mcu"))
                mcu_to_pi.observe(Timestamp(m_val, "mcu"), Timestamp(p_val, "pi"))
            if abs(pi_to_mcu.drift_ppm) > self.max_drift_ppm:
                return False
        except ValueError:
            return False

        self._pairs.clear()
        self._pairs.extend(candidate_pairs)
        self._pi_to_mcu = pi_to_mcu
        self._mcu_to_pi = mcu_to_pi
        self._offset_pi_minus_mcu_ns = pi_mid - mcu_mid
        self._last_sync_pi_ns = pi_mid
        self.error_bound_ns = error_bound
        self.synced = True
        return True

    def set_trusted_sync(
        self,
        offset_ns: int,
        error_bound_ns: int = 0,
        sync_time_pi_ns: int = 0,
    ) -> bool:
        """Set clock offset (``pi_ns - mcu_ns``) from an external bounded-error sync source.

        ``sync_time_pi_ns`` anchors drift growth so uncertainty always grows with elapsed time.
        """
        offset = int(ns(offset_ns))
        err = int(ns(error_bound_ns))
        sync_t = int(ns(sync_time_pi_ns))
        if not (0 <= err <= self.max_error_bound_ns):
            return False
        self._pairs.clear()
        self._pi_to_mcu = ClockMapper("pi", "mcu")
        self._mcu_to_pi = ClockMapper("mcu", "pi")
        self._offset_pi_minus_mcu_ns = offset
        self._last_sync_pi_ns = sync_t
        self.error_bound_ns = err
        self.synced = True
        return True

    def effective_error_bound_ns(self, pi_now_ns: int) -> int | None:
        """Return total conservative error bound at ``pi_now_ns`` including drift growth.

        Returns ``None`` if unsynchronized or if accumulated uncertainty exceeds
        ``max_runtime_error_bound_ns`` (requiring re-synchronization).
        """
        if not self.synced or self.error_bound_ns is None or self._last_sync_pi_ns is None:
            return None
        now = int(ns(pi_now_ns))
        elapsed_ns = abs(now - self._last_sync_pi_ns)
        drift_ns = int(math.ceil(elapsed_ns * self.clock_drift_bound_ppm / 1_000_000.0))
        total_err = int(self.error_bound_ns) + drift_ns
        if total_err > self.max_runtime_error_bound_ns:
            return None
        return total_err

    def map_mcu_to_pi_conservative_lower(self, mcu_ns: int, pi_now_ns: int) -> int | None:
        """Conservative lower bound on true sample time in Pi domain (maximizes age).

        Propagates both anchor uncertainty ``e = error_bound_ns`` and rate-bounded
        drift ``d = clock_drift_bound_ppm / 1e6`` jointly through the exact rational
        inverse interval: ``y = (mcu_t - mcu_anchor) - e``, lower bound
        ``pi_anchor + floor(y / (1 - d))`` for ``y < 0`` else
        ``pi_anchor + floor(y / (1 + d))``.
        """
        if self.effective_error_bound_ns(pi_now_ns) is None:
            return None
        assert self._offset_pi_minus_mcu_ns is not None
        assert self._last_sync_pi_ns is not None
        assert self.error_bound_ns is not None
        mcu_t = int(ns(mcu_ns))
        pi_anchor = int(self._last_sync_pi_ns)
        mcu_anchor = pi_anchor - int(self._offset_pi_minus_mcu_ns)
        d = Fraction(self.clock_drift_bound_ppm).limit_denominator(1_000_000) / Fraction(1_000_000)
        if not (0 <= d < 1):
            return None
        x = mcu_t - mcu_anchor
        e = int(self.error_bound_ns)
        y = x - e
        denom = (1 - d) if y < 0 else (1 + d)
        dt_lower_frac = Fraction(y) / denom
        dt_lower = dt_lower_frac.numerator // dt_lower_frac.denominator
        total_err = x - dt_lower
        if total_err > self.max_runtime_error_bound_ns:
            return None
        return pi_anchor + dt_lower

    def map_pi_to_mcu(self, pi_ns: int) -> int:
        if not self.synced:
            raise RuntimeError("Pi <-> MCU clock is not synchronized")
        pi_t = int(ns(pi_ns))
        assert self._offset_pi_minus_mcu_ns is not None
        return pi_t - self._offset_pi_minus_mcu_ns

    def map_mcu_to_pi(self, mcu_ns: int) -> int:
        if not self.synced:
            raise RuntimeError("Pi <-> MCU clock is not synchronized")
        mcu_t = int(ns(mcu_ns))
        assert self._offset_pi_minus_mcu_ns is not None
        return mcu_t + self._offset_pi_minus_mcu_ns


class ExoILDualRateNode:
    """Dual-rate (100 Hz fast / 10 Hz slow) ROS 2 Jazzy node with mock fallback.

    Parameters
    ----------
    config:
        Timing and safety parameters (default ``Config()``: 10 ms fast, 100 ms slow).
    policy:
        Policy providing ``fast(inputs, t_now)`` and ``slow(inputs, t_now)``.
        Defaults to ``SyntheticBaselinePolicy()``.
    session_id:
        Reboot epoch identifier expected on incoming telemetry and stamped onto
        outgoing ``McuCommandFrame`` packets.
    telemetry_queue_len, vision_queue_len, command_queue_len:
        Strict ``maxlen`` bounds for internal queues.
    mock_mode:
        Force offline/mock mode even when ``rclpy`` is installed.
    node_name:
        ROS 2 node name when running live.
    loop_mode:
        ``"dual"`` (both 100 Hz fast and 10 Hz slow timers in one process),
        ``"fast"`` (100 Hz fast loop consuming ``/exo_il/slow_plan``), or
        ``"slow"`` (10 Hz slow loop publishing ``/exo_il/slow_plan``).
    """

    def __init__(
        self,
        config: Config | None = None,
        policy: Any | None = None,
        *,
        session_id: int = 1,
        telemetry_queue_len: int = 16,
        vision_queue_len: int = 4,
        command_queue_len: int = 16,
        command_horizon_ns: int = 30_000_000,
        mock_mode: bool | None = None,
        node_name: str = "exo_il_dual_rate_node",
        loop_mode: str = "dual",
    ) -> None:
        if loop_mode not in ("dual", "fast", "slow"):
            raise ValueError(f"loop_mode must be 'dual', 'fast', or 'slow', got {loop_mode!r}")
        self.config = config or Config()
        self.policy = policy or SyntheticBaselinePolicy()
        self.session_id = int(session_id)
        self.command_horizon_ns = int(ns(command_horizon_ns))
        self.node_name = node_name
        self.loop_mode = loop_mode
        self.mock_mode = (not ROS2_AVAILABLE) if mock_mode is None else bool(mock_mode)

        if not self.mock_mode and not ROS2_AVAILABLE:
            raise RuntimeError("rclpy is not installed; set mock_mode=True for offline execution")

        self.telemetry_queue = _BoundedQueue(telemetry_queue_len)
        self.vision_queue = _BoundedQueue(vision_queue_len)
        self.command_queue = _BoundedQueue(command_queue_len)

        self.fsm = PrepareConfirmWithdrawRecoverFSM()
        self.safety = IndependentSafetyLayer(self.config)
        self.decoder = AssistanceDecoder(self.config.residual_limit_nm)
        self._clock_sync = _BoundedClockSync()

        self._plan: CandidatePlan | None = None
        self._slow_result: dict[str, Any] = {"p_prepare": 0.0, "p_applicable": 0.0}
        self._last_imu_ns: int | None = None
        self._last_imu_values = np.zeros((2, 6), dtype=float)
        self._last_slow_ns: int | None = None
        self._last_telemetry_seq: int | None = None
        self._last_telemetry_mcu_time_ns: int | None = None
        self._last_imu_mcu_time_ns: int | None = None
        self._last_imu_arrival_ns: int | None = None
        self._reset_seq_watermark: int | None = None
        self._seen_vision_frame_ids: OrderedDict[str, int] = OrderedDict()
        self._max_seen_vision_frames = 256

        # Latched safety events at telemetry ingress (never overwritten by later normal packets)
        self._estop_latched = False
        self._withdraw_latched = False
        self._pending_fault_reset = False
        self._awaiting_reset_ack = False
        self._reset_ack_deadline_ns: int | None = None
        self.reset_ack_timeout_ns: int = 200_000_000

        self._plan_serial = 0
        self._cmd_sequence = 0
        self.fast_tick_count = 0
        self.slow_tick_count = 0
        self.rejected_telemetry_count = 0
        self.rejected_vision_count = 0
        self.corrupted_packet_count = 0

        self._ros_node: Any | None = None
        self._cmd_pub: Any | None = None
        self._plan_pub: Any | None = None
        self._fast_timer: Any | None = None
        self._slow_timer: Any | None = None

        if not self.mock_mode:  # pragma: no cover - requires ROS 2 runtime
            self._init_ros2_entities()

    @property
    def clock_synced(self) -> bool:
        return self._clock_sync.synced

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    def observe_clock_sync(self, pi_ns: int, mcu_ns: int) -> bool:
        """One-way observation (cannot establish bounded-error clock sync)."""
        return self._clock_sync.observe(pi_ns, mcu_ns)

    def update_clock_sync_rtt(
        self,
        t_pi_send_ns: int,
        t_mcu_rx_ns: int,
        t_mcu_tx_ns: int,
        t_pi_rx_ns: int,
    ) -> bool:
        """Establish or refine Pi <-> MCU clock sync via bounded-RTT 4-timestamp exchange."""
        return self._clock_sync.update_rtt(t_pi_send_ns, t_mcu_rx_ns, t_mcu_tx_ns, t_pi_rx_ns)

    def set_trusted_clock_sync(
        self,
        offset_ns: int,
        error_bound_ns: int = 0,
        sync_time_pi_ns: int = 0,
    ) -> bool:
        """Establish Pi <-> MCU clock sync from an external bounded-error source."""
        return self._clock_sync.set_trusted_sync(
            offset_ns, error_bound_ns, sync_time_pi_ns=sync_time_pi_ns
        )

    def request_fault_reset(self) -> None:
        """Request explicit ESTOP/fault reset on the next fast tick (if ESTOP is released)."""
        self._pending_fault_reset = True

    def switch_session(self, new_session_id: int) -> None:
        """Authorized transition to a new MCU reboot session, clearing prior session state."""
        self.session_id = int(new_session_id)
        self._invalidate_session_state()

    def reset_session(self, new_session_id: int) -> None:
        """Alias for ``switch_session(new_session_id)``."""
        self.switch_session(new_session_id)

    def _invalidate_session_state(self) -> None:
        self._plan = None
        self._slow_result = {"p_prepare": 0.0, "p_applicable": 0.0}
        self._last_slow_ns = None
        self._last_imu_ns = None
        self._last_imu_mcu_time_ns = None
        self._last_imu_arrival_ns = None
        self._last_telemetry_seq = None
        self._last_telemetry_mcu_time_ns = None
        self._reset_seq_watermark = None
        self._awaiting_reset_ack = False
        self._reset_ack_deadline_ns = None
        self._clock_sync.reset()
        self.telemetry_queue.clear()
        self._withdraw_latched = True

    def _init_ros2_entities(self) -> None:  # pragma: no cover - requires ROS 2 runtime
        self._ros_node = _RosNode(self.node_name)
        self._ros_node.create_subscription(
            UInt8MultiArray,
            "/exo_il/telemetry",
            self._on_ros_telemetry,
            self.telemetry_queue.maxlen,
        )
        self._ros_node.create_subscription(
            UInt8MultiArray,
            "/exo_il/vision",
            self._on_ros_vision,
            self.vision_queue.maxlen,
        )
        if self.loop_mode in ("dual", "fast"):
            self._cmd_pub = self._ros_node.create_publisher(
                UInt8MultiArray,
                "/exo_il/torque_cmd",
                self.command_queue.maxlen,
            )
            self._fast_timer = self._ros_node.create_timer(
                self.config.fast_period_ns * 1e-9,
                self.on_fast_timer,
            )
        if self.loop_mode == "fast":
            self._ros_node.create_subscription(
                UInt8MultiArray,
                "/exo_il/slow_plan",
                self._on_ros_slow_plan,
                self.vision_queue.maxlen,
            )
        if self.loop_mode == "slow":
            self._plan_pub = self._ros_node.create_publisher(
                UInt8MultiArray,
                "/exo_il/slow_plan",
                self.vision_queue.maxlen,
            )
        if self.loop_mode in ("dual", "slow"):
            self._slow_timer = self._ros_node.create_timer(
                self.config.slow_period_ns * 1e-9,
                self.on_slow_timer,
            )

    def _on_ros_telemetry(self, msg: Any) -> bool:
        try:
            raw = ros_msg_to_bytes(getattr(msg, "data", None))
            frame = McuTelemetryFrame.unpack(raw)
        except (ProtocolError, ValueError, TypeError, OverflowError):
            self.corrupted_packet_count += 1
            return False
        return self.ingest_telemetry(frame, t_arrival_ns=time.monotonic_ns())

    def _on_ros_vision(self, msg: Any, *, t_arrival_ns: int | None = None) -> bool:
        try:
            raw = ros_msg_to_bytes(getattr(msg, "data", None))
            payload = decode_vision_payload(raw)
        except (
            ProtocolError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            self.corrupted_packet_count += 1
            return False

        clock_domain = payload["clock_domain"]
        if clock_domain not in _TRUSTED_VISION_CLOCK_DOMAINS:
            self.rejected_vision_count += 1
            return False

        frame_id = payload["frame_id"]
        if frame_id in self._seen_vision_frame_ids:
            self.rejected_vision_count += 1
            return False

        t_sample_ns = payload["t_sample_ns"]
        try:
            if t_arrival_ns is not None:
                arrival = int(ns(t_arrival_ns))
            elif payload["t_arrival_ns"] is not None:
                arrival = int(ns(payload["t_arrival_ns"]))
            else:
                arrival = time.monotonic_ns()
            sample = VisionSample(
                t_sample_ns=t_sample_ns,
                t_arrival_ns=arrival,
                stair_score=payload["stair_score"],
                valid=payload["valid"],
                evidence_id=payload["evidence_id"],
                frame_id=frame_id,
                clock_domain=clock_domain,
            )
        except (ValueError, TypeError, OverflowError):
            self.corrupted_packet_count += 1
            return False

        self._seen_vision_frame_ids[frame_id] = t_sample_ns
        while len(self._seen_vision_frame_ids) > self._max_seen_vision_frames:
            self._seen_vision_frame_ids.popitem(last=False)
        self.ingest_vision(sample)
        return True

    def _on_ros_slow_plan(self, msg: Any) -> bool:
        try:
            raw = ros_msg_to_bytes(getattr(msg, "data", None))
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict) and parsed.get("fault") is True:
                t_fault = int(ns(parsed.get("t_now_ns", time.monotonic_ns())))
                reason = str(parsed.get("reason", "slow_fault"))
                self._handle_slow_fault(t_fault, RuntimeError(reason))
                return True
            plan, slow_result = decode_slow_plan_payload(raw)
        except (
            ProtocolError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            self.corrupted_packet_count += 1
            return False
        self._plan = plan
        self._slow_result = slow_result
        self._last_slow_ns = int(plan.t_ready)
        return True

    def ingest_telemetry(
        self,
        telemetry: McuTelemetryFrame | dict[str, Any],
        *,
        t_arrival_ns: int | None = None,
    ) -> bool:
        """Validate and ingest STM32 telemetry, latching safety events at ingress.

        Returns ``True`` if the packet was accepted, or ``False`` if rejected due
        to session mismatch, duplicate/stale uint32 sequence, or non-increasing
        MCU sample timestamp. Rejected packets NEVER renew ``_last_imu_ns``.
        """
        if isinstance(telemetry, McuTelemetryFrame):
            arrival = telemetry.mcu_time_ns if t_arrival_ns is None else int(ns(t_arrival_ns))
            ctrl = telemetry.to_controller_inputs(t_arrival_ns=arrival)
        else:
            ctrl = dict(telemetry)
            if t_arrival_ns is not None:
                ctrl["t_arrival_ns"] = int(ns(t_arrival_ns))
            elif "t_arrival_ns" not in ctrl:
                ctrl["t_arrival_ns"] = time.monotonic_ns()
            else:
                ctrl["t_arrival_ns"] = int(ns(ctrl["t_arrival_ns"]))

            # Combine raw state & edge bitmasks if supplied in dict form
            h_state = int(ctrl.get("handheld_state", 0))
            h_edges = int(ctrl.get("handheld_edges", 0))
            s_flags = int(ctrl.get("status_flags", 0))
            physical_estop = bool(
                ctrl.get("physical_estop", False)
                or (h_state & HANDHELD_ESTOP)
                or (s_flags & TEL_FLAG_ESTOP_ACTIVE)
            )
            edge_estop_rising = bool(
                ctrl.get("edge_estop_rising", False)
                or (h_edges & EDGE_ESTOP_RISING)
            )
            mcu_fault_latched = bool(
                ctrl.get("mcu_fault_latched", False)
                or (s_flags & TEL_FLAG_FAULT_LATCHED)
            )
            raw_emerg = bool(ctrl.get("emergency", False))
            if raw_emerg and not (physical_estop or edge_estop_rising or mcu_fault_latched):
                physical_estop = True
            ctrl["physical_estop"] = physical_estop
            ctrl["edge_estop_rising"] = edge_estop_rising
            ctrl["mcu_fault_latched"] = mcu_fault_latched
            ctrl["withdraw"] = bool(
                ctrl.get("withdraw", False)
                or (h_state & HANDHELD_WITHDRAW)
                or (h_edges & EDGE_WITHDRAW_RISING)
            )
            ctrl["emergency"] = bool(physical_estop or edge_estop_rising or mcu_fault_latched)

        arrival = int(ns(ctrl["t_arrival_ns"]))

        # 1. Session validation: reject wrong session WITHOUT clearing current session
        #    anti-replay watermarks (_last_telemetry_seq, _last_telemetry_mcu_time_ns,
        #    _last_imu_ns, or clock sync). Invalidate cached plan for fail-safe withdrawal.
        if "session_id" in ctrl and ctrl["session_id"] is not None:
            pkt_session = int(ctrl["session_id"])
            if pkt_session != self.session_id:
                self.rejected_telemetry_count += 1
                self._plan = None
                self._slow_result = {"p_prepare": 0.0, "p_applicable": 0.0}
                self._withdraw_latched = True
                return False

        # 2. Sequence & MCU timestamp monotonicity checks (evaluated before committing)
        pkt_seq: int | None = None
        seq_in_order = True
        if "sequence" in ctrl and ctrl["sequence"] is not None:
            pkt_seq = int(ctrl["sequence"]) & _UINT32_MASK
            if self._last_telemetry_seq is not None:
                seq_in_order = _seq_is_newer(pkt_seq, self._last_telemetry_seq)

        pkt_mcu_time: int | None = None
        time_in_order = True
        if "mcu_time_ns" in ctrl and ctrl["mcu_time_ns"] is not None:
            pkt_mcu_time = int(ns(ctrl["mcu_time_ns"]))
            if (
                self._last_telemetry_mcu_time_ns is not None
                and pkt_mcu_time <= self._last_telemetry_mcu_time_ns
            ):
                time_in_order = False

        # 3. Safety-event ingestion (current session): latch ESTOP / withdraw even on
        #    out-of-order packets so late safety edges are NEVER dropped, while ignoring
        #    replayed packets at or before the last explicit fault-reset sequence boundary.
        after_reset_boundary = (
            self._reset_seq_watermark is None
            or pkt_seq is None
            or _seq_is_newer(pkt_seq, self._reset_seq_watermark)
        )
        if after_reset_boundary:
            if ctrl.get("physical_estop", False) or ctrl.get("edge_estop_rising", False):
                self._estop_latched = True
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None
            elif ctrl.get("emergency", False) and not self._awaiting_reset_ack:
                self._estop_latched = True
            if ctrl.get("withdraw", False):
                self._withdraw_latched = True

        # Reject out-of-order / duplicate packets WITHOUT renewing IMU watchdog or advancing watermarks
        if not seq_in_order or not time_in_order:
            self.rejected_telemetry_count += 1
            return False

        # 4. In-order packet accepted: commit sequence/time watermarks
        if pkt_seq is not None:
            self._last_telemetry_seq = pkt_seq
        if pkt_mcu_time is not None:
            self._last_telemetry_mcu_time_ns = pkt_mcu_time

        # Complete reset handshake ONLY if fresh ack arrives strictly within deadline;
        # a late ack arriving after deadline MUST latch timeout fault instead of clearing wait.
        if self._awaiting_reset_ack:
            if self._reset_ack_deadline_ns is not None and arrival > self._reset_ack_deadline_ns:
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None
                self._estop_latched = True
            elif (
                after_reset_boundary
                and not ctrl.get("mcu_fault_latched", False)
                and not ctrl.get("physical_estop", False)
                and not ctrl.get("edge_estop_rising", False)
            ):
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None

        # 5. Map MCU sample time conservatively ONLY when bounded-error clock sync is valid;
        #    NEVER trust unmapped one-way arrival time as proving IMU freshness for TORQUE.
        mapped_sample_pi_ns: int | None
        if pkt_mcu_time is not None:
            lower = self._clock_sync.map_mcu_to_pi_conservative_lower(pkt_mcu_time, arrival)
            mapped_sample_pi_ns = None if lower is None else min(arrival, lower)
        else:
            mapped_sample_pi_ns = arrival

        ctrl["t_sample_pi_ns"] = mapped_sample_pi_ns

        # 6. Update IMU state using conservative mapped sample time (never renewed by rejected/unsynced packets)
        if mapped_sample_pi_ns is not None and ctrl.get("imu_valid", False) and "imu" in ctrl:
            imu_arr = np.array(ctrl["imu"], dtype=float, copy=True)
            if imu_arr.shape == (2, 6) and np.isfinite(imu_arr).all():
                self._last_imu_ns = mapped_sample_pi_ns
                self._last_imu_mcu_time_ns = pkt_mcu_time
                self._last_imu_arrival_ns = arrival
                self._last_imu_values = imu_arr

        self.telemetry_queue.push(ctrl)
        return True

    def ingest_vision(self, sample: VisionSample) -> None:
        """Push latest vision frame summary into bounded queue (dropping oldest on overflow)."""
        if not isinstance(sample, VisionSample):
            raise TypeError("sample must be a VisionSample")
        self.vision_queue.push(sample)

    def _latest_ready_vision(self, t_now_ns: int) -> VisionSample | None:
        """Return the newest VisionSample whose arrival and sample times are <= t_now_ns."""
        now = int(ns(t_now_ns))
        best: VisionSample | None = None
        for sample in self.vision_queue.items():
            if sample.t_arrival_ns <= now and sample.t_sample_ns <= now:
                if best is None or sample.t_sample_ns >= best.t_sample_ns:
                    best = sample
        return best

    def _effective_imu_sample_ns(self, t_now_ns: int) -> int | None:
        """Return conservative lower-bound IMU sample time in Pi domain at ``t_now_ns``."""
        now = int(ns(t_now_ns))
        if self._last_imu_ns is None:
            return None
        if self._last_imu_mcu_time_ns is not None:
            lower = self._clock_sync.map_mcu_to_pi_conservative_lower(
                self._last_imu_mcu_time_ns, now
            )
            if lower is None:
                return None
            if self._last_imu_arrival_ns is not None:
                return min(self._last_imu_arrival_ns, lower)
            return lower
        return self._last_imu_ns

    def _latest_inputs(self, t_now_ns: int) -> dict[str, Any]:
        now = int(ns(t_now_ns))
        tel = self.telemetry_queue.latest()
        vis = self._latest_ready_vision(now)
        eff_imu_ns = self._effective_imu_sample_ns(now)

        vis_fresh = bool(
            vis is not None
            and vis.valid
            and 0 <= (now - vis.t_sample_ns) <= self.config.slow_timeout_ns
        )

        imu_fresh = bool(
            tel is not None
            and tel.get("imu_valid", False)
            and eff_imu_ns is not None
            and 0 <= (now - eff_imu_ns) <= self.config.imu_timeout_ns
        )

        return {
            "imu": self._last_imu_values.copy(),
            "imu_valid": imu_fresh,
            "handheld_enable": bool(tel.get("handheld_enable", False)) if tel else False,
            "withdraw": bool((tel.get("withdraw", False) if tel else False) or self._withdraw_latched),
            "emergency": bool((tel.get("emergency", False) if tel else False) or self._estop_latched),
            "vision_valid": vis_fresh,
            "vision_sample_ns": int(vis.t_sample_ns) if vis is not None else -1,
            "vision_stair_score": float(vis.stair_score) if vis_fresh and vis is not None else 0.0,
            "t_now_ns": now,
        }

    def _handle_slow_fault(self, now: int, exc: Exception) -> None:
        """Fail-safe handler for slow-loop policy, plan construction, or publication errors."""
        self._estop_latched = True
        self._plan = None
        self._slow_result = {"p_prepare": 0.0, "p_applicable": 0.0}
        self._last_slow_ns = None
        self.fsm.invalidate(now)
        self.fsm.state = GateState.FAULT
        self.safety.fault_latched = True
        self.safety.previous = np.zeros(2, dtype=float)

        if self.loop_mode in ("dual", "fast"):
            valid_until_mcu_ns, _ = self._compute_mcu_deadline(now)
            self._cmd_sequence = (self._cmd_sequence + 1) & _UINT32_MASK
            estop_frame = McuCommandFrame(
                session_id=self.session_id,
                sequence=self._cmd_sequence,
                valid_until_ns=valid_until_mcu_ns,
                mode=McuMode.ESTOP,
                left_torque_nm=0.0,
                right_torque_nm=0.0,
                flags=CMD_FLAG_ESTOP,
            )
            self.command_queue.push(estop_frame)
            if self._cmd_pub is not None and UInt8MultiArray is not None:  # pragma: no cover
                msg = UInt8MultiArray()
                msg.data = bytes_to_ros_data(estop_frame.pack())
                self._cmd_pub.publish(msg)
        elif self.loop_mode == "slow":
            if self._plan_pub is not None and UInt8MultiArray is not None:  # pragma: no cover
                try:
                    msg = UInt8MultiArray()
                    msg.data = bytes_to_ros_data(encode_slow_fault_payload(now, type(exc).__name__))
                    self._plan_pub.publish(msg)
                except Exception:
                    pass

    def step_slow(self, t_now_ns: int) -> CandidatePlan | None:
        """Execute one 10 Hz slow-loop planning step inside a fail-safe boundary."""
        now = int(ns(t_now_ns))
        try:
            inputs = self._latest_inputs(now)
            result = self.policy.slow(inputs, now)
            vis = self._latest_ready_vision(now)
            if vis is not None and vis.valid:
                evidence_time_ns: int | None = int(vis.t_sample_ns)
                evidence = vis.evidence_id if vis.evidence_id else f"vision:{vis.t_sample_ns}"
            else:
                evidence_time_ns = None
                evidence = f"no_vision:{now}"

            ready = now
            expire = now + self.config.plan_lifetime_ns
            control_times = np.array(
                [now + (i * self.config.plan_lifetime_ns) // 3 for i in range(4)],
                dtype=np.int64,
            )
            plan = CandidatePlan(
                plan_id=f"plan:{self._plan_serial}",
                t_anchor=now,
                t_ready=ready,
                t_expire=expire,
                control_times_ns=control_times,
                candidates=result["candidates"],
                evidence_id=evidence,
                clock_domain="virtual",
                evidence_time_ns=evidence_time_ns,
            )
            slow_result = {
                "p_prepare": float(result["p_prepare"]),
                "p_applicable": float(result["p_applicable"]),
            }
            if not (
                math.isfinite(slow_result["p_prepare"])
                and math.isfinite(slow_result["p_applicable"])
            ):
                raise ValueError("slow policy returned non-finite applicability probabilities")

            if self._plan_pub is not None and UInt8MultiArray is not None:  # pragma: no cover
                msg = UInt8MultiArray()
                msg.data = bytes_to_ros_data(encode_slow_plan_payload(plan, slow_result))
                self._plan_pub.publish(msg)

            self._plan_serial += 1
            self._plan = plan
            self._slow_result = slow_result
            self._last_slow_ns = now
            self.slow_tick_count += 1
            return plan
        except Exception as exc:
            self._handle_slow_fault(now, exc)
            return None

    def _compute_mcu_deadline(self, pi_now_ns: int) -> tuple[int, bool]:
        """Map Pi command deadline conservatively into MCU clock domain.

        Evaluates drift uncertainty at ``pi_deadline = pi_now_ns + command_horizon_ns``
        so future horizon drift cannot overstate the MCU deadline.
        Returns ``(valid_until_mcu_ns, is_synced)``. When clock is unsynchronized
        or drift uncertainty exceeds bounds, returns ``(0, False)`` so callers
        forbid ``McuMode.TORQUE``.
        """
        now = int(ns(pi_now_ns))
        if self._clock_sync.effective_error_bound_ns(now) is None:
            return 0, False
        pi_deadline = now + self.command_horizon_ns
        err_deadline = self._clock_sync.effective_error_bound_ns(pi_deadline)
        if err_deadline is None:
            return 0, False
        mcu_deadline = self._clock_sync.map_pi_to_mcu(pi_deadline) - err_deadline
        return max(0, mcu_deadline), True

    def step_fast(self, t_now_ns: int, *, reset_fault: bool = False) -> FastStepOutput:
        """Execute one 100 Hz fast-loop control + safety + MCU framing step."""
        now = int(ns(t_now_ns))
        tel = self.telemetry_queue.latest()
        physical_estop = bool(tel.get("physical_estop", False)) if tel else False
        edge_estop_rising = bool(tel.get("edge_estop_rising", False)) if tel else False
        mcu_fault_latched = bool(tel.get("mcu_fault_latched", False)) if tel else False
        raw_withdraw = bool(tel.get("withdraw", False)) if tel else False

        # Physical ESTOP or rising ESTOP edge blocks fault reset; MCU fault latch alone
        # does NOT block an explicit reset handshake so Pi can send CMD_FLAG_RESET_FAULT.
        active_estop_trigger = bool(physical_estop or edge_estop_rising)

        want_reset = bool(reset_fault or self._pending_fault_reset)
        self._pending_fault_reset = False
        effective_reset = want_reset and not active_estop_trigger
        if effective_reset:
            self._estop_latched = False
            if self._last_telemetry_seq is not None:
                self._reset_seq_watermark = self._last_telemetry_seq
            if mcu_fault_latched:
                self._awaiting_reset_ack = True
                self._reset_ack_deadline_ns = now + self.reset_ack_timeout_ns
            else:
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None
            emergency = False
        elif active_estop_trigger:
            self._awaiting_reset_ack = False
            self._reset_ack_deadline_ns = None
            self._estop_latched = True
            emergency = True
        elif self._awaiting_reset_ack:
            if not mcu_fault_latched:
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None
                emergency = bool(self._estop_latched)
            elif self._reset_ack_deadline_ns is not None and now > self._reset_ack_deadline_ns:
                self._awaiting_reset_ack = False
                self._reset_ack_deadline_ns = None
                self._estop_latched = True
                emergency = True
            else:
                # Hold zero-torque standby while awaiting fresh MCU ack; do not re-latch cached fault.
                emergency = False
        else:
            emergency = bool(self._estop_latched or mcu_fault_latched)
            if emergency:
                self._estop_latched = True

        withdraw_event = bool(self._withdraw_latched or raw_withdraw)
        # Consume latched withdraw once delivered to the FSM on this fast tick
        self._withdraw_latched = False

        inputs = self._latest_inputs(now)
        inputs["emergency"] = emergency
        inputs["withdraw"] = withdraw_event

        eff_imu_ns = self._effective_imu_sample_ns(now)
        imu_stale = (
            eff_imu_ns is None
            or not (0 <= (now - eff_imu_ns) <= self.config.imu_timeout_ns)
        )
        slow_stale = (
            self._last_slow_ns is None
            or not (0 <= (now - self._last_slow_ns) <= self.config.slow_timeout_ns)
        )

        reset_hold = bool(effective_reset or self._awaiting_reset_ack)

        # Safety boundary around policy / FSM / plan interpolation / decoder
        try:
            gait = self.policy.fast(inputs, now)
            plan_ev_time = (
                int(self._plan.evidence_time_ns)
                if (self._plan is not None and self._plan.evidence_time_ns is not None)
                else -1
            )
            decision = self.fsm.tick(
                now,
                p_prepare=self._slow_result["p_prepare"],
                p_applicable=self._slow_result["p_applicable"],
                imu_confirm=bool(gait["confirm"]),
                lead=gait["lead"],
                evidence_id=self._plan.evidence_id if self._plan else "",
                evidence_time=plan_ev_time,
                plan=self._plan,
                withdraw=withdraw_event or imu_stale or slow_stale or reset_hold,
                fault=emergency,
                reset_fault=effective_reset,
            )

            requested = np.zeros(2, dtype=float)
            if decision.plan_id is not None and self._plan is not None and not reset_hold:
                requested = self.decoder.decode(
                    gait["phase"],
                    self._plan.parameters(now, decision.lead),
                    decision.gate,
                )
        except Exception as exc:
            # Any policy/plan/decoder contract error MUST latch fault and hard-cut to zero/ESTOP
            emergency = True
            self._estop_latched = True
            self._awaiting_reset_ack = False
            self._reset_ack_deadline_ns = None
            if self.fsm.last_tick < now:
                decision = self.fsm.tick(now, fault=True)
            else:
                self.fsm.invalidate(now)
                self.fsm.state = GateState.FAULT
                decision = GateDecision(
                    now,
                    GateState.FAULT,
                    (0.0, 0.0),
                    None,
                    None,
                    f"fault:{type(exc).__name__}",
                )
            requested = np.zeros(2, dtype=float)

        valid_until_mcu_ns, clock_ok = self._compute_mcu_deadline(now)
        if not clock_ok or reset_hold:
            requested = np.zeros(2, dtype=float)

        torque_cmd = self.safety.apply(
            requested,
            now,
            last_imu_ns=eff_imu_ns,
            last_slow_ns=self._last_slow_ns,
            emergency=emergency,
            reset_fault=effective_reset,
        )

        flags = CMD_FLAG_NONE
        if inputs["handheld_enable"]:
            flags |= CMD_FLAG_HANDHELD_ENABLE
        if reset_hold:
            flags |= CMD_FLAG_RESET_FAULT

        if emergency or decision.state == GateState.FAULT or self.safety.fault_latched:
            mode = McuMode.ESTOP
            flags |= CMD_FLAG_ESTOP
            out_torque = (0.0, 0.0)
        elif reset_hold:
            # Emit zero-torque STANDBY carrying CMD_FLAG_RESET_FAULT until MCU ack arrives
            mode = McuMode.STANDBY
            out_torque = (0.0, 0.0)
        elif not clock_ok:
            # Forbid TORQUE mode when Pi <-> MCU clock is unsynchronized
            mode = McuMode.STANDBY
            out_torque = (0.0, 0.0)
        elif decision.state == GateState.ACTIVE:
            mode = McuMode.TORQUE
            out_torque = (float(torque_cmd.torque_nm[0]), float(torque_cmd.torque_nm[1]))
        elif decision.state == GateState.WITHDRAW:
            mode = McuMode.SOFT_STOP
            flags |= CMD_FLAG_SOFT_STOP
            out_torque = (float(torque_cmd.torque_nm[0]), float(torque_cmd.torque_nm[1]))
        else:
            mode = McuMode.STANDBY
            out_torque = (float(torque_cmd.torque_nm[0]), float(torque_cmd.torque_nm[1]))

        self._cmd_sequence = (self._cmd_sequence + 1) & _UINT32_MASK
        mcu_frame = McuCommandFrame(
            session_id=self.session_id,
            sequence=self._cmd_sequence,
            valid_until_ns=valid_until_mcu_ns,
            mode=mode,
            left_torque_nm=out_torque[0],
            right_torque_nm=out_torque[1],
            flags=flags,
        )
        self.command_queue.push(mcu_frame)
        self.fast_tick_count += 1

        if self._cmd_pub is not None and UInt8MultiArray is not None:  # pragma: no cover
            msg = UInt8MultiArray()
            msg.data = bytes_to_ros_data(mcu_frame.pack())
            self._cmd_pub.publish(msg)

        return FastStepOutput(
            t_now_ns=now,
            decision=decision,
            torque_command=torque_cmd,
            mcu_frame=mcu_frame,
        )

    def on_fast_timer(self) -> FastStepOutput:
        """ROS 2 100 Hz timer callback."""
        return self.step_fast(time.monotonic_ns())

    def on_slow_timer(self) -> CandidatePlan:
        """ROS 2 10 Hz timer callback."""
        return self.step_slow(time.monotonic_ns())

    def destroy(self) -> None:
        if self._ros_node is not None:  # pragma: no cover
            self._ros_node.destroy_node()
            self._ros_node = None


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m exo_il.adapters.ros2_bridge",
        description="Run the exo_IL ROS 2 Jazzy dual-rate (100 Hz fast / 10 Hz slow) control bridge.",
    )
    parser.add_argument(
        "--loop",
        "--mode",
        dest="loop",
        choices=("dual", "fast", "slow"),
        default="dual",
        help="Execution loop mode: 'dual' (single-process 100Hz+10Hz), 'fast' (100Hz), or 'slow' (10Hz).",
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=1,
        help="MCU reboot-epoch session_id (uint32).",
    )
    parser.add_argument(
        "--node-name",
        type=str,
        default="",
        help="ROS 2 node name (default: exo_il_<loop>_node).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in offline/mock mode without requiring rclpy.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Execute a single control/planning cycle and exit cleanly.",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=0,
        help="In mock mode, stop cleanly after N ticks (0 = run continuously).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print startup plan without spinning.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    node_name = args.node_name or f"exo_il_{args.loop}_node"

    if args.dry_run:
        print(
            f"exo_il.adapters.ros2_bridge dry-run: loop={args.loop} "
            f"session_id={args.session_id} node_name={node_name} "
            f"mock={args.mock} ros2_available={ROS2_AVAILABLE}"
        )
        return 0

    if args.mock:
        node = ExoILDualRateNode(
            session_id=args.session_id,
            mock_mode=True,
            node_name=node_name,
            loop_mode=args.loop,
        )
        max_ticks = 1 if args.once else int(args.max_ticks)
        period_ns = (
            node.config.slow_period_ns if args.loop == "slow" else node.config.fast_period_ns
        )
        slow_ratio = max(1, node.config.slow_period_ns // node.config.fast_period_ns)
        ticks = 0
        t_ns = time.monotonic_ns()
        try:
            while True:
                if args.loop in ("dual", "slow") and (args.loop == "slow" or ticks % slow_ratio == 0):
                    node.step_slow(t_ns)
                if args.loop in ("dual", "fast"):
                    node.step_fast(t_ns)
                ticks += 1
                if max_ticks > 0 and ticks >= max_ticks:
                    break
                time.sleep(period_ns * 1e-9)
                t_ns = max(t_ns + 1, time.monotonic_ns())
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy()
        return 0

    if not ROS2_AVAILABLE or rclpy is None:
        print(
            "ERROR: rclpy is not installed; cannot launch live ROS 2 node "
            "(pass --mock for offline execution or --dry-run to validate configuration).",
            file=sys.stderr,
        )
        return 2

    rclpy.init(args=None)  # pragma: no cover - requires ROS 2 runtime
    node = ExoILDualRateNode(  # pragma: no cover
        session_id=args.session_id,
        mock_mode=False,
        node_name=node_name,
        loop_mode=args.loop,
    )
    try:  # pragma: no cover
        if args.once:
            rclpy.spin_once(node._ros_node, timeout_sec=0.1)
        else:
            rclpy.spin(node._ros_node)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:  # pragma: no cover
        node.destroy()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
