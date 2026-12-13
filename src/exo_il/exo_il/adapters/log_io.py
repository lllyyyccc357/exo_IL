"""Synchronized multi-stream trial recorder and reader (JSONL + metadata JSON).

Enforces monotonic arrival timestamps and STRICT separation between
``controller_inputs`` and ``evaluation_labels`` so that privileged/logging-only
signals (FSR, reference video, teacher torque, ground-truth labels) can never
leak into controller inputs.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import ObservationSnapshot, ns

SCHEMA_VERSION = "exo_il.trial_log.v1"

# Keys that are strictly forbidden inside controller_inputs (checked case-insensitively
# across all nested mappings).
FORBIDDEN_CONTROLLER_KEYS: frozenset[str] = frozenset(
    {
        "fsr",
        "fsr_newton",
        "fsr_left",
        "fsr_right",
        "reference_video",
        "reference_video_path",
        "reference_video_frame",
        "teacher_torque",
        "teacher_torque_nm",
        "ground_truth",
        "evaluation_labels",
        "eval_labels",
    }
)


def _assert_clean_controller_inputs(
    value: Any,
    forbidden: frozenset[str] = FORBIDDEN_CONTROLLER_KEYS,
    prefix: str = "",
) -> None:
    """Recursively verify that no evaluation-only key leaks into controller_inputs.

    Inspects Mapping, list, and tuple containers at arbitrary nesting depth.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            key_lower = key_str.lower()
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_lower in forbidden:
                raise ValueError(
                    f"evaluation-only key '{path}' is forbidden in controller_inputs"
                )
            _assert_clean_controller_inputs(item, forbidden=forbidden, prefix=path)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            path = f"{prefix}[{idx}]"
            _assert_clean_controller_inputs(item, forbidden=forbidden, prefix=path)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all() and np.issubdtype(value.dtype, np.floating):
            raise ValueError("non-finite floating point value in trial record")
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        if not np.isfinite(val):
            raise ValueError("non-finite floating point value in trial record")
        return val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("non-finite floating point value in trial record")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TrialRecord:
    seq: int
    t_arrival_ns: int
    stream_timestamps_ns: dict[str, int]
    controller_inputs: dict[str, Any]
    evaluation_labels: dict[str, Any]


class SynchronizedTrialLogger:
    """Append-only synchronized trial recorder writing ``samples.jsonl`` and ``metadata.json``."""

    def __init__(
        self,
        trial_dir: str | Path,
        *,
        trial_id: str,
        clock_domain: str = "rpi_monotonic",
        metadata: Mapping[str, Any] | None = None,
        strict_monotonic: bool = True,
        extra_forbidden_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        if not trial_id:
            raise ValueError("trial_id must be non-empty")
        self.trial_dir = Path(trial_dir)
        self.trial_dir.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.trial_dir / "samples.jsonl"
        self.metadata_path = self.trial_dir / "metadata.json"
        self.trial_id = trial_id
        self.clock_domain = clock_domain
        self.strict_monotonic = strict_monotonic
        self.extra_metadata = dict(metadata) if metadata else {}
        self.forbidden_keys = (
            FORBIDDEN_CONTROLLER_KEYS | frozenset(k.lower() for k in extra_forbidden_keys)
            if extra_forbidden_keys
            else FORBIDDEN_CONTROLLER_KEYS
        )
        self._fh = self.samples_path.open("w", encoding="utf-8", newline="\n")
        self._closed = False
        self._count = 0
        self._first_t_ns: int | None = None
        self._last_t_ns: int | None = None

    def __enter__(self) -> "SynchronizedTrialLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def sample_count(self) -> int:
        return self._count

    def record(
        self,
        t_arrival_ns: int,
        controller_inputs: Mapping[str, Any],
        evaluation_labels: Mapping[str, Any] | None = None,
        *,
        stream_timestamps_ns: Mapping[str, int] | None = None,
    ) -> int:
        """Record one synchronized trial sample with monotonic arrival timestamp."""
        if self._closed:
            raise RuntimeError("cannot record to a closed SynchronizedTrialLogger")
        arrival = int(ns(t_arrival_ns))
        if self._last_t_ns is not None:
            if self.strict_monotonic and arrival <= self._last_t_ns:
                raise ValueError(
                    f"arrival timestamp {arrival} must strictly exceed previous {self._last_t_ns}"
                )
            if not self.strict_monotonic and arrival < self._last_t_ns:
                raise ValueError(
                    f"arrival timestamp {arrival} cannot precede previous {self._last_t_ns}"
                )

        if not isinstance(controller_inputs, Mapping):
            raise TypeError("controller_inputs must be a mapping")
        _assert_clean_controller_inputs(controller_inputs, forbidden=self.forbidden_keys)

        eval_dict: dict[str, Any] = {}
        if evaluation_labels is not None:
            if not isinstance(evaluation_labels, Mapping):
                raise TypeError("evaluation_labels must be a mapping")
            eval_dict = _to_jsonable(evaluation_labels)

        streams_dict: dict[str, int] = {}
        if stream_timestamps_ns is not None:
            for stream_name, ts in stream_timestamps_ns.items():
                streams_dict[str(stream_name)] = int(ns(ts))

        seq = self._count
        row = {
            "seq": seq,
            "t_arrival_ns": arrival,
            "stream_timestamps_ns": streams_dict,
            "controller_inputs": _to_jsonable(controller_inputs),
            "evaluation_labels": eval_dict,
        }
        self._fh.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
        if self._first_t_ns is None:
            self._first_t_ns = arrival
        self._last_t_ns = arrival
        self._count += 1
        return seq

    def flush(self) -> None:
        if not self._closed:
            self._fh.flush()

    def close(self) -> dict[str, Any]:
        if self._closed:
            return json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self._fh.flush()
        self._fh.close()
        self._closed = True
        meta = {
            "schema_version": SCHEMA_VERSION,
            "trial_id": self.trial_id,
            "clock_domain": self.clock_domain,
            "sample_count": self._count,
            "first_t_arrival_ns": self._first_t_ns,
            "last_t_arrival_ns": self._last_t_ns,
            "strict_monotonic": self.strict_monotonic,
            "forbidden_controller_keys": sorted(self.forbidden_keys),
            "samples_file": self.samples_path.name,
            "samples_sha256": _sha256_file(self.samples_path),
            "user_metadata": _to_jsonable(self.extra_metadata),
        }
        self.metadata_path.write_text(
            json.dumps(meta, indent=2, allow_nan=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return meta


class TrialLogReader:
    """Reader for synchronized trial logs enforcing controller/evaluation separation."""

    def __init__(
        self,
        trial_dir: str | Path,
        *,
        extra_forbidden_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.trial_dir = Path(trial_dir)
        self.samples_path = self.trial_dir / "samples.jsonl"
        self.metadata_path = self.trial_dir / "metadata.json"
        self.forbidden_keys = (
            FORBIDDEN_CONTROLLER_KEYS | frozenset(k.lower() for k in extra_forbidden_keys)
            if extra_forbidden_keys
            else FORBIDDEN_CONTROLLER_KEYS
        )
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"missing metadata file: {self.metadata_path}")
        if not self.samples_path.exists():
            raise FileNotFoundError(f"missing samples file: {self.samples_path}")

    def read_metadata(self) -> dict[str, Any]:
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def verify_integrity(self) -> bool:
        meta = self.read_metadata()
        expected = meta.get("samples_sha256")
        if not expected:
            return False
        return _sha256_file(self.samples_path) == expected

    def iter_records(self) -> Iterator[TrialRecord]:
        last_t: int | None = None
        with self.samples_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                t_arrival = int(ns(row["t_arrival_ns"]))
                if last_t is not None and t_arrival < last_t:
                    raise ValueError(
                        f"non-monotonic arrival timestamp at line {line_no}: {t_arrival} < {last_t}"
                    )
                last_t = t_arrival
                ctrl = row["controller_inputs"]
                _assert_clean_controller_inputs(ctrl, forbidden=self.forbidden_keys)
                yield TrialRecord(
                    seq=int(row["seq"]),
                    t_arrival_ns=t_arrival,
                    stream_timestamps_ns={
                        str(k): int(ns(v))
                        for k, v in row.get("stream_timestamps_ns", {}).items()
                    },
                    controller_inputs=ctrl,
                    evaluation_labels=row.get("evaluation_labels", {}),
                )

    def iter_snapshots(
        self, *, include_evaluation_labels: bool = False
    ) -> Iterator[ObservationSnapshot]:
        """Yield immutable ``ObservationSnapshot`` objects.

        By default (``include_evaluation_labels=False``), ``evaluation_labels``
        is always empty so runtime/controller consumers never see privileged labels.
        """
        for rec in self.iter_records():
            labels = rec.evaluation_labels if include_evaluation_labels else {}
            yield ObservationSnapshot(
                t_now=rec.t_arrival_ns,
                controller_inputs=rec.controller_inputs,
                evaluation_labels=labels,
            )

    def load_all(
        self, *, include_evaluation_labels: bool = False
    ) -> list[ObservationSnapshot]:
        return list(self.iter_snapshots(include_evaluation_labels=include_evaluation_labels))
