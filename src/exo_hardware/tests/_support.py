"""Path bootstrap and deterministic ROS/CAN doubles; no hardware is opened."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Message(SimpleNamespace):
    """Minimal mutable ROS message shape for callback tests."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            header=SimpleNamespace(
                stamp=SimpleNamespace(sec=0, nanosec=0), frame_id=""
            ),
            name=[],
            effort=[],
            position=[],
            velocity=[],
            axes=[],
            buttons=[],
            data=0,
            orientation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
            angular_velocity=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            linear_acceleration=SimpleNamespace(x=0.0, y=0.0, z=9.80665),
        )
        self.__dict__.update(kwargs)


class Publisher:
    """Capture published messages."""

    def __init__(self) -> None:
        self.messages: list[Any] = []

    def publish(self, msg: Any) -> None:
        self.messages.append(msg)


class FakeNode:
    """Only the node operations exercised by these unit tests."""

    def __init__(
        self, name: str, parameter_overrides: dict | None = None
    ) -> None:
        self.parameters = dict(parameter_overrides or {})
        self.topics: list[tuple[str, list[str]]] = []

    def declare_parameter(self, name: str, value: Any, *args: Any) -> None:
        self.parameters.setdefault(name, value)

    def get_parameter(self, name: str) -> Any:
        return SimpleNamespace(value=self.parameters[name])

    def create_publisher(self, *args: Any) -> Publisher:
        return Publisher()

    def create_subscription(self, *args: Any) -> Any:
        return args

    def create_timer(self, *args: Any) -> Any:
        return args

    def create_service(self, *args: Any) -> Any:
        return args

    def get_logger(self) -> Any:
        return SimpleNamespace(
            info=lambda *a: None,
            error=lambda *a: None,
            warning=lambda *a: None,
        )

    def get_clock(self) -> Any:
        def now() -> Any:
            ns = time.time_ns()
            return SimpleNamespace(
                nanoseconds=ns,
                to_msg=lambda: SimpleNamespace(
                    sec=ns // 10**9, nanosec=ns % 10**9
                ),
            )

        return SimpleNamespace(now=now)

    def get_topic_names_and_types(self) -> list[tuple[str, list[str]]]:
        return self.topics

    def destroy_node(self) -> bool:
        return True


class FakeBus:
    """In-memory CAN with injectable per-motor failure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.sent: list[Any] = []
        self.incoming: list[Any] = []
        self.fail_motor: int | None = None
        self.closed = False

    def open(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def send(self, frame: Any) -> None:
        if frame.can_id & 255 == self.fail_motor:
            raise OSError("injected send failure")
        self.sent.append(frame)

    def read_available(self) -> list[Any]:
        frames, self.incoming = self.incoming, []
        return frames


@contextmanager
def node_runtime(module: Any) -> Iterator[None]:
    """Patch one module's node base, never install fake ROS into sys.modules."""
    with ExitStack() as stack:
        for name, method in FakeNode.__dict__.items():
            if callable(method):
                stack.enter_context(
                    patch.object(module.Node, name, method, create=True)
                )
        for name in (
            "JointState",
            "Joy",
            "Float64",
            "Float32",
            "String",
            "UInt32",
            "Imu",
            "Vector3Stamped",
            "ParameterDescriptor",
            "SetBool",
        ):
            stack.enter_context(
                patch.object(module, name, Message, create=True)
            )
        stack.enter_context(
            patch.object(module, "qos_profile_sensor_data", 1, create=True)
        )
        yield


def fresh_message(**kwargs: Any) -> Message:
    """Build a message with a valid wall-clock source timestamp."""
    msg = Message(**kwargs)
    ns = time.time_ns()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
    return msg
