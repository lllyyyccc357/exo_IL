"""CSV schemas, source clocks, dynamic IMUs and graceful close."""

from _support import node_runtime, fresh_message, Message
import csv
from pathlib import Path
import tempfile
import unittest
from exo_hardware.recorder import headless_recorder as recorder


class RecorderTests(unittest.TestCase):
    def test_csv_flush_count_and_timestamp_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sink = recorder.CsvSink(Path(directory) / "test.csv", ["value"])
            sink.write({"value": 1.25})
            self.assertEqual(sink.count, 1)
            self.assertIn("1.25", (Path(directory) / "test.csv").read_text())
            sink.close()
            self.assertTrue(sink.file.closed)
        self.assertEqual(recorder.stamp_ns(Message().header, 123), 123)
        self.assertEqual(recorder.safe_name("left/imu"), "left_imu")

    def test_full_csv_callbacks_imu_discovery_and_close(self) -> None:
        with tempfile.TemporaryDirectory() as directory, node_runtime(
            recorder
        ):
            node = recorder.HeadlessRecorder({"output_dir": directory})
            other = recorder.HeadlessRecorder({"output_dir": directory})
            self.assertNotEqual(node.directory, other.directory)
            other.destroy_node()
            node._joy(fresh_message(axes=[0.1, -0.2], buttons=[1]))
            node._command(fresh_message(effort=[0.3, -0.4]))
            node._joint_states(
                fresh_message(
                    name=["left_motor", "right_motor"],
                    position=[1],
                    velocity=[],
                    effort=[0.3, -0.4],
                )
            )
            node._motor_status(
                Message(data='{"state":"disabled","armed":false}')
            )
            node._motor_status(Message(data="broken json"))
            node._joystick_limit(Message(data=5))
            node._motor_command(1, Message(data=0.3))
            node._angle(1, Message(data=1.2))
            node.topics = [
                ("/exo/imu/left/data", ["sensor_msgs/msg/Imu"]),
                ("/unrelated", ["sensor_msgs/msg/Imu"]),
            ]
            node._discover_imus()
            node._discover_imus()
            self.assertEqual(len(node.imu_subs), 1)
            sample = fresh_message()
            sample.header.frame_id = "left_imu_link"
            node._imu("/exo/imu/left/data", sample)
            node._status()
            node.destroy_node()

            def rows(name: str) -> list[dict[str, str]]:
                with (node.directory / name).open() as stream:
                    return list(csv.DictReader(stream))

            self.assertEqual(len(rows("control.csv")), 4)
            self.assertEqual(
                rows("motor_angles.csv")[0]["position_rad"], "1.2"
            )
            self.assertEqual(rows("joint_states.csv")[1]["position_rad"], "")
            self.assertEqual(
                rows("motor_status.csv")[1]["raw_json"], "broken json"
            )
            imu = rows("imu_left.csv")[0]
            self.assertEqual(imu["frame_id"], "left_imu_link")
            self.assertEqual(
                int(imu["source_ns"]), recorder.stamp_ns(sample.header, 0)
            )
            self.assertTrue(
                all(
                    s.file.closed
                    for s in (
                        node.control,
                        node.angles,
                        node.joints,
                        node.motor_status,
                        *node.imu_sinks.values(),
                    )
                )
            )
            self.assertEqual(
                {p.name for p in node.directory.iterdir()},
                {
                    "control.csv",
                    "motor_angles.csv",
                    "joint_states.csv",
                    "motor_status.csv",
                    "imu_left.csv",
                },
            )

    def test_sanitized_imu_names_do_not_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory, node_runtime(
            recorder
        ):
            node = recorder.HeadlessRecorder({"output_dir": directory})
            node.topics = [
                ("/exo/imu/a.b/data", ["sensor_msgs/msg/Imu"]),
                ("/exo/imu/a_b/data", ["sensor_msgs/msg/Imu"]),
            ]
            node._discover_imus()
            for topic, _ in node.topics:
                node._imu(topic, fresh_message())
            node.destroy_node()
            self.assertTrue((node.directory / "imu_a_b.csv").exists())
            self.assertTrue((node.directory / "imu_a_b_1.csv").exists())
