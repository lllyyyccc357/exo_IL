"""Enforce headless imports, optional dependencies and shell invariants."""

from _support import ROOT
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BoundaryTests(unittest.TestCase):
    def test_ast_has_zero_gui_imports_or_display_calls(self) -> None:
        violations = []
        for path in ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            aliases = {}
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                    aliases.update(
                        {a.asname or a.name: a.name for a in node.names}
                    )
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [
                        (node.module or "") + "." + a.name for a in node.names
                    ]
                    aliases.update(
                        {
                            a.asname
                            or a.name: (node.module or "") + "." + a.name
                            for a in node.names
                        }
                    )
                for name in names:
                    if name.split(".")[0] in (
                        "tkinter",
                        "matplotlib",
                        "wx", "pygame", "pyglet", "OpenGL", "pyqtgraph",
                    ) or name.startswith(("PyQt", "PySide", "PIL.ImageTk")):
                        violations.append((str(path), name))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    first, _, rest = name.partition(".")
                    resolved = aliases.get(first, first) + (
                        "." + rest if rest else ""
                    )
                    if resolved in (
                        "cv2.imshow", "cv2.namedWindow", "cv2.waitKey",
                        "cv2.waitKeyEx", "cv2.startWindowThread",
                        "cv2.selectROI", "cv2.selectROIs",
                    ) or resolved.endswith((".show", ".mainloop", ".exec_")):
                        violations.append((str(path), resolved))
        self.assertEqual(violations, [])

    def test_zero_previous_platform_references(self) -> None:
        # Assemble deny-list so this test is itself free of retired identifiers.
        forbidden = ("rdk" + "x5", "rdk" + "_x5", "tr" + "os", "hum" + "ble", "rdk" + " x5")
        violations = []
        for path in ROOT.rglob("*"):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            content = str(path.relative_to(ROOT)).lower()
            if path.is_file():
                content += "\n" + path.read_text(encoding="utf-8").lower()
            for token in forbidden:
                if token in content:
                    violations.append((str(path), token))
        self.assertEqual(violations, [])

    def test_jazzy_launcher_and_safe_defaults(self) -> None:
        script = (ROOT / "scripts/start_rpi5_headless.sh").read_text()
        self.assertIn('${ROS_SETUP:-/opt/ros/jazzy/setup.bash}', script)
        self.assertIn('-p auto_enable:=false -p torque_limit_nm:=10.0', script)
        self.assertIn('${CAN_INTERFACE:-can0}', script)
        self.assertIn('socketcan|slcan', script)

    def test_all_functions_have_annotations_and_docstrings(self) -> None:
        for path in (ROOT / "exo_hardware").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.FunctionDef):
                    self.assertIsNotNone(node.returns, f"{path}: {node.name}")
                    self.assertTrue(
                        ast.get_docstring(node), f"{path}: {node.name}"
                    )
                    for arg in (
                        node.args.posonlyargs
                        + node.args.args
                        + node.args.kwonlyargs
                    ):
                        if arg.arg not in ("self", "cls"):
                            self.assertIsNotNone(
                                arg.annotation,
                                f"{path}: {node.name}.{arg.arg}",
                            )

    def test_scripts_lf_executable_syntax_and_side_effect_free_check(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            env = dict(
                os.environ,
                HOME=directory,
                PYTHON_BIN=sys.executable,
                ROS_SETUP=str(home / "poison.sh"),
            )
            (home / "poison.sh").write_text('touch "$HOME/changed"\nexit 99\n')
            before = {
                str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in ROOT.rglob("*")
                if p.is_file()
            }
            for script in (ROOT / "scripts").glob("*.sh"):
                self.assertNotIn(b"\r", script.read_bytes())
                self.assertTrue(os.access(script, os.X_OK))
                subprocess.run(
                    ["bash", "-n", str(script)],
                    check=True,
                    capture_output=True,
                )
                result = subprocess.run(
                    [str(script), "--check"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse((home / "changed").exists())
                self.assertEqual(
                    sorted(p.name for p in home.iterdir()), ["poison.sh"]
                )
            after = {
                str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in ROOT.rglob("*")
                if p.is_file()
            }
            self.assertEqual(before, after)
            bad = subprocess.run(
                [str(ROOT / "scripts/start_rpi5_headless.sh"), "--bad"],
                env=env,
                capture_output=True,
            )
            self.assertEqual(bad.returncode, 2)

    def test_import_every_module_without_ros_or_serial(self) -> None:
        code = """
import builtins, importlib, pathlib
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'rclpy', 'serial'}:
        raise ImportError('blocked optional dependency')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
root = pathlib.Path('exo_hardware')
for path in root.rglob('*.py'):
    name = '.'.join(path.with_suffix('').parts)
    importlib.import_module(name)
from exo_hardware.motor.torque_driver import TorqueDriver
try:
    TorqueDriver()
except RuntimeError as exc:
    assert 'ROS 2' in str(exc)
else:
    raise AssertionError('missing ROS must fail explicitly at construction')
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
