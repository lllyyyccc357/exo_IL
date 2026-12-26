"""Offline integration tests; all temporary artifacts stay under this directory."""
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
PYTHON = '/home/lyc/miniconda3/envs/exo-control/bin/python'


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', LAPTOP_PYTHON=PYTHON)
    result = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    if result.returncode:
        raise AssertionError(result.stdout)
    return result.stdout


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


class RpiBenchTests(unittest.TestCase):
    def test_shell_and_offline_check(self):
        script = HERE/'deploy_and_run_rpi.sh'
        self.assertNotIn(b'\r', script.read_bytes())
        self.assertTrue(os.access(script, os.X_OK))
        run('bash', '-n', str(script))
        self.assertIn('PASS', run('bash', str(script), '--check'))

    def test_bench_import_without_torch(self):
        # Fail on any direct or transitive attempt to import torch.
        run(PYTHON, '-c', '''
import importlib.abc, runpy, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise RuntimeError('torch import forbidden on Pi')
sys.meta_path.insert(0, BlockTorch())
runpy.run_path(sys.argv[1], run_name='import_check')
''', str(HERE/'bench_rpi_onnx.py'))
        tree = ast.parse((HERE/'bench_rpi_onnx.py').read_text())
        allowed = set(sys.stdlib_module_names) | {'numpy', 'onnxruntime'}
        for node in ast.walk(tree):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for module in modules:
                self.assertIn(module.split('.')[0], allowed)

    def test_export_and_bench(self):
        with tempfile.TemporaryDirectory(prefix='.unit-', dir=HERE) as directory:
            root = Path(directory)
            models, output = root/'models', root/'output'
            run(PYTHON, str(HERE/'export_onnx_models.py'), '--skip-85m', '--out-dir', str(models))
            manifest = json.loads((models/'manifest.json').read_text())
            self.assertEqual(len(manifest['models']), 13)
            self.assertTrue(finite(manifest))
            for row in manifest['models']:
                self.assertTrue((models/row['filename']).is_file())
                # Quantization is lossy: never disguise its actual difference.
                if row['precision'] == 'fp32':
                    self.assertLess(row['max_abs_diff_vs_torch'], 1e-4, row['name'])
                else:
                    self.assertGreaterEqual(row['max_abs_diff_vs_torch'], 0)
            run(PYTHON, str(HERE/'bench_rpi_onnx.py'), '--models-dir', str(models),
                '--out-dir', str(output), '--warmup', '1', '--iters', '2', '--threads', '1')
            result = json.loads((output/'rpi4b_results.json').read_text(),
                                parse_constant=lambda x: self.fail(f'Nonfinite JSON: {x}'))
            self.assertTrue(finite(result))
            self.assertEqual(len(result['models']), 13)
            for row in result['models']:
                self.assertEqual(row['status'], 'ok')
                self.assertEqual(row['iterations'], 2)
                self.assertEqual(row['warmup'], 1)
                self.assertEqual(len(row['raw_ms']), 2)
                self.assertGreater(row['mean_ms'], 0)
            self.assertEqual(len(result['loop_estimates']), 4)
            index = {r['name']: r for r in result['models']}
            for estimate in result['loop_estimates']:
                if not estimate['missing']:
                    self.assertAlmostEqual(estimate['sum_mean_ms'],
                                           sum(index[n]['mean_ms'] for n in estimate['parts']))
            self.assertFalse(result['loop_estimates'][0]['missing'])
            self.assertFalse(result['loop_estimates'][1]['missing'])
            self.assertTrue(result['loop_estimates'][2]['missing'])
            report = (output/'RPI4B_REPORT.md').read_text()
            self.assertIn('Sum-of-parts microbenchmark', report)
            self.assertIn('性能报告', report)
            self.assertIn('tiny_imu_student_int8', report)
            self.assertNotIn('ERROR', report)


if __name__ == '__main__':
    unittest.main()
