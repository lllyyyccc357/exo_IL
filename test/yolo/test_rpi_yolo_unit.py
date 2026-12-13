import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from test.yolo import rpi_yolo_bench as bench


def predictions():
    result = np.zeros((1, 84, 3), dtype=np.float32)
    result[0, :4, :] = np.array([[160, 161, 160], [160, 161, 160],
                                 [80, 80, 80], [80, 80, 80]])
    result[0, 4, :2] = [0.9, 0.8]
    result[0, 6, 2] = 0.7
    return result


class MockSession:
    def get_inputs(self):
        return [SimpleNamespace(name='images', type='tensor(float)', shape=[1, 3, 320, 320])]

    def run(self, output_names, feed):
        tensor = feed['images']
        assert tensor.shape == (1, 3, 320, 320)
        assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
        assert 0 <= tensor.min() <= tensor.max() <= 1
        return [predictions()]


class YoloTests(unittest.TestCase):
    def test_letterbox_and_rgb_tensor(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:] = [10, 20, 30]
        image, ratio, pad = bench.letterbox(frame)
        self.assertEqual(image.shape, (320, 320, 3))
        self.assertEqual(ratio, 0.5)
        self.assertEqual(pad, (0, 40))
        np.testing.assert_array_equal(image[0, 0], [114]*3)
        tensor, _, _ = bench.preprocess(frame, 320)
        np.testing.assert_allclose(tensor[0, :, 100, 100], np.array([30, 20, 10])/255)
        odd, _, odd_pad = bench.letterbox(np.zeros((101, 200, 3), np.uint8))
        self.assertEqual(odd.shape, (320, 320, 3))
        self.assertEqual(odd_pad, (0, 79))

    def test_yolov8_yolo11_both_layouts(self):
        expected = np.array([[120, 120, 200, 200, .9, 0],
                             [120, 120, 200, 200, .7, 2]], np.float32)
        for raw in (predictions(), predictions().transpose(0, 2, 1)):
            np.testing.assert_allclose(bench.decode_output(raw), expected)
        self.assertEqual(len(bench.COCO_NAMES), 80)

    def test_empty_invalid_and_custom_class_output(self):
        self.assertEqual(bench.decode_output(np.zeros((1, 84, 0))).shape, (0, 6))
        self.assertEqual(bench.decode_output(predictions(), conf=.99).shape, (0, 6))
        with self.assertRaises(ValueError):
            bench.decode_output(np.zeros((1, 3, 6)))
        custom = np.array([[[10, 10, 4, 4, .8, .1]]], np.float32)
        self.assertEqual(bench.decode_output(custom, num_classes=2).shape, (1, 6))
        invalid = predictions()
        invalid[0, 0, :] = np.nan
        self.assertEqual(bench.decode_output(invalid).shape, (0, 6))

    def test_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
        np.testing.assert_array_equal(bench.nms(boxes, np.array([.8, .9, .7])), [1, 2])
        self.assertEqual(bench.nms(np.empty((0, 4)), np.empty(0)).size, 0)

    def test_box_rescaling_and_clipping(self):
        boxes = np.array([[10, 50, 100, 200], [-5, 0, 400, 400]], np.float32)
        original = boxes.copy()
        result = bench.rescale_boxes(boxes, .5, (0, 40), (480, 640))
        np.testing.assert_array_equal(result, [[20, 20, 200, 320], [0, 0, 640, 480]])
        np.testing.assert_array_equal(boxes, original)

    def test_synthetic_cli_dry_run(self):
        # Injection deliberately works regardless of whether ORT is installed.
        with tempfile.TemporaryDirectory() as tmp:
            report_path, sample_path = Path(tmp)/'metrics.json', Path(tmp)/'sample.jpg'
            session = MockSession()
            with patch.object(session, 'run', wraps=session.run) as run, \
                    patch.object(cv2, 'VideoCapture', side_effect=AssertionError('Camera used')), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                report = bench.main(['--model', 'mock.onnx', '--synthetic', '--frames', '3',
                                     '--warmup', '2', '--json', str(report_path),
                                     '--save-sample', str(sample_path)],
                                    session_factory=lambda model, threads: session)
            self.assertEqual(run.call_count, 5)
            self.assertEqual(report['frames'], 3)
            self.assertEqual(report['detected_classes'], {'car': 3, 'person': 3})
            self.assertGreater(report['sustained_fps'], 0)
            self.assertEqual(json.loads(report_path.read_text()), report)
            self.assertEqual(cv2.imread(str(sample_path)).shape, (480, 640, 3))
            self.assertTrue(sample_path.read_bytes().startswith(b'\xff\xd8'))
            for stage in ('capture', 'preprocess', 'inference', 'postprocess'):
                self.assertGreaterEqual(report['timings_ms'][stage]['mean'], 0)
            self.assertIn('P95=', stdout.getvalue())


if __name__ == '__main__':
    unittest.main()
