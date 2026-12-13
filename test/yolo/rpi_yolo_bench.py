#!/usr/bin/env python3
"""CPU-only YOLOv8/YOLO11 raw ONNX camera benchmark (no torch)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

COCO_NAMES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
)


def letterbox(frame, size=320):
    """Return padded BGR image, resize ratio, and exact (left, top) padding."""
    h, w = frame.shape[:2]
    ratio = min(size / w, size / h)
    nw, nh = round(w * ratio), round(h * ratio)
    left, top = (size - nw) // 2, (size - nh) // 2
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, size - nh - top,
                                left, size - nw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, ratio, (left, top)


def preprocess(frame, size):
    padded, ratio, pad = letterbox(frame, size)
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None],
                                  dtype=np.float32) / 255.0
    return tensor, ratio, pad


def nms(boxes, scores, iou_threshold=0.45):
    """Greedy single-class NMS; boxes are xyxy. Returns original indices."""
    order = np.argsort(-scores, kind='stable')
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        wh = np.maximum(np.minimum(boxes[i, 2:], boxes[rest, 2:]) -
                        np.maximum(boxes[i, :2], boxes[rest, :2]), 0)
        intersection = wh[:, 0] * wh[:, 1]
        union = area[i] + area[rest] - intersection
        iou = intersection / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def decode_output(output, conf=0.25, iou=0.45, num_classes=80):
    """Decode raw pixel xywh + class probabilities, with no objectness column.

    num_classes defines the channel axis even for very small candidate counts.
    Returns Nx6 [x1, y1, x2, y2, score, class_id], class-aware NMS applied.
    """
    pred = np.asarray(output)
    channels = 4 + num_classes
    if pred.ndim != 3 or pred.shape[0] != 1:
        raise ValueError('Expected raw YOLO output [1, 4+C, N] or [1, N, 4+C]')
    pred = pred[0]
    if pred.shape[0] == channels:
        pred = pred.T
    elif pred.shape[1] != channels:
        raise ValueError(f'Expected {channels} channels (COCO by default), got {output.shape}; '
                         'export raw detection output with nms=False')
    scores = pred[:, 4:].max(axis=1)
    classes = pred[:, 4:].argmax(axis=1)
    valid = (scores >= conf) & np.isfinite(pred).all(axis=1) & (pred[:, 2:4] > 0).all(axis=1)
    pred, scores, classes = pred[valid], scores[valid], classes[valid]
    boxes = np.concatenate((pred[:, :2] - pred[:, 2:4] / 2,
                            pred[:, :2] + pred[:, 2:4] / 2), axis=1)
    keep = []
    for cls in np.unique(classes):
        indices = np.flatnonzero(classes == cls)
        keep.extend(indices[nms(boxes[indices], scores[indices], iou)])
    keep = np.asarray(keep, dtype=np.int64)
    keep = keep[np.argsort(-scores[keep], kind='stable')]
    return np.column_stack((boxes[keep], scores[keep], classes[keep])).astype(np.float32)


def rescale_boxes(boxes, ratio, pad, original_shape):
    """Copy xyxy boxes from letterbox coordinates into the original image."""
    result = np.asarray(boxes, dtype=np.float32).copy()
    result[:, [0, 2]] = (result[:, [0, 2]] - pad[0]) / ratio
    result[:, [1, 3]] = (result[:, [1, 3]] - pad[1]) / ratio
    result[:, [0, 2]] = result[:, [0, 2]].clip(0, original_shape[1])
    result[:, [1, 3]] = result[:, [1, 3]].clip(0, original_shape[0])
    return result


def class_name(cls):
    return COCO_NAMES[cls] if cls < len(COCO_NAMES) else f'class_{cls}'


def create_session(model, threads):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError('Install onnxruntime on the Pi: pip install onnxruntime') from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=options,
                               providers=['CPUExecutionProvider'])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--device', default='/dev/video0')
    for flag, default in [('width', 640), ('height', 480), ('cam-fps', 30),
                          ('imgsz', 320), ('threads', 4), ('frames', 60), ('warmup', 5)]:
        p.add_argument('--' + flag, type=int, default=default)
    p.add_argument('--num-classes', type=int, default=80, help='class count for custom raw detection models')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--save-sample', type=Path)
    p.add_argument('--json', type=Path)
    p.add_argument('--synthetic', action='store_true')
    return p


def main(argv=None, session_factory=None):
    p = parser()
    args = p.parse_args(argv)
    if any(getattr(args, k) <= 0 for k in ('width', 'height', 'cam_fps', 'imgsz', 'threads', 'frames', 'num_classes')):
        p.error('dimensions, FPS, threads and frames must be positive')
    if args.warmup < 0 or not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        p.error('warmup must be nonnegative; conf and iou must be in [0, 1]')
    session = (session_factory or create_session)(args.model, args.threads)
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
        raise ValueError('Model must have one float32 NCHW input')
    inp = inputs[0]
    expected = (1, 3, args.imgsz, args.imgsz)
    if len(inp.shape) != 4 or any(isinstance(s, int) and s != e for s, e in zip(inp.shape, expected)):
        raise ValueError(f'Model input {inp.shape} does not match {expected}; adjust --imgsz or re-export')
    label = class_name if args.num_classes == 80 else lambda cls: f'class_{cls}'
    cap = None
    camera = None
    timings = {key: [] for key in ('capture', 'preprocess', 'inference', 'postprocess')}
    detected = Counter()
    try:
        if not args.synthetic:
            device = int(args.device) if args.device.isdecimal() else args.device
            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError(f'Cannot open V4L2 camera {args.device}')
            for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                                (cv2.CAP_PROP_FRAME_WIDTH, args.width),
                                (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
                                (cv2.CAP_PROP_FPS, args.cam_fps)]:
                if not cap.set(prop, value):
                    print(f'Warning: camera rejected property {prop}={value}', file=sys.stderr)
            camera = dict(width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                          height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                          fps=cap.get(cv2.CAP_PROP_FPS),
                          fourcc=int(cap.get(cv2.CAP_PROP_FOURCC)))
            print('Camera negotiated:', camera)
        else:
            rng = np.random.default_rng(0)
            synthetic = rng.integers(0, 256, (args.height, args.width, 3), dtype=np.uint8)
        for index in range(args.warmup + args.frames):
            if index == args.warmup:
                start = time.perf_counter()
            t0 = time.perf_counter()
            if cap is None:
                frame = synthetic.copy()
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f'Camera read failed at frame {index}')
            t1 = time.perf_counter()
            tensor, ratio, pad = preprocess(frame, args.imgsz)
            t2 = time.perf_counter()
            outputs = session.run(None, {inp.name: tensor})
            t3 = time.perf_counter()
            if len(outputs) != 1:
                raise ValueError('Expected a single raw detection output; use a detection model with nms=False')
            detections = decode_output(outputs[0], args.conf, args.iou, args.num_classes)
            detections[:, :4] = rescale_boxes(detections[:, :4], ratio, pad, frame.shape)
            t4 = time.perf_counter()
            if index >= args.warmup:
                for key, value in zip(timings, (t1-t0, t2-t1, t3-t2, t4-t3)):
                    timings[key].append(value * 1000)
                detected.update(label(int(cls)) for cls in detections[:, 5])
        elapsed = time.perf_counter() - start
    finally:
        if cap is not None:
            cap.release()
    stats = {key: {'mean': float(np.mean(values)), 'p50': float(np.percentile(values, 50)),
                   'p95': float(np.percentile(values, 95))} for key, values in timings.items()}
    report = dict(model=str(args.model), synthetic=args.synthetic, frames=args.frames,
                  warmup=args.warmup, threads=args.threads, imgsz=args.imgsz,
                  conf=args.conf, iou=args.iou, num_classes=args.num_classes, camera=camera, timings_ms=stats,
                  elapsed_seconds=elapsed, sustained_fps=args.frames / elapsed,
                  detected_classes=dict(sorted(detected.items())))
    for stage, values in stats.items():
        print(f'{stage:12s} mean={values["mean"]:.3f} ms  P50={values["p50"]:.3f} ms  P95={values["p95"]:.3f} ms')
    print(f'End-to-end sustained FPS: {report["sustained_fps"]:.2f} ({args.frames} frames, warmup excluded)')
    print('Detected classes (box counts across measured frames):', report['detected_classes'] or 'none')
    if args.save_sample:
        sample = frame.copy()
        for x1, y1, x2, y2, score, cls in detections:
            cv2.rectangle(sample, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(sample, f'{label(int(cls))} {score:.2f}',
                        (int(x1), max(15, int(y1)-5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(sample, f'FPS: {report["sustained_fps"]:.2f}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        args.save_sample.parent.mkdir(parents=True, exist_ok=True)
        ok, jpeg = cv2.imencode('.jpg', sample)
        if not ok:
            raise RuntimeError('Could not encode sample JPEG')
        args.save_sample.write_bytes(jpeg.tobytes())
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f'Error: {exc}')
