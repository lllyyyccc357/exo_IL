#!/usr/bin/env python3
"""Export on a development machine; ultralytics is not a Pi dependency."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default='yolo11n.pt', help='yolo11n.pt or yolov8n.pt')
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.imgsz <= 0 or args.imgsz % 32:
        parser.error('--imgsz must be a positive multiple of 32')
    from ultralytics import YOLO
    exported = Path(YOLO(args.weights).export(format='onnx', imgsz=args.imgsz,
                    batch=1, dynamic=False, half=False, simplify=False,
                    nms=False, opset=12, device='cpu'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != args.output.resolve():
        shutil.copy2(exported, args.output)
    print(f'Exported float32 raw detection ONNX: {args.output.resolve()}')


if __name__ == '__main__':
    main()
