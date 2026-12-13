# Raspberry Pi 4B USB 摄像头 YOLO ONNX 基准

仅在本目录新增文件，不依赖项目 `src/`。Pi 端运行依赖只有 `numpy`、`opencv-python-headless`、`onnxruntime`，无需 Torch、Ultralytics 或桌面环境。使用 CPUExecutionProvider。

## 1. 在开发电脑导出模型

在独立 Python 环境安装导出依赖（不要在 Pi 上安装）：

```bash
python3 -m venv .venv-export
source .venv-export/bin/activate
pip install ultralytics onnx
python test/yolo/export_onnx.py --weights yolo11n.pt --imgsz 320 --output /tmp/yolo11n_320.onnx
# 也可使用 --weights yolov8n.pt
```

首次使用模型名称可能下载权重。导出为固定 batch=1、FP32、opset=12、无内置 NMS 的原始检测输出；将 ONNX 文件复制到 Pi。`--imgsz` 应为 32 的正整数倍，推理尺寸须与固定输入一致。导出步骤需要开发电脑上的 Torch/Ultralytics。

## 2. Pi 安装

建议使用 64 位 Raspberry Pi OS（`uname -m` 为 `aarch64`）和独立虚拟环境：

```bash
sudo apt update
sudo apt install -y python3-venv
python3 -m venv ~/venvs/yolo-bench
source ~/venvs/yolo-bench/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy opencv-python-headless onnxruntime
```

若提示没有匹配的 ONNX Runtime wheel，检查系统架构与 Python 版本是否受所选版本支持；32 位系统不能使用 aarch64 wheel。摄像头需支持 V4L2；若设备访问权限不足，将当前用户加入 `video` 组后重新登录。

## 3. 运行

以下命令均从仓库根目录执行：

```bash
python3 test/yolo/rpi_yolo_bench.py \
  --model /path/to/yolo11n_320.onnx --device /dev/video0 \
  --width 640 --height 480 --cam-fps 30 --imgsz 320 \
  --conf 0.25 --iou 0.45 --threads 4 --frames 60 --warmup 5 \
  --save-sample test/yolo/output/sample.jpg \
  --json test/yolo/output/metrics.json
```

`--device 0` 也可。脚本通过 V4L2 请求 MJPG、分辨率和帧率，并打印驱动返回的实际参数；摄像头不一定接受全部请求。读取失败会报错退出并释放设备。无需显示窗口。

无摄像头时，使用真实 ONNX 模型测试合成 BGR 帧：

```bash
python3 test/yolo/rpi_yolo_bench.py --model /path/to/yolo11n_320.onnx \
  --synthetic --frames 60 --warmup 5 --json test/yolo/output/synthetic.json
```

合成模式重复复制固定种子的随机图像，仍执行真实预处理、ORT 推理与后处理；不代表真实摄像头吞吐量或检测准确率。

## 输出和限制

- 支持 YOLOv8/YOLO11 检测模型原始输出 `[1, 4+C, N]` 或 `[1, N, 4+C]`：像素单位中心点 xywh + 类别概率，无 objectness。默认 C=80 并内置 COCO 标签；自定义类别模型可加 `--num-classes C`，非 80 类显示 `class_ID`。
- 不支持 YOLOv5、分割/姿态模型、带内置 NMS 的输出或 FP16 输入。预处理为 letterbox、BGR→RGB、NCHW FP32、除以 255；后处理为最高分类得分筛选、纯 NumPy 类别内 NMS、还原和裁剪坐标。
- 每阶段输出 mean/P50/P95（毫秒）：capture、preprocess、inference、postprocess。摄像头 capture 包含读取/等待/解码；合成 capture 仅为帧复制。
- sustained FPS 为测量帧数除以整个测量循环墙钟时间，包含采集、处理及统计开销。排除模型加载、摄像头初始化、预热、标注绘制和文件保存；不是单独推理 FPS，也不等于传感器到结果的延迟（驱动可能缓冲帧）。
- detected classes 是所有测量帧中的框数，排除预热，不是去重后的目标数量。JPEG 保存最后一张测量帧，包含检测框、标签和总体 FPS；没有检测结果时仍显示 FPS。
- JSON 包含配置、协商后的摄像头参数、阶段统计和总体 FPS。建议散热充分、保持供电稳定，增加 `--frames` 比较 `--threads 1/2/4`；实际性能须在 Pi 上测量。

## 单元测试

```bash
python3 -m unittest test/yolo/test_rpi_yolo_unit.py
```

测试需要 NumPy 和 OpenCV，不需要摄像头、模型文件或 ONNX Runtime。合成 CLI 测试注入模拟 session，验证预热排除、JSON 和 JPEG 输出；它不验证实际 ONNX 模型兼容性或硬件性能。
