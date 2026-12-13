# 树莓派 4B 手柄测试与数据记录

适用 Ubuntu Server 24.04 arm64 / Python 3.10+；在仓库根目录执行。
脚本只读 Linux joystick，不需要 pygame、ROS 2，也不会发布电机命令。
笔记本可先跑 `mock`。输出默认位于本目录 `output/`，mock 和实测文件分开。

## 1. 插上 USB / 2.4G 接收器并打开手柄

```bash
python3 test/gamepad/rpi_gamepad_test.py discover
ls -l /dev/input/js* /dev/input/by-id/
```

报告含 USB 清单、设备名、权限、当前进程组、input 组成员状态和 ros-jazzy-joy 安装状态。
没有 js0：检查手柄电池、接收器配对/工作模式和 USB 接触；执行 `lsusb`、`dmesg | tail -50`。
用户可按需执行下列命令（诊断脚本不会自动执行）：

```bash
sudo apt-get install joystick usbutils ros-jazzy-joy
sudo modprobe joydev
sudo usermod -aG input "$USER"
# 退出 SSH 后重新登录，使 input 组生效。
jstest /dev/input/js0
```

不要用 chmod 777。发现多个 js 设备时，结合 by-id 链接与设备名选择目标。

## 2. 15 秒原始输入检查

```bash
python3 test/gamepad/rpi_gamepad_test.py probe --device /dev/input/js0 \
  --duration-s 15 --out test/gamepad/output/gamepad_report.json \
  --csv test/gamepad/output/gamepad_events.csv
```

按顺序完成：

1. 保持两摇杆居中，按下按钮 0，保持约一秒，再松开。
2. 按下并松开按钮 1，再按下并松开按钮 2。
3. 左右摇杆分别前后推到底，再全部松回中位。
4. 等待结束，检查 `mapping_exercised` 和 `sticks_exercised` 都为 true。

默认映射：exo_il 按钮 0=request、1=revoke、2=estop；exo_hardware 左 Y=1、右 Y=4、deadzone=0.10。
死区内输出为零，死区外保持原归一化幅度；控制器默认正 Y 对应负力矩，本工具不输出力矩。
硬件驱动的按钮 0/1 同时用于增减力矩上限，不能只凭本报告认定控制链映射安全。
按物理标签逐项确认索引，本工具只能验证指定索引被操作过；不会猜测 A/B/X 标签。
其他布局用 `--left-y N --right-y N` 明确指定，并同步核对控制节点参数。

JSON 包含按下/松开边沿、最终轴状态、每轴移动与中位覆盖、主机接收事件间隔、断连原因；
CSV 保存原始设备毫秒计数及主机单调时间。初始化事件只设初始状态，不产生请求边沿；
保持按键不重复产生 press。USB 无事件时不等于失联：本测试只确认 EOF/内核错误的断连，
不能检测“接收器仍插着但无线手柄关闭”的所有情况。事件间隔不是 ROS 或控制回路延迟。

单独做断连试验：把时长设为 30 秒，操作后拔掉 USB 接收器；检查 `disconnected=true`。
断连试验退出码非零属预期。普通 probe 若错误、按钮/摇杆覆盖不完整也会返回 1，报告仍落盘。

## 3. ROS 2 Jazzy joy_node 交叉检查

```bash
source /opt/ros/jazzy/setup.bash
ros2 run joy joy_enumerate_devices
ros2 run joy joy_node --ros-args -p device_id:=0 -p deadzone:=0.10
# 第二个终端（也先 source ROS 环境）：
ros2 topic echo /joy
ros2 topic hz /joy
```

按同样顺序操作，逐项核对 `/joy` 的 axes/buttons，再启动采集程序。
ROS joy_node 使用 SDL；设备顺序和轴方向可能与原始 js0 不同。
不要把 `/dev/input/js0` 当作 joy_node 的 `device_id` 参数值。
game_controller_node 的标准布局右 Y 索引为 3，不能直接套用硬件默认索引 4；
索引及两个节点的区别见 [ROS joystick_drivers 官方说明](https://github.com/ros-drivers/joystick_drivers/blob/ros2/joy/README.md)。

## 4. 笔记本离线复验 / Pi 4B 安装预览

```bash
python3 test/gamepad/rpi_gamepad_test.py mock --csv test/gamepad/output/gamepad_mock_events.csv
python3 -m unittest discover -s test/gamepad -v
bash src/exo_il/scripts/setup_rpi4b_ubuntu24_ros2.sh --dry-run
bash src/exo_il/scripts/configure_rpi4b_rt_isolation.sh --dry-run
```

mock 覆盖初始化、press/hold/release、request/revoke/estop、两摇杆移动/回中和 ENODEV。
mock 报告明确 `mock=true`，不能代替真实 Pi 4B 验收。安装和 RT 脚本默认只预览，
只有明确 `--apply` 才改变系统；采集 venv 默认 `~/.venvs/exo-capture`。
