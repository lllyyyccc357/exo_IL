# exo_IL Milestone 1

本目录独立实现双速率、就绪时间因果对齐、双先行候选、可撤销门控与独立安全层。
依赖仅 Python 标准库、NumPy、PyTorch；测试使用 unittest，无需安装本包即可执行。
本次输入的八项要求是实现依据；仓库原 README/HANDOFF 是背景说明，不含另一个独立定稿契约文件。

## 复现

从 `/home/lyc/Documents/exo_IL` 执行：

```bash
/home/lyc/miniconda3/envs/exo-control/bin/python -m unittest discover -s src/exo_il/tests -v
PYTHONPATH=src/exo_il /home/lyc/miniconda3/envs/exo-control/bin/python -m exo_il.cli --output src/exo_il/artifacts/acceptance
```

可选 `--config src/exo_il/config.default.json`。安装后入口为 `exo-il`；构建元数据在
`pyproject.toml`。运行/测试本身不要求下载依赖，也不要求 setuptools 构建。
验收输出包括每场景 `trace.jsonl`、`trace.csv`、`metrics.json`、`manifest.json`，
总报告为 `artifacts/acceptance/metrics.json`。`artifacts/unittest.log` 保存测试记录。

## 数据与时间契约

- 所有契约时间戳验证为 int64 纳秒；序列化为 JSON 整数。数据坐标必须由采集适配器统一到大腿坐标系。
  IMU 六通道依次为加速度 xyz（m/s²）、角速度 xyz（rad/s）；关节顺序始终为 `[left,right]`。
- 相位/偏移使用周期数（1 周期 = 2π rad）；力矩 N·m；变化率 N·m/s；年龄特征用秒。
- `SensorPacket` 的 `t_sample/t_ready` 必须在同一声明时钟域。`Timestamp` 禁止跨域减法。
  `ClockMapper` 用同步事件拟合 offset/drift；调用方先映射各时间戳，再构建虚拟时钟域数据包。
  拟合不提供网络延迟误差上界或硬件同步保证。
- `ReadinessLedger` 是只追加依赖 DAG：依赖必须先注册；特征就绪不得早于任一依赖。
  消费接口检查 `t_ready <= t_now`、有效性和全部递归依赖；同名重写被拒绝。
  数组/映射在数据包与快照构建时复制并设为只读，避免原始缓冲区改变历史。
- `ObservationSnapshot` 将 `controller_inputs` 和 `evaluation_labels` 分离；策略只接收前者。
  试次标签只传给评估器，故障注入的事件时间也只用于评估。
- `CandidatePlan.candidates` 为 `[lead=2, knots=4, joint=2, (w,a,d,r)=4]`。
  `control_times_ns` 是绝对时间，首点为 `t_anchor`，覆盖有效期；线性插值前先减整数原点。
  计划仅在 `[t_ready,t_expire)` 有效，`plan_id/evidence_id` 必填。相位变化的模板使用周期三次 Hermite 插值。

## 模型接口

| 模块 | 输入 / 输出 |
|---|---|
| FastGaitTCN | `[B,2,T,6]`、valid/age `[B,2,T]`；默认窗口 32。4 个 64 维残差因果卷积块，kernel=3、dilation=1/2/4/8，感受野 31。51,336 参数。`forward_sequence` 可审计各时刻；`forward` 返回末帧相位单位向量、离地概率和 5 类运动 logits |
| TinyIMUStudent | `[B,2,128,6]` + 有效 mask；共享 3 层 192 维、4 头 Transformer，patch=16。输出 `[B,2,8,192]`、`[B,2,8,128]` 与 patch_mask。935,936 参数 |
| IMUDINOTeacherAdapter | 显式提供兼容 backend 和真实权重文件；严格加载 state_dict。backend 接受 `[2B,128,6]` 与 `[2B,8]` patch_mask，输出 `[2B,8,D]`。未提供权重/后端会报错，绝无随机教师回退 |
| LightweightVisionEncoder | RGB `[B,3,H,W]` -> 两个 128 维 token；缺失图像先清零 |
| HandheldEncoder | `[enable,withdraw,age_s,valid]` -> 一个 128 维 token |
| CausalMultimodalFusion | `[B,4,19,128]`：每组 16 IMU + 2 vision + 1 handheld；2 层 128 维、4 头。组内互看，跨组只看过去；可传 `[B,4,19]` 有效 mask |
| ApplicabilityHeads | 128 维上下文 -> `p_prepare,p_applicable,candidates`；可独立使用 DualCandidateRegressionHead |
| ConditionalFlowMatchingHead | 条件 128 维、动作默认 64 维，`xs=(1-s)x0+s*x1`，目标速度 `x1-x0`，显式 Euler 步数与随机 generator |

学生的缺失样本在 patch 投影前清零，完全缺失 patch 不作注意力键；全缺失腿的哨兵只为防止
空 softmax，输出重新清零。学生在一个已经完整就绪的 128 点历史窗口内双向注意；没有声称
窗口内部每个 patch 的输出都相对其采样时刻因果。其输出只在整个窗口计算完成后发布。
融合全缺失前缀使用被清零的自注意哨兵，避免 NaN 和未来 token 泄漏。
教师接口也屏蔽缺失 patch，全缺失腿直接输出零，不调用外部注意力。

阶段损失在 `training/losses.py`：`L_fast` 为相位 cosine、离地 BCE 与运动 CE；
`L_KD` 为 cosine + feature MSE + task MSE，教师 detach；`L_fusion` 为适用性 BCE + 候选 MSE；
`L_FM` 为路径速度回归。先屏蔽缺失目标再计算，支持全缺失的可反传零损失。
力矩尺度必须为有限正数；候选的混合物理量建议传 `[1, torque_scale_nm, 1, 1]`，
避免把无量纲混合比例/相位和力矩混用同一尺度。

## 控制与故障语义

`IDLE -> PREPARE -> ACTIVE` 必须有 IMU 确认、适用性与有效候选；视觉单独只能准备。
撤销立即清空当前选择并使全部已见计划永久失效；下一快 tick 请求零力矩。
`WITHDRAW -> RECOVER -> PREPARE/ACTIVE` 需要撤销后采样的新证据及新锚点计划。
这项新鲜性检查在后续每个 tick 都执行，延迟到达的旧计划也不能替换恢复计划。
`FAULT` 锁存，显式复位后仍需重新经过恢复。

解码器实现：

```
tau_pre[j] = gate[j] * (a[j] * ((1-w[j])*flat(phi[j]+d[j])
                 + w[j]*stair(phi[j]+d[j])) + rho[j]*tanh(r[j]))
```

残差在门控括号内，有界于 `rho`。模板 C1 周期连续，提供周期边界检查。
安全层独立维护上一力矩与时间：幅值上限默认 12 N·m、变化率上限 60 N·m/s；
IMU 超过 50 ms、慢环超过 250 ms 则斜率受限退让。未来传感器时间戳不视为新鲜数据。
首次调用从零开始。急停或 NaN/Inf 硬切为零并锁存；**硬切优先于正常斜率约束**。

## 回放、指标与验收范围

默认 100 Hz 快环、10 Hz 慢环、20 ms 虚拟计算延迟。单个虚拟时钟按事件时间推进：
先发布已完成慢环工作，再采集本 tick 输入、启动新慢环工作、执行快环和安全层。
慢环输入在启动时捕获，结果只能在完成后使用；25 ms 非整 tick 延迟有专门测试。
无 wall-clock sleep、无线程竞态，输入 seed 与配置相同则 trace 完全一致。
故障注入支持 IMU 断流、慢环超时、视觉冻结/遮挡、撤销、急停、非有限力矩。

回放默认策略是显式 `SyntheticBaselinePolicy`：根据合成 SI 值 IMU 的加速度/转动特征确认，
视觉用于准备，不读场景名或评估真值；可通过 `StreamingReplayEngine(policy=...)` 替换。
`policy.fast(controller_inputs,t_now)` 返回 confirm/lead/phase；`policy.slow(...)` 返回
p_prepare/p_applicable/candidates。**默认回放未使用未训练的神经网络作控制决策**。
神经模块的联合前向/反向另有测试。未交付真实 IMUDINO 权重、已训练控制策略或人体性能结论；
模板及运动基线均为合成测试用途。

精确指标定义：

- 首步时序误差 = 第一次 ACTIVE 时间 − 标注首步时间；正值为延迟，缺失则 null 并计漏步。
- 准备提前量 = 标注首步时间 − 第一次 PREPARE/ACTIVE 时间（包含之后撤销的首次准备）。
- 非上楼误触发率 = 曾进入 ACTIVE 的非上楼试次数 / 非上楼试次数；零分母为 null。
- 撤销两段延迟 = 撤销事件→门控归零、门控归零→双侧力矩均低于 1e-6 N·m；不存在端点为 null。
- 停转期绝对力矩积分：trace 指令按 `[t_now,t_now+dt)` 零阶保持，先合并标注区间，
  再精确裁剪相交区间，计算 `sum(abs(tau))*duration_s`。这是**指令力矩**，非实测力矩。

12 场景各 3 s/300 tick，共 3,600 tick。左右先行、遮挡/冻结、手柄撤销/恢复、IMU/慢环故障
为 8 个上楼试次；急停、左右转身、路过为 4 个非上楼匹配试次。
自动验收共 78 项，检查幅值、正常斜率、计划就绪、准备请求零、误触发、首步、撤销和看门狗。
合成首步阈值：普通场景不超过一个快 tick，遮挡恢复场景不超过 700 ms；撤销总延迟不超过
200 ms。这些是本实现的可复现合成验收阈值，不是经过人体试验确定的临床指标。

当前结果：51 项 unittest 全通过；12 场景/78 项检查通过；4 个非上楼试次误触发率 0；
8 个上楼试次无漏步，首步绝对误差均值 77.5 ms（遮挡 620 ms，其余 0）；准备提前量 680 ms；
手柄撤销与撤销恢复的门控延迟 0 ms、退让归零 10 ms；停转期绝对力矩积分合计
0.0159347712 N·m·s；最大绝对力矩约 8.154411 N·m。

`SubjectSceneSplitter` 将共享受试者、场景或试次的记录并成连通分量后分配，三个维度均零交集。
若交叉数据只有一个连通分量，就无法同时保证三轴严格隔离，接口会明确报错；不会悄悄随机拆样本。
划分比例是连通分量约束下的近似目标。

完整文件清单见 `FILE_MANIFEST.txt`；模块和测试均限于本目录。未修改
`src/rokid_rpi_bt/`、`paper/`、`docs/`、`third_party/`。
