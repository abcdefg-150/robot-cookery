原始 v9 精确覆盖包对应提交 a2661e9129c086bc3095247f65fbb66231563cbd。以下为归档说明。

# W1 v9：加深翻炒与真实推动

当前已验收配置为 `w1_finals_generalized_v9`，包版本 `w1-cookery-deeper-stir-v5`。两台黑色 W1/G2 的底座底面与桌面齐平，世界高度均为 **0.740 m**，底座本身高约 **8.04 cm**，两底座中心间距 **0.60 m**。本次调整锅铲的入锅姿态和接触后的运动策略。几何核对见 [geometry_audit.json](validation/baseline_v9/geometry_audit.json)。

## 本次修正

按用户确认，翻炒时铲头相对桌面向下约 **45°**（`stir_blade_down_deg: 45.0`），目标入锅俯仰固定为45°，接触后的反馈修正保持在附近。通过腕部姿态让铲头深入、手柄抬起，减少在锅沿处的干涉；实际机械臂、夹爪和锅柄的连续路径仍需通过检查。独立数据验收核对实际翻炒铲头俯角中位数在 45° ±5° 内。

旧版在第一次碰到食材后即停止下降，容易擦过上表面。新版通过约45°俯角使铲刃深入食材侧面；接触后根据实际工具位姿确认俯角，并限制往返推动时的高度上漂。整把锅铲、夹爪、锅沿与锅柄的完整路径均通过检查才执行。刀刃深度对照采用最低铲刃高度，避免把不同俯仰角下的铲面中心高度混为入锅深度。

实际测试发现，接触后继续强行竖直下压容易被刚性食材顶回并使铲头上翘，因此最终策略采用姿态和高度保持，通过真实接触、食材水平位移和持续往返运动验收。未通过的早期下压试验不进入训练集，见 [开发记录](validation/baseline_v9/depth_development_history.json)。

`stir_min_food_displacement_m` 提高到 **0.010 m**；继续要求真实工具食材接触、至少 2 秒有效锅内往返运动和可见食材运动。独立原生记录分析另外核对推动阶段的食材水平位移，避免仅由竖直落位产生位移。所有食材完整入锅、锅铲归位、双臂归位、碰撞、转角和在线指令限幅的检查继续执行。

抓取在原交界点附近保留竖直接近，仅小幅调整夹爪绕接近轴的角度。入锅先将平铲带到开口上方，再围绕铲面接触位置用多个连续姿态段逐步朝下倾斜，避免长铲在直线法兰插值中扫到锅沿。

## 实际结果

最终采集 1 条完整示范、共 3,219 帧，本批只验收 seed 2 的锅柄朝前白板背景布局。新版45°策略的其他布局尚未完成验收，旧版多布局记录单独归档。47 项 W1 检查与 7 项 π0.5 转换检查通过。原生索引、三路全部 RGB-D 媒体、ZIP CRC、30 Hz/14D HDF5、逐帧语言及实际 π0.5 全帧读取通过。

| 种子 / 布局 | 实际俯角中位数 | 翻炒铲刃中位高度降低 | 推动期间食材水平位移 |
|---|---:|---:|---:|
| 2 / handle_front | 43.06° | 30.63 mm | 12.28 mm |

每条的接触时长、有效运动、食材位移和完整任务结果见 [验收报告](validation/baseline_v9/REPORT.md)、[深度独立核对](validation/baseline_v9/stir_depth_validation.json) 与 [分镜](examples/baseline_v9/storyboard.jpg)。指定布局的小样本验收不代表所有随机种子的成功率。

- handle_front：[完整流程 4 倍速](examples/baseline_v9/seed_0002_handle_front_complete_4x.mp4)、[锅铲动作原速](examples/baseline_v9/seed_0002_handle_front_tool_1x.mp4)。

## 安装与采集

复用已有的 RoboTwin / SAPIEN / cuRobo Python 环境、NVIDIA GPU、ffmpeg 与 ffprobe。依赖版本和覆盖包基线见 [tested_dependencies.json](tested_dependencies.json) 与 [manifest.json](manifest.json)。在 robot-cookery 仓库根目录安装：

```bash
python w1/install.py --target ~/RoboTwin --dry-run
python w1/install.py --target ~/RoboTwin
```

以下命令在安装后的 RoboTwin 根目录运行，GPU 程序串行执行；输出目录必须使用新名称。

```bash
# 复现当前已验收的一条示范
python scripts/collect_w1_real_style.py --config w1_finals_generalized_v9 \
  --output data/w1_deeper_001 --episodes 1 --start-seed 2 --max-attempts 1

python scripts/validate_w1_collection.py data/w1_deeper_001 \
  --min-layouts 1 --check-source --pi05-read-all
python scripts/preview_w1_collection.py data/w1_deeper_001
python scripts/analyze_w1_stir_depth.py data/w1_deeper_001 \
  --output data/w1_deeper_001/stir_depth_validation.json
```

本机当前训练 HDF5 在 `~/RoboTwin/data/w1_generalized_v9_06/w1_finals_real/w1_g2/data/`；同批原生 ZIP、provenance 和候选记录位于上层集合目录。严格复核本批源文件时使用 `/tmp/w1_v9_final_install/scripts/validate_w1_collection.py` 并传入集合绝对路径。主工作区保留其他任务注册表条目，整文件哈希与独立安装中的注册表不同；W1 对应条目相同。

## 接口与兼容

在线动作是 `[左 q1..q6, 左夹爪总开度, 右 q1..q6, 右夹爪总开度]`。关节为 rad，夹爪为米，范围 `[0,0.072]`；30 Hz 指令相对实际关节反馈限幅 ±0.05 rad，双臂校验后才执行。离线 HDF5 的夹爪为归一化值，转换器负责适配。API 显式使用 `W1Simulation("w1_finals_generalized_v9")`。在线接口复核：

```bash
python scripts/check_w1_online_contract.py --config w1_finals_generalized_v9 \
  --output data/w1_v9_api_001.json
```

继续保留已有评测 worker、`step(..., observe=False)`、v7_diverse 相机与场景随机化、实际分工对应的逐帧阶段语言。v9 使用 `generalized_scene_variation` 配置；v7_diverse 使用 `scene_variation`。其他配置保留原有翻炒策略。旧 v8 的精确复现及接口说明见 [BASELINE_V8.md](BASELINE_V8.md)，原始覆盖包对应提交 `08afb94`；v7 历史见 [BASELINE_V7.md](BASELINE_V7.md)。旧报告与视频分别归档，不能用它们代表 v9。

## 范围与训练准备

本次不修改机器人安装高度。锅固定；锅口内外径定义、腕相机外参和接触参数仍有近似。新版45°策略仅验收锅柄朝前的单条完整示范；食材交换及参考黑背景等其他布局尚未完成新版物理验收。随机光照、背景、布局和实机动作时序建议见 [REAL_DATA_AND_TRAINING.md](REAL_DATA_AND_TRAINING.md)。原始实机数据和训练 HDF5 不进入 Git；本次不启动模型训练。
