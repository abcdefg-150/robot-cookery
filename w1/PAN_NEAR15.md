# 双 W1/G2 近锅位采集

两台黑色 W1 的底座中心相距 60 cm。相对上一锅位，锅向机器人移动 15 mm。左右臂配合将食材放入锅中，右臂在锅铲黑绿交界向铲头 2 cm 处抓取。翻炒按右侧铲背向中间、左侧铲面向中间、右侧铲背向中间执行，最后归还锅铲并让双臂回到初始姿态。

[完整流程原速视频](examples/pan_near15/full_task.mp4) · [三次翻炒近景](examples/pan_near15/three_strokes.mp4) · [逐条验收指标](examples/pan_near15/episodes.json)

## 安装

使用具备 GPU、SAPIEN 和 cuRobo 的 RoboTwin 环境，RoboTwin 基线为 `ee3d076fb61c4542e9be6c16f3af5ecd67d4a6f7`。在 robot-cookery 根目录执行：

```bash
python w1/install.py --target ~/RoboTwin --dry-run
python w1/install.py --target ~/RoboTwin
cd ~/RoboTwin
```

## 采集与验收

普通采集配置为 v32。使用新的输出目录，成功后检查原生记录、HDF5 和 π0.5 读取结果：

```bash
PYTHONPATH=. python scripts/collect_w1_real_style.py --config w1_finals_inward_v32_retained_grip --output data/w1_regular_demo --episodes 1 --max-attempts 12 --start-seed 2
PYTHONPATH=. python scripts/validate_w1_collection.py data/w1_regular_demo --pi05-read-all
```

恢复配置 v33 将起始试探抬高 5 mm，记录锅铲与食材的接触及水平位移，在确认落空后下调并重新推动：

```bash
PYTHONPATH=. python scripts/collect_w1_real_style.py --config w1_finals_inward_v33_shallow_recovery --output data/w1_recovery_demo --episodes 1 --max-attempts 12 --start-seed 9
PYTHONPATH=. python scripts/analyze_w1_recovery.py data/w1_recovery_demo
```

每次尝试在 `candidates/seed_XXXX` 下保存原始多机位 RGB-D、动作和逐步物理记录。正式示例要求青椒、土豆、茄子的峰值水平位移分别达到 5 mm，有效运动及接触各持续至少 2 s，三段动作方向正确，翻炒中记录的食材出锅次数为零，随后锅铲与双臂完成归位。判定依据见每条记录的 `scene_info.json`。转换后的数据位于输出目录的 `w1_finals_real/w1_g2/data/`，恢复示例通过 `additional_info/expert_action_valid` 标出专家纠正后缀，保留全部观测供回放。

## 验收记录

常规配置已通过 seed 2、4、5、9 四条完整示范，共 22,767 帧。完整流程视频来自 seed 9，640 × 480，30 fps，约 2 分 59 秒。三段翻炒特写来自 seed 2。v33 恢复配置正在单独验收；成功条数以验收清单为准。
