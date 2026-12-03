# 双 W1/G2 做饭数采环境

当前锅位、安装步骤、采集配置和完整演示见 [近锅位使用说明](PAN_NEAR15.md)。

## 历史 v10 翻炒恢复数采

配置 `w1_finals_recovery_v10` 已完成一条完整物理采集验收，包版本 `w1-cookery-recovery-v1`。流程为双臂食材入锅、交界点抓铲、约45°入锅、偏高起点试探、确认未接触食材、专家纠正并有效推动、锅铲及双臂归位。

恢复模式单独启用，普通示范继续使用 `w1_finals_generalized_v9`。本批只验收 seed 2、锅柄朝前的偏高起点案例。

## 本批结果

| 核对项 | 实测 |
|---|---:|
| 完整录制 / 专家训练后缀 | 3614 / 1115 帧 |
| 排除的前缀 | 2499 帧 |
| 探测时食材力接触 | 0.000 秒 |
| 探测时食材水平移动 | 0.000 mm |
| 偏高起点至最后修正的铲面高度差 | 54.65 mm |
| 纠正后食材水平移动 | 9.92 mm |
| 有效翻炒运动 | 3.600 秒 |
| 翻炒实际俯角中位数 | 42.79° |

每次下降修正指令为 **5mm**；本条进行了 3 次，铲面中心实测分别下降 **2.22、3.00、2.21 mm**。

物理任务、运动质量、原生索引、ZIP CRC、三路全部RGB-D、30Hz/14D HDF5、实际π0.5专家后缀读取及在线动作接口检查通过。58项W1检查与10项π0.5转换检查通过。

[恢复过程原速](examples/seed_0002_handle_front_recovery_1x.mp4) · [锅铲抓取至归位原速](examples/seed_0002_handle_front_tool_1x.mp4) · [完整流程4倍速](examples/seed_0002_handle_front_complete_4x.mp4) · [分镜](examples/storyboard.jpg)

## 安装与使用

在robot-cookery根目录运行，复用已配置的RoboTwin/SAPIEN/cuRobo环境：

```bash
python w1/install.py --target ~/RoboTwin --dry-run
python w1/install.py --target ~/RoboTwin
```

在RoboTwin根目录采集，GPU程序串行运行，使用新输出目录：

```bash
python scripts/collect_w1_real_style.py --config w1_finals_recovery_v10 --output data/w1_recovery_new --episodes 1 --start-seed 2 --max-attempts 1
python scripts/validate_w1_collection.py data/w1_recovery_new --check-source --pi05-read-all
python scripts/analyze_w1_recovery.py data/w1_recovery_new
python scripts/preview_w1_collection.py data/w1_recovery_new
```

完整说明见 [RECOVERY_DATA.md](RECOVERY_DATA.md)，包括偏差生成、实际推空判断、有限深度纠正、动作监督过滤及实机对应。原始记录保留全过程；π0.5读取时自动取连续的专家纠正后缀，使用与握住锅铲起点匹配的翻炒及归位指令，避免把人为推空作为动作目标。恢复后缀需要与普通完整任务示范一起使用。

本机本批HDF5：`~/RoboTwin/data/w1_recovery_v10_01/w1_finals_real/w1_g2/data/`。严格复核本批来源使用 `/tmp/w1_v10_install_01/scripts/validate_w1_collection.py` 并传入集合绝对路径；主工作区的其他任务注册表整文件不同，W1条目相同。原始录制与训练HDF5不进入Git。

## 兼容与范围

底座底面与桌面齐平于0.740m，双底座中心间距0.60m；本次沿用黑色W1/G2、26cm锅与背朝上初始锅铲。在线接口仍为30Hz、14D关节及夹爪总开度，夹爪单位m；离线HDF5夹爪归一化。其他接口与原有正常示范见 [v9说明](BASELINE_V9.md)。

普通v9完整数据保留在 `~/RoboTwin/data/w1_generalized_v9_06/`。v9精确覆盖包对应提交 `a2661e9`，v8/v7历史记录继续归档。实机数据分析和训练准备见 [REAL_DATA_AND_TRAINING.md](REAL_DATA_AND_TRAINING.md)。

本次没有启动策略训练或验证模型已学会恢复。仿真接触与物体真值用于专家及验收，未作为策略输入；实机视觉判断、记忆和其他恢复偏差仍需后续实现与验证。完整机器可读结果见 [acceptance_report.json](validation/acceptance_report.json)。
