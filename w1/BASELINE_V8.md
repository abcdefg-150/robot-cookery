# v8 历史基线

对应 final_env 提交 08afb94b533e6e46b61f22a4299de37efee084b8；精确复现旧覆盖包请使用该提交。以下报告与视频仅代表旧版 v8。

# 双 W1/G2 做饭仿真与数据采集（v8）

当前已验收配置为 `w1_finals_generalized_v8`，包版本 `w1-cookery-generalized-v4`。最终合并代码已独立采集 3 类布局、3 条完整示范，共 9,231 帧；物理任务、运动质量、原生记录、HDF5、实际 π0.5 全帧读取及在线接口检查通过。详见 [验收报告](validation/baseline_v8/REPORT.md) 和 [示例分镜](examples/baseline_v8/storyboard.jpg)。原始记录与训练 HDF5 独立保存，不进入 Git。v7 的数据与原始覆盖包保持不变，历史报告单独归档，见 [BASELINE_V7.md](BASELINE_V7.md)。

v8 根据用户的 `数据3.zip` 增加白/灰背板、光照变化、锅柄前后朝向、食材左右交换及按可达性选择机械臂。场景参数与实际分工会写入原生记录。实机数据发现、动作时序问题和 π0.5 训练建议见 [REAL_DATA_AND_TRAINING.md](REAL_DATA_AND_TRAINING.md)。

锅铲夹取点按用户实机反馈移到黑绿手柄交界处，局部坐标为 `[0.048, 0, -0.004]` m，沿工具 x 轴比旧点向铲头前移 28 mm。参数在 `assets/objects/w1_real_image_v1/spatula_metadata_junction_v8.json`，可查看 [抓取点示意图](examples/baseline_v9/junction_grasp.png)。实际 TCP 高度还经过接触与安全高度搜索，最终夹取位置见采集质量报告。前向锅柄场景采用 10 cm 的接近/抬起高度，保留实际抬起超过 7 cm、真实夹持及完整碰撞检查。

锅柄使用从提供模型提取的实体碰撞体。工具碰撞预检覆盖实际碰撞分块的表面，而不只检查网格顶点。锅柄朝前时优先验证抬高约 35 mm、逐步转向的弧形入锅路径；以完整控制采样的网格扫掠检查为准。翻炒仍需实际接触、可见食材位移和至少 2 秒有效往返运动；静止等待不计时。食材放置不指定 yaw，下降遇到关节限位时才小幅调整。

主配置额外位置/yaw 抖动为零，父场景仍有约 ±4 mm 的种子位置差异。光照为 `0.45 × U(0.90,1.10)`，颜色通道增益 `U(0.97,1.03)`，每个 episode 固定。范围是图像匹配后的工程起点，尚未通过训练对照实验验证。布局模板不是标定后的实机物体位姿回放。

以下命令在安装后的 RoboTwin 根目录执行，GPU 程序串行运行，输出目录使用新名称。入口保留兼容默认值（采集器为远端的 v7_diverse，API 为 v7）；使用 v8 时始终显式指定配置。

```bash
python scripts/preview_w1_current.py --config w1_finals_generalized_v8 --seed 1 \
  --output data/w1_preview_001

# 一条完整物理示范
python scripts/collect_w1_real_style.py --config w1_finals_generalized_v8 \
  --output data/w1_generalized_001 --episodes 1 --start-seed 1 --max-attempts 5

# 三类布局的独立示范；为尚未覆盖的布局保留成功名额
python scripts/collect_w1_real_style.py --config w1_finals_generalized_v8 \
  --output data/w1_generalized_002 --episodes 3 --distinct-layouts 3 \
  --required-profiles reference_dark peppers_exchanged handle_front --start-seed 1 --max-attempts 20

# 原生索引、媒体/时钟、ZIP CRC、HDF5 和实际 π0.5 全帧读取
python scripts/validate_w1_collection.py data/w1_generalized_002 \
  --min-layouts 3 --check-source --pi05-read-all

# 从 accepted 原生记录生成示例视频，无需重新运行专家
python scripts/preview_w1_collection.py data/w1_generalized_002
```

仅使用 `collection_summary.json` 的 accepted 列表。失败候选不转换到训练目录。源文件和资产 SHA256 写入 `provenance.json`；`--check-source` 应在相同版本的安装目录运行。三路 RGB-D、250 Hz 原生记录和 30 Hz/14D HDF5 的格式及在线米制夹爪约定沿用 [基线接口](BASELINE_V7.md)。

候选布局 `potato_eggplant_exchanged` 和 `right_three` 需要另行完成物理验收。模型训练尚未启动。

## 任务与接口

两条黑色 W1 + G2，底座中心间距 0.60 m，桌高 0.74 m。锅、锅铲、青椒、茄子使用用户资产，土豆来自 RoboTwin。两颗青椒、土豆与茄子全部入锅；锅铲初始背面朝上。按食材实际位置及整条路径可达性分工，两臂并行抓取和搬运，进入共享锅区时交错释放。小青椒按当前碰撞体几何中心修正抓取落点；抬升前确认双指接触，先竖直离桌 40 mm，再向外搬运。左臂放置前瞻与实际下降使用相同的小幅姿态候选，避免预检与执行不一致。

翻炒使用约 25 mm 的短行程推动。入锅后根据实际接触或不超过 3 mm 的食物近邻选择接触起点；近邻本身不计入成功接触。若一轮往返后食材位移仍不足 5 mm，则尝试一次经过完整路径检查、约 1.7–3.4° 的接触调整，避免反复浅推。某个方向不可达时可反向开始往复，实际接触、换向和位移仍由独立判定器测量。工具动作同样使用 C2 轨迹与 8 rad/s³ 的关节 jerk 限制。归位候选先检查整把锅铲的 XY 包络及 5 mm 边距，再做可达性和完整路径检查。

空手回位会比较直达关节路径和向外侧经过一个中间点的路径，仍检查全部控制点、转角绕圈和双臂净间隙；联合检查不通过时，在实际动作开始前退回原路径。锅柄朝前的完整示范已验证此回位路径；它仍接受与其他路径相同的全程检查。

在线接口的动作顺序为 `[左 q1..q6, 左总开度, 右 q1..q6, 右总开度]`：关节为弧度，夹爪总开度为米，范围 `[0,0.072]`。每个 30 Hz 在线动作的关节目标限制为相对实际反馈 ±0.05 rad；两臂全部校验通过后才下发。离线 HDF5 的夹爪归一化与在线米制接口不同，转换器及 Pi0.5 桥接器负责适配，详见基线接口说明。

## 安装与当前验收范围

复用已配置好的 RoboTwin / SAPIEN / cuRobo 环境，需要 NVIDIA GPU、`ffmpeg`、`ffprobe`。已测试依赖见 [tested_dependencies.json](tested_dependencies.json)，基线提交见 [manifest.json](manifest.json)。激活对应的 Python 环境后，在 `robot-cookery` 根目录执行：

```bash
python w1/install.py --target ~/RoboTwin --dry-run
python w1/install.py --target ~/RoboTwin
```

覆盖包的基线提交与文件哈希见 `manifest.json`。安装器保护其他任务条目、备份被替换文件并记录安装状态，相同版本重复安装应为零变更。

全新安装通过 43 项 W1 检查及 7 项 π0.5 转换检查；重复安装为零变更，78 个采集输入与冻结环境哈希一致。最终数据的全部媒体解码、全部索引偏移、ZIP CRC、逐帧语言标注、HDF5、π0.5 全帧读取和示例视频均通过。本批指定种子及布局的结果不能当作所有随机场景的统计成功率；较早开发候选曾被严重接触检查拒绝，阈值没有放宽，见 [开发记录](validation/baseline_v8/development_history.json)。两个实验布局仍待物理验收，模型训练与策略实机评测尚未启动。

锅口内外径定义、食材尺寸、腕相机外参和动力学仍含近似值；锅为固定物体。现有视觉随机化只是实机图像匹配后的工程起点，不能代替实机标定和泛化训练对照实验。已验收 v7 的使用方法和限制见 [BASELINE_V7.md](BASELINE_V7.md)。

## 兼容已有远端功能

保留 `eval_dm05_worker.py`、`W1Simulation.step(..., observe=False)`、可选的非终止碰撞记录、`w1_finals_real_v5_wide_pepper`、`w1_finals_real_v7_diverse` 和相机参考文件。v7_diverse 继续使用 `scene_variation` 与 `scripts/w1_scene_variation.py`；v8 使用独立的 `generalized_scene_variation` 与 `scripts/w1_generalized_scene.py`，避免参数接口冲突。

新采集 HDF5 还保存逐帧任务阶段、左右臂英文指令及子任务 ID。标签使用该条示范的实际双臂食材批次，交换左右食材后仍与动作一致。默认三个子任务 ID 与实机任务约定保持一致；混合类别的实验批次使用额外 ID 3，尚未作为验收示范。评测 worker 需要调用方提供连接文件描述符；它属于已有 Dexbotic 集成接口，本次未开展训练策略评测。

在安装后的 RoboTwin 目录复核在线动作约定：

```bash
python scripts/check_w1_online_contract.py --config w1_finals_generalized_v8 \
  --output data/w1_api_contract_001.json
```

## 已采集示例

- peppers_exchanged：[完整流程 4 倍速](examples/baseline_v8/seed_0001_peppers_exchanged_complete_4x.mp4)、[锅铲抓取—翻炒—归位原速](examples/baseline_v8/seed_0001_peppers_exchanged_tool_1x.mp4)。
- handle_front：[完整流程 4 倍速](examples/baseline_v8/seed_0002_handle_front_complete_4x.mp4)、[锅铲抓取—翻炒—归位原速](examples/baseline_v8/seed_0002_handle_front_tool_1x.mp4)。
- reference_dark：[完整流程 4 倍速](examples/baseline_v8/seed_0005_reference_dark_complete_4x.mp4)、[锅铲抓取—翻炒—归位原速](examples/baseline_v8/seed_0005_reference_dark_tool_1x.mp4)。

本机已验收 HDF5 位于 `~/RoboTwin/data/w1_generalized_v8_04/w1_finals_real/w1_g2/data/`；同批原生 ZIP 与采集记录在其上层集合目录。优先用指定布局小批验证，扩充训练前先处理实机动作语义与阶段标签。

这批示范来自独立冻结安装，严格源文件核验使用 `/tmp/w1_v8_final_install/scripts/validate_w1_collection.py`（需传入集合的绝对路径）。主工作区保留其他任务的相机与机器人注册表条目，与本批两个注册表的整文件哈希不同，W1 条目相同；因此不要用主工作区的 `--check-source` 冒充这批冻结来源。新采集会记录实际运行目录自身的输入哈希。
