# 训练与在线推理

在 Linux x86_64 GPU 主机上从仓库根目录运行。当前代码可以用给定检查点初始化微调、启动在线策略服务。真机驱动和专家轨迹执行器由机器人端单独提供。本仓库的服务只返回动作数组，不连接机械臂。

## 1. 环境

训练环境使用 Python 3.11、NVIDIA GPU 和兼容 CUDA 12 的驱动。使用 uv 安装项目和 LeRobot 依赖组。Windows 原生缺少本版本 JAX CUDA 插件的安装包。

```bash
uv sync --locked --python 3.11 --no-dev --group lerobot
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import jax, lerobot, openpi; print(jax.devices(), openpi.__file__)'
python -m unittest discover -s tests -v
```

确认 JAX 列出目标 GPU，OpenPI 从本仓库的 `src/openpi` 导入。依赖锁包含 JAX 0.5.3、Flax 0.10.2、Orbax Checkpoint 0.11.13、LeRobot 0.4.4、PyTorch 2.10.0 和 NumPy 1.26.4。模型代码第一次初始化时还会尝试获取 PaliGemma tokenizer，受限网络应预先准备 OpenPI 下载缓存。模型和数据不随依赖安装。

## 2. 在训练或推理主机上准备文件

在有访问权限的目标主机上下载。模型仓库根目录含 `params/`、`assets/` 和 `_CHECKPOINT_METADATA`，最后一层目录为步数。下面的路径与 [配置文件](../configs/profiles.example.json) 一致。仓库由持有者控制访问，私有文件不会随 Git 克隆下载。

```bash
hf auth login
hf download jasonDaiDaiDai/W1-Pi05-Pepper-RTC --local-dir models/pepper/16000
hf download jasonDaiDaiDai/W1-Pi05-Stir-RTC --local-dir models/stir_full/9999
hf download jasonDaiDaiDai/W1-Pi05-Spatula-Return-RTC --local-dir models/spatula_return/14999
hf download jasonDaiDaiDai/W1-Real-Cooking-LeRobot --repo-type dataset --local-dir datasets
```

单任务只需相应的模型。训练数据根目录下每个数据集都应包含 `meta/info.json`、`meta/tasks.parquet` 和 `data/**/*.parquet`。RGB 录像归档仅供查阅，不含训练所需的动作标签。

| profile | 训练数据目录 | 脚本处理 |
| --- | --- | --- |
| `pepper_rtc` | `w1_real_pepper_mixed_rtc_resume_20261209_v1` | 根据 30 条示教的原始顺序区分新旧样本，按 60% 与 40% 混采并增加闭爪附近采样 |
| `stir_full` | `w1_real_stir_118_quantile_v1` | 均匀抽帧，统一为抓铲、翻炒并归还的指令 |
| `spatula_return` | `w1_real_spatula_return_20261207_v1` | 使用裁剪出的归位片段及独立归一化参数 |

双椒的 `recipes/pepper/selection.json` 保留分组和闭爪帧，去掉了原始录制路径。换数据时需要重新生成与 episode_index 对齐的分组和闭爪帧，不能沿用这份顺序。完整翻炒与归位的重叠关系见[数据说明](w1.md)。

## 3. 从模型参数开始新训练

```bash
python -m scripts.finetune_w1 pepper_rtc --output outputs/pepper-new --steps 1000 --batch 4
python -m scripts.finetune_w1 stir_full --output outputs/stir-new --steps 1000 --batch 4
python -m scripts.finetune_w1 spatula_return --output outputs/return-new --steps 1000 --batch 4
```

每次选择一条命令。显存不足时减小 batch。默认从上述模型读取参数与对应的分位数统计，重新初始化优化器。可通过 `--checkpoint`、`--dataset-root` 指定现有路径，输出必须是新目录。这里的 1000 步和 batch 4 是新实验的示例设置。

如果读取第一批图像很慢，请先确认已限制上面的 CPU 线程数。对原数据集按每条示教剔除末尾不完整的动作窗口后，双椒、完整翻炒、独立归位分别有 13,599、50,759、13,225 个有效起点。三个任务的单样本动作形状均为 16×14。

### 原实验的续训条件

要复现原始优化器轨迹，还需要前序检查点的完整 `train_state/`。上述推理权重不含这一部分。保留的实验配方在 `recipes/`。设置 `export HF_LEROBOT_HOME="$PWD/datasets"` 后，从仓库根目录用 `python -m` 调用。仅使用单独准备的实验目录，恢复逻辑会选择该目录已有的最新检查点。

| 入口 | 起点与依赖 |
| --- | --- |
| `recipes.pepper.train` | `recipes/pepper/checkpoints/11000/` 完整状态及资产，目标 16000 |
| `recipes.stir.train` | `recipes/stir/checkpoints/3000/` 完整状态及资产，目标 9999 |
| `recipes.spatula_return.train` | 另备 Table30v2 基础权重至 `checkpoints/table30v2_multitask_baseline_w1/params`，配置 `recipes/spatula_return/assets/<asset_id>/norm_stats.json`，第一阶段目标 9999 |
| `recipes.spatula_return.extend-15k` | 将上一阶段完整 9999 复制到 `recipes/spatula_return/checkpoints-15k/9999/`，沿用相同资产，目标 14999 |

### 已有对齐的 HDF5 数据

可选的 `scripts/pack_w1.py` 将已对齐的 W1 HDF5 打包为 LeRobot 数据集。每条文件名形如 `pepper__0001.hdf5`。支持的前缀见脚本的 `TASKS`。每条需含 `state/` 与 `action/` 下双臂和夹爪序列，以及 `vision/{cam_head,cam_left_wrist,cam_right_wrist}/colors` 下带 XPL-RGB1 标记的 JPEG 缓冲区。这一步不负责从 MP4 推算动作或对齐时钟。

```bash
uv run --locked --no-dev --group lerobot --with h5py==3.16.0 python scripts/pack_w1.py \
  --src /path/to/aligned-hdf5 --out datasets/my_w1 --repo my_w1
```

## 4. 在线推理

从仓库根目录运行以下命令。先检查可用模型，再为选定的任务启动服务。默认仅监听回环地址。

```bash
python inference/http_service.py --list
python inference/http_service.py --profile pepper_rtc --port 18800
```

HTTP 适配器将请求转交给同一套 W1 策略。它提供统一的研究接口，与早期现场各任务的定制服务存在协议差异。机器人跨主机访问时需通过受控局域网或受保护的连接，服务不提供登录功能。每个进程只加载一个 profile。

- `GET /health` 返回 profile、RTC 模式和忙闲状态。
- `POST /infer` 接受 JSON。字段包括 `profile`、`prompt`、`observation/state`、`__image_encoding__`、`observation/image`、`observation/left_wrist_image` 和 `observation/right_wrist_image`。图像为 Base64 编码的 JPEG 或 PNG，编码字段用 `jpeg` 或 `png`。状态为 14 个有限数值。
- 可选 `rtc_prefix_actions` 是已经承诺执行的绝对目标，最多 6×14。首次请求省略。成功时返回 `profile` 和 16×14 的 `actions`。HTTP 409 表示当前请求未执行。
- 也可执行 `python inference/server.py --profile pepper_rtc --port 18801` 启动原有的 WebSocket 评测接口。两种传输方式的报文不同。

## 5. 复现边界

单元测试核对 HTTP 协议、RTC 前缀与动作形状。它们使用测试替身，不衡量模型质量。真机运行还需要现场的坐标标定、控制周期、动作有效期、保护配置及任务切换实现。复现实验时分别报告示教回放、仿真闭环和真机执行的结果。
