from __future__ import annotations

import os
import numpy as np
import shutil
import argparse
import cv2
import h5py
import dataclasses
from pathlib import Path
from typing import Any, Literal
import random
import json
import importlib.util
from functools import lru_cache
from tqdm import tqdm

from XPolicyLab.utils.load_file import load_yaml
from XPolicyLab.utils.process_data import decode_image_bit, get_robot_action_dim_info

ROOT_PATH = Path(__file__).resolve().parents[5]


@lru_cache(maxsize=1)
def _recovery_suffix_selector():
    # ROS also installs a regular package named "scripts". Resolve the exact
    # workspace helper so conversion does not depend on the launch directory
    # or on which unrelated scripts package was imported first.
    path = ROOT_PATH / 'scripts/w1_stir_recovery.py'
    spec = importlib.util.spec_from_file_location('_w1_recovery_suffix_helper', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.expert_suffix_indices

CAMERA_ALIASES = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}

@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = False
    tolerance_s: float = 0.0001
    image_writer_processes: int = 0
    image_writer_threads: int = 1
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()

def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    fps: int,
    mode: Literal["video", "image"] = "image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    robot_action_dim_info: dict = None,
    overwrite: bool = False,
) -> LeRobotDataset:
    try:
        from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    except ModuleNotFoundError as exc:
        if exc.name not in ("lerobot.datasets", "lerobot.datasets.lerobot_dataset"):
            raise
        from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    
    MOTORS = [
        *[f"left_{i}" for i in range(robot_action_dim_info["arm_dim"][0])],
        *[f"left_ee_{i}" for i in range(robot_action_dim_info["ee_dim"][0])],
        *[f"right_{i}" for i in range(robot_action_dim_info["arm_dim"][1])],
        *[f"right_ee_{i}" for i in range(robot_action_dim_info["ee_dim"][1])]
    ]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": MOTORS,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(MOTORS),),
            "names": [MOTORS],
        },
    }

    for camera_name in CAMERA_ALIASES.values():
        features[f"observation.images.{camera_name}"] = {
            "dtype": mode,
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        }

    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Dataset exists: {output_path}; use --overwrite to replace it")
        shutil.rmtree(output_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )

def _load_compressed_images(group: h5py.Group, key: str) -> np.ndarray:
    return np.asarray(decode_image_bit(group[key][:]))

def _make_action_from_state(state: np.ndarray) -> np.ndarray:
    action = np.empty_like(state, dtype=np.float32)
    if len(state) == 1:
        action[0] = state[0]
        return action

    action[:-1] = state[1:]
    action[-1] = state[-1]
    return action

def load_data(ep_path) -> dict[str, Any]:
    with h5py.File(ep_path, "r") as ep:
        def read_joints(group):
            parts = []
            for field in ("left_arm_joint_states", "left_ee_joint_states",
                          "right_arm_joint_states", "right_ee_joint_states"):
                value = np.asarray(ep[f"{group}/{field}"], dtype=np.float32)
                if value.ndim == 1:
                    value = value[:, None]
                if value.ndim != 2:
                    raise ValueError(f"{group}/{field}: expected [T,D], got {value.shape}")
                parts.append(value)
            return np.concatenate(parts, axis=1)
        state = read_joints("state")
        action = read_joints("action") if "action" in ep else _make_action_from_state(state)
        if state.shape != action.shape or not len(state):
            raise ValueError(f"Invalid state/action shapes: {state.shape}, {action.shape}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError("Non-finite state/action")

        images = {}
        for source_name, output_name in CAMERA_ALIASES.items():
            if source_name in ep["vision"]:
                images[output_name] = _load_compressed_images(ep["vision"][source_name], "colors")
        missing = set(CAMERA_ALIASES.values()) - set(images)
        if missing:
            raise ValueError(f"Missing cameras: {sorted(missing)}")
        for name, frames in images.items():
            if len(frames) != len(state):
                raise ValueError(f"Camera {name} has {len(frames)} frames; state has {len(state)}")
            images[name] = np.stack([
                cv2.resize(frame, (640, 480)) if frame.shape[:2] != (480, 640) else frame
                for frame in frames
            ])
        instructions = None
        if "instructions" in ep:
            raw = ep["instructions"].asstr()[()]
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = [raw]
            instructions = [str(value) for value in np.asarray(raw).reshape(-1) if str(value).strip()]
        frequency = float(ep["additional_info/frequency"][()]) if "additional_info/frequency" in ep else None
        source_frame_indices = np.arange(len(state))
        if 'additional_info/expert_action_valid' in ep:
            mask = ep['additional_info/expert_action_valid'][:]
            if len(mask) != len(state):
                raise ValueError('Expert supervision mask length differs from episode frames')
            source_frame_indices = _recovery_suffix_selector()(mask)
            if 'additional_info/training_instruction' not in ep:
                raise ValueError('Recovery expert suffix needs a matching training instruction')
            instructions = [str(ep['additional_info/training_instruction'].asstr()[()])]
            state = state[source_frame_indices]
            action = action[source_frame_indices]
            images = {name: value[source_frame_indices] for name, value in images.items()}

    return {
        "images": images,
        "state": state,
        "action": action,
        "velocity": None,
        "effort": None,
        "timestamps": None,
        "instructions": instructions,
        "frequency": frequency,
        "source_frame_indices": source_frame_indices,
    }

def main():
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument("bench_name", type=str, help="Dataset bench name (e.g., RoboDojo)")
    parser.add_argument("ckpt_name", type=str, help="Run name; also selects raw task dir under data/<bench>/")
    parser.add_argument("env_cfg_type", type=str, help="Environment config type (e.g., arx_x5)")
    parser.add_argument("action_type", type=str, help="Action type for artifact naming (e.g., joint)")
    parser.add_argument(
        "expert_data_num",
        type=str,
        nargs="?",
        default=None,
        help="Optional number of episodes to process; non-numeric values are treated as raw_task_dirs.",
    )
    parser.add_argument(
        "raw_task_dirs",
        type=str,
        nargs="?",
        default=None,
        help="Optional raw task dir or comma-separated dirs under data/<bench>/; defaults to ckpt_name.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["video", "image"],
        default="image",
        help="Whether to store images as videos or individual image files",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Do your job.",
        help="Default instruction when not present in HDF5",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing converted dataset")
    parser.add_argument("--fps", type=int, help="Dataset FPS override; episodes must already be resampled to this rate")
    args = parser.parse_args()
    if args.action_type != "joint":
        parser.error("Pi_05 data conversion currently supports action_type=joint only")

    bench_name = args.bench_name
    ckpt_name = args.ckpt_name
    env_cfg_type = args.env_cfg_type
    action_type = args.action_type
    repo_id = f"{bench_name}-{ckpt_name}-{env_cfg_type}-{action_type}"
    mode = args.mode
    instruction = args.instruction
    expert_data_num = None
    raw_task_dirs_arg = args.raw_task_dirs
    if args.expert_data_num is not None:
        try:
            expert_data_num = int(args.expert_data_num)
        except ValueError:
            if args.raw_task_dirs is not None:
                raise ValueError("raw_task_dirs was provided twice.") from None
            raw_task_dirs_arg = args.expert_data_num
    raw_task_dirs = [item.strip() for item in (raw_task_dirs_arg or ckpt_name).split(",") if item.strip()]

    env_cfg = load_yaml(os.path.join(ROOT_PATH, "./env_cfg", f"{env_cfg_type}.yml"))
    robot_type = env_cfg['config']['robot']

    robot_action_dim_info = get_robot_action_dim_info(env_cfg_type)

    episode_files = []
    for raw_task_dir in raw_task_dirs:
        load_data_dir = Path(ROOT_PATH) / "data" / str(bench_name) / raw_task_dir / str(env_cfg_type)
        task_episode_files = sorted(load_data_dir.glob("data/episode_*.hdf5"))
        if not task_episode_files:
            task_episode_files = sorted(load_data_dir.glob("*.hdf5"))
        episode_files.extend(task_episode_files)
    if expert_data_num is not None:
        episode_files = episode_files[:expert_data_num]
    if not episode_files:
        raise FileNotFoundError(f"No HDF5 episodes found for {raw_task_dirs} / {env_cfg_type}")
    fps = args.fps if args.fps is not None else int(env_cfg.get("observation", {}).get("collect_freq", 50))
    if fps <= 0:
        raise ValueError("collect_freq must be positive")
    dataset = create_empty_dataset(
        repo_id=repo_id, robot_type=robot_type, fps=fps, mode=mode,
        dataset_config=DEFAULT_DATASET_CONFIG, robot_action_dim_info=robot_action_dim_info,
        overwrite=args.overwrite,
    )
    for ep_file in tqdm(episode_files, desc="Processing episodes", unit="episode"):
        try:
            data = load_data(ep_file)
            if data["frequency"] is not None and not np.isclose(data["frequency"], fps):
                raise ValueError(f"Episode frequency {data['frequency']} != dataset {fps}; resample first")
            expected_dim = sum(robot_action_dim_info["arm_dim"]) + sum(robot_action_dim_info["ee_dim"])
            if data["state"].shape[1] != expected_dim:
                raise ValueError(f"Expected {expected_dim} joints, got {data['state'].shape[1]}")
            num_frames = data["state"].shape[0]
            # One instruction describes the whole trajectory, not a new random
            # instruction at every frame of an action chunk.
            episode_instruction = random.choice(data["instructions"]) if data["instructions"] else instruction

            for i in range(num_frames):
                frame = {
                    "observation.state": data["state"][i],
                    "action": data["action"][i],
                    "task": episode_instruction,
                }
                for camera_name, images in data["images"].items():
                    frame[f"observation.images.{camera_name}"] = images[i]

                dataset.add_frame(frame)
            
            dataset.save_episode()
            if hasattr(dataset, "create_hf_dataset"):
                dataset.hf_dataset = dataset.create_hf_dataset()
            tqdm.write(f"Finished {ep_file.name} with {num_frames} frames")
        except Exception as e:
            tqdm.write(f"Error processing episode {ep_file}: {e}")
            # A failed add_frame can leave a partial episode buffered. Stop
            # immediately instead of appending the next episode to it.
            raise RuntimeError(f"Conversion stopped at {ep_file}; output may be partial") from e
    if hasattr(dataset, "finalize"):
        dataset.finalize()

if __name__ == "__main__":
    main()
