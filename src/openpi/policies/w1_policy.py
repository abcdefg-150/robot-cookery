"""DOS W1 双臂 LeRobot 数据到 π0.5 模型输入的转换。"""

import dataclasses

import einops
import numpy as np

from openpi import transforms


def _parse_image(image: np.ndarray) -> np.ndarray:
    """把 LeRobot 可能返回的 CHW 图像统一成模型需要的 HWC uint8 图像。"""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class W1Inputs(transforms.DataTransformFn):
    """将 W1 三路相机、14 维状态和动作整理成 π0.5 的输入结构。"""

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        left_image = _parse_image(data["observation/left_wrist_image"])
        right_image = _parse_image(data["observation/right_wrist_image"])

        result = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_image,
                "right_wrist_0_rgb": right_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class W1Outputs(transforms.DataTransformFn):
    """从 π0.5 补齐后的动作中取回 W1 左右臂的 14 维动作。"""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :14]}
