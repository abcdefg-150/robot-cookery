# W1 release: local asset and checkpoint paths are relative to the project directory.
"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.wuji_policy as wuji_policy
import openpi.policies.w1_policy as w1_policy
import openpi.shared.download as _download
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

# RoboDojo normalization assets bundled with this adapter (openpi/assets/RoboDojo_assets).
_ROBODOJO_ASSETS_DIR = pathlib.Path(__file__).resolve().parents[3] / "assets" / "RoboDojo_assets"
# Norm stats for Tianji Marvin + Wuji Hand (written by compute_norm_stats).
_WUJI_ASSETS_DIR = pathlib.Path(__file__).resolve().parents[3] / "assets" / "Wuji_assets"

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    episode_split_file: str | None = None
    episode_split: str = "train"
    repo_id: str | None = None
    # Video decoder backend for LeRobot datasets. Forced to pyav by default because
    # torchcodec is present in some environments but not fully functional at runtime.
    video_backend: Literal["pyav", "torchcodec", "video_reader"] = "pyav"
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # LeRobot's delta_timestamps repeats the last action to fill the final
    # action_horizon-1 starts of every episode, and compute_loss never reads
    # action_is_pad, so those padded rows would be optimised as real targets.
    # When true, the loader only exposes start points whose chunk stays inside a
    # single episode. The full dataset is kept; only the start index is filtered.
    skip_tail_padded_starts: bool = False

    # How training samples are drawn.
    #   "uniform_frame"  - upstream behaviour: every legal start equally likely
    #   "balanced_task"  - each subtask contributes 1/n_tasks of the probability
    # Balanced mode matters because episode counts and frame counts differ a
    # lot across scenes: with equal frames per task, stir would otherwise be
    # sampled ~2.3x as often as eggplant.
    sampling_mode: str = "uniform_frame"

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = False

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotWujiDataConfig(DataConfigFactory):
    """
    Config for Tianji Marvin + dual Wuji Hand Gen1 (adapted from wuji-openpi).

    Dataset features:
    - observation.state: 54 dims (7 left arm + 20 left hand + 7 right arm + 20 right hand)
    - action: 54 dims
    - observation.images.cam_left_wrist / cam_right_wrist
    - base camera: observation.images.stereo_right (default) or cam_high via base_image_key

    Requires model.action_dim=54. Load pi05_base with PartialCheckpointWeightLoader.
    """

    extra_delta_transform: bool = False
    # LeRobot key for the head / stereo base camera.
    base_image_key: str = "observation.images.stereo_right"
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": self.base_image_key,
                        "observation/left_wrist_image": "observation.images.cam_left_wrist",
                        "observation/right_wrist_image": "observation.images.cam_right_wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[wuji_policy.WujiInputs(model_type=model_config.model_type)],
            outputs=[wuji_policy.WujiOutputs(action_dim=model_config.action_dim)],
        )

        # Arms: delta; hands: absolute (same as wuji-openpi).
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(7, -20, 7, -20)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotW1DataConfig(DataConfigFactory):
    """DOS W1 双臂 14 维关节位置数据及三路 RGB 相机的数据配置。"""

    use_delta_joint_actions: bool = True
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.cam_high",
                        "observation/left_wrist_image": "observation.images.cam_left_wrist",
                        "observation/right_wrist_image": "observation.images.cam_right_wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[w1_policy.W1Inputs()],
            outputs=[w1_policy.W1Outputs()],
        )
        if self.use_delta_joint_actions:
            # W1 每侧前 6 维是关节角，夹爪维保持绝对值；两臂排列为 7+7。
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"
    # Optional exact checkpoint directory. XPolicyLab train.sh uses this to
    # keep policy checkpoints under policy/<name>/checkpoints/<6-tuple>.
    checkpoint_dir_override: str | None = None

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 8
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000
    # For the JAX Torch data loader, derive the update count from complete batches per epoch.
    num_epochs: int | None = None
    # Execute a prefix of the full training schedule without creating checkpoints.
    benchmark_steps: int | None = None

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        if self.checkpoint_dir_override:
            return pathlib.Path(self.checkpoint_dir_override).resolve()
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.num_epochs is not None and self.num_epochs < 1:
            raise ValueError("num_epochs must be positive.")
        if self.benchmark_steps is not None:
            if self.benchmark_steps < 1:
                raise ValueError("benchmark_steps must be positive.")
            if self.resume or self.overwrite or self.wandb_enabled:
                raise ValueError("Benchmarking requires a fresh run with W&B disabled.")
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# 单卡短训使用较短的动作块，保留基础权重所需的默认动作宽度。
_W1_LORA_SMOKE_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
    action_horizon=16,
)


_W1_CLEANED_LORA_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
)


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    TrainConfig(
        name="pi05_dos_w1_cleaned_lora",
        model=_W1_CLEANED_LORA_MODEL,
        data=LeRobotW1DataConfig(repo_id="w1_lerobot", base_config=DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/table30v2_multitask_baseline_w1/params",
        ),
        freeze_filter=nnx.Any(_W1_CLEANED_LORA_MODEL.get_freeze_filter(), nnx_utils.PathRegex(r"PaliGemma/img/.*")),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(peak_lr=2.5e-5, warmup_ratio=0.01, decay_ratio=0.30),
        batch_size=1,
        num_workers=2,
        num_epochs=1,
        save_interval=5_000,
        keep_period=None,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="pi05_dos_w1_14d",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotW1DataConfig(
            # 本地数据集路径由 HF_LEROBOT_HOME + repo_id 组成。
            repo_id="w1_stages_v1",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        seed=0,
        batch_size=1,
        num_workers=2,
        num_train_steps=10,
        log_interval=1,
        save_interval=10,
        keep_period=None,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="pi05_dos_w1_lora_smoke",
        model=_W1_LORA_SMOKE_MODEL,
        data=LeRobotW1DataConfig(
            repo_id="w1_stages_v1",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        # 冻结视觉编码器和语言模型的基础权重，避免为它们创建优化器状态。
        freeze_filter=nnx.Any(_W1_LORA_SMOKE_MODEL.get_freeze_filter(), nnx_utils.PathRegex(r"PaliGemma/img/.*")),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=2, decay_steps=10),
        seed=0,
        batch_size=1,
        num_workers=0,
        num_train_steps=10,
        log_interval=1,
        save_interval=10,
        keep_period=None,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="pi05_base_aloha_full_sim_arx-x5_seed_0",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="RoboDojo_sim_arx-x5_v30",
            assets=AssetsConfig(
                assets_dir=str(_ROBODOJO_ASSETS_DIR),
                asset_id="arx_x5_sim",
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
            base_config=DataConfig(
                prompt_from_task=True,  # Set to True for prompt by task_name
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        seed=0,
        batch_size=256,
        fsdp_devices=2,
        num_train_steps=60000,
    ),
    TrainConfig(
        name="pi05_base_aloha_full_sim_arx-x5_seed_1",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="RoboDojo_sim_arx-x5_v30",
            assets=AssetsConfig(
                assets_dir=str(_ROBODOJO_ASSETS_DIR),
                asset_id="arx_x5_sim",
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
            base_config=DataConfig(
                prompt_from_task=True,  # Set to True for prompt by task_name
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        seed=1,
        batch_size=256,
        fsdp_devices=2,
        num_train_steps=60000,
    ),
    TrainConfig(
        name="pi05_base_aloha_full_sim_arx-x5_seed_2",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="RoboDojo_sim_arx-x5_v30",
            assets=AssetsConfig(
                assets_dir=str(_ROBODOJO_ASSETS_DIR),
                asset_id="arx_x5_sim",
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
            base_config=DataConfig(
                prompt_from_task=True,  # Set to True for prompt by task_name
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        seed=2,
        batch_size=256,
        fsdp_devices=2,
        num_train_steps=60000,
    ),
    # Tianji Marvin + dual Wuji Hand Gen1 (54D). Set data.repo_id to your LeRobot dataset
    # before compute_norm_stats / train. Skip RoboDojo process_data.py; use wuji mcap→LeRobot.
    TrainConfig(
        name="pi05_wuji_marvin_54d",
        model=pi0_config.Pi0Config(pi05=True, action_dim=54, action_horizon=50, max_token_len=256),
        data=LeRobotWujiDataConfig(
            # Replace with your LeRobot repo id or local dataset id under HF_LEROBOT_HOME.
            repo_id="tianji_marvin_wuji",
            assets=AssetsConfig(
                assets_dir=str(_WUJI_ASSETS_DIR),
                asset_id="tianji_marvin_wuji",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
            # If your dataset uses cam_high instead of stereo_right, set:
            # base_image_key="observation.images.cam_high",
        ),
        weight_loader=weight_loaders.PartialCheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params"
        ),
        num_train_steps=30_000,
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=30_000,
            decay_lr=5e-6,
        ),
    ),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")

_w1_smoke = next(cfg for cfg in _CONFIGS if cfg.name == "pi05_dos_w1_lora_smoke")
_CONFIGS.append(
    dataclasses.replace(
        _w1_smoke,
        name="pi05_dos_w1_lora_train",
        data=dataclasses.replace(
            _w1_smoke.data,
            repo_id="w1_all_segments_v1",
            base_config=dataclasses.replace(
                _w1_smoke.data.base_config or DataConfig(),
                episode_split_file="./w1_annotations/w1_all_segments_v1_split.json",
                episode_split="train",
            ),
        ),
    )
)



_w1_train = next(cfg for cfg in _CONFIGS if cfg.name == "pi05_dos_w1_lora_train")
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_dos_w1_pepper_lora_train",
        data=dataclasses.replace(
            _w1_train.data,
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_lora_train",
                asset_id="w1_all_segments_v1",
            ),
            base_config=dataclasses.replace(
                _w1_train.data.base_config,
                episode_split_file="./w1_annotations/w1_pepper_split_v1.json",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, decay_steps=10_000),
        num_train_steps=10_000,
        save_interval=500,
        keep_period=1000,
    )
)


# Fine-tune on the simulator dataset produced by sim_to_lerobot.py.
# Starts from the generic real-robot W1 LoRA checkpoint (1k steps, all three
# tasks) so the three instruction prompts already exist; sim fine-tuning then
# closes the visual and action-scale domain gap.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_dos_w1_sim_lora",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_sim_lora",
                asset_id="w1_sim_v1",
            ),
            # No episode_split_file: every converted episode is used.
            # Sim episodes keep every frame, so LeRobot pads the last
            # action_horizon-1 starts of each episode while compute_loss ignores
            # action_is_pad. Drop those start points for this dataset only.
            base_config=DataConfig(prompt_from_task=True, skip_tail_padded_starts=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=20_000, decay_lr=2.5e-6
        ),
        # batch 8 measured fastest on one L40S: 5.41 samples/s vs 2.21 at batch 1.
        # Must stay divisible by jax.device_count() if this later runs multi-GPU.
        batch_size=8,
        # 8 workers measured 1.69 s/step vs 2.55 at 2 workers and 2.06 at 12.
        num_workers=8,
        num_train_steps=34_000,  # ~1 epoch over the sim corpus at batch 8
        save_interval=1_000,
        keep_period=5_000,
        ema_decay=None,
    )
)


# 3-step smoke variant used to prove the pipeline trains before a long run.
_sim_lora = next(cfg for cfg in _CONFIGS if cfg.name == "pi05_dos_w1_sim_lora")
_CONFIGS.append(
    dataclasses.replace(
        _sim_lora,
        name="pi05_dos_w1_sim_smoke",
        data=dataclasses.replace(
            _sim_lora.data,
            repo_id="w1_sim_smoke",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_sim_smoke",
                asset_id="w1_sim_smoke",
            ),
        ),
        num_train_steps=3,
        save_interval=2,
        keep_period=None,
    )
)


# Balanced four-task training set: 30 episodes each for the three grab scenes
# plus every validated stir episode. Samples task-balanced (25% per task) so the
# longer stir trajectories do not dominate. skip_tail_padded_starts removes the
# action chunks LeRobot pads at each episode end, which compute_loss ignores.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_dos_w1_train_v2",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v2",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v2",
                asset_id="w1_sim_train_v2",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=4,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
        ema_decay=None,
    )
)


# Smoke-test config over the 101-episode set (grab 30 each + 11 stir).
# Same hyperparameters as the final run; used to validate the whole training
# path before the stir episodes are complete.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_dos_w1_train_v1",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=20, peak_lr=2.5e-5, decay_steps=1_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=4,
        num_train_steps=100,
        save_interval=100,
        keep_period=None,
        ema_decay=None,
    )
)


# Full 10k run on the v1 dataset. v1's own schedule decays after 1k steps
# (it exists for smoke tests), so this reuses the v2 learning-rate schedule --
# 10k-step cosine with a 200-step warmup -- against the dataset that actually
# exists on disk, without touching either original entry.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_dos_w1_train_v1_10k",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=4,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
    )
)


# Short throughput probe. Same data as the smoke config so the only variables
# are device count and batch size. batch_size must be divisible by
# jax.device_count() (train.py:200), hence 12 rather than 8.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_w1_bench3",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=12,
        num_workers=4,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


# Throughput probe matching the 3-GPU shape: bs=24 so each device still sees
# 8 samples per step, and num_workers raised because the 3-device run needs 3x
# the decode bandwidth of the 1-device baseline.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_w1_bench3w",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=24,
        num_workers=16,
        num_train_steps=40,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


# First real training run on the expanded dataset.
#
# Single GPU on purpose: measured throughput was 8.8 frames/s on one device and
# only 10.4 on three, because the bottleneck is CPU image decoding, not compute.
# Spending a second and third GPU on training buys ~20% while costing two data
# collection workers, so the remaining GPUs stay on collection.
#
# batch_size 8 / action_horizon 16 / LoRA on W1-999 / balanced_task: the same
# recipe as the earlier smoke run, so results stay comparable.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_w1_10k_v2",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_full_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_w1_10k_v2",
                asset_id="w1_sim_full_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=8,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    )
)


# 10k-step run whose dataset is sized so those steps cover ~1 epoch.
#
# 323 episodes / 80,790 usable action windows. Balanced sampling gives each task
# 25% of the 80,000 samples, i.e. ~20,000 windows each, which is ~1.0 epoch per
# task rather than the 0.03 that stir reached on the full 1807-episode set.
#
# Single GPU: measured 8.8 frames/s on one device against 10.4 on three, so the
# extra devices buy ~20% while costing two collection workers. The bottleneck is
# CPU image decoding, not the accelerator.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_w1_1ep_10k",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_1ep",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_w1_1ep_10k",
                asset_id="w1_sim_1ep",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=8,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    )
)


# Stage 1: 310 episodes (60 pepper / 100 potato / 100 eggplant / 50 stir).
#
# Not sized to an integer epoch. Adjacent action-horizon windows overlap by
# 15/16 frames, so window counts overstate independent experience badly: 11 stir
# episodes would give 20k windows but only 11 real grasps and 11 tool returns.
# 50 stir episodes land near 0.55 epoch overall, which is the intended trade --
# more distinct scenes, fewer passes.
#
# Single GPU: 8.8 frames/s measured on one device versus 10.4 on three, because
# decoding is the bottleneck. The other two GPUs stay on data collection.
_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_w1_stage1_10k",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_stage1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_w1_stage1_10k",
                asset_id="w1_sim_stage1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=8,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_g8",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=8,
        num_workers=8,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_g16",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=16,
        num_workers=8,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_g24",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=24,
        num_workers=8,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_m24",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=24,
        num_workers=16,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_m36",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=36,
        num_workers=16,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_m48",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=48,
        num_workers=16,
        num_train_steps=60,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


_CONFIGS.append(
    dataclasses.replace(
        _w1_train,
        name="pi05_bench_m72",
        data=dataclasses.replace(
            _w1_train.data,
            repo_id="w1_sim_train_v1",
            assets=AssetsConfig(
                assets_dir="./assets/pi05_dos_w1_train_v1",
                asset_id="w1_sim_train_v1",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                skip_tail_padded_starts=True,
                sampling_mode="balanced_task",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10, peak_lr=2.5e-5, decay_steps=100, decay_lr=2.5e-6
        ),
        batch_size=72,
        num_workers=24,
        num_train_steps=50,
        save_interval=10_000,
        keep_period=None,
        fsdp_devices=1,
    )
)


# Stage 2: the 1200-episode JPEG dataset (300 per task).
#
# Packed with JPEG passthrough, so images are byte-identical to the HDF5 source
# and the dataset is ~8x smaller than the PNG equivalent. Larger batch sizes are
# reachable as configs so throughput can be measured on this dataset rather than
# inferred from the old PNG numbers.
_W1_STAGE2_DATA = dict(
    repo_id="w1_sim_stage2_v1",
    assets=AssetsConfig(
        assets_dir="./assets/pi05_w1_stage2",
        asset_id="w1_sim_stage2_v1",
    ),
    base_config=DataConfig(
        prompt_from_task=True,
        skip_tail_padded_starts=True,
        sampling_mode="balanced_task",
    ),
)

for _name, _bs, _nw in (
    ("pi05_w1_stage2_10k", 8, 8),
    ("pi05_w1_stage2_bs24", 24, 16),
    ("pi05_w1_stage2_bs36", 36, 16),
    ("pi05_w1_stage2_bs48", 48, 16),
    ("pi05_w1_stage2_bs72", 72, 24),
):
    _CONFIGS.append(
        dataclasses.replace(
            _w1_train,
            name=_name,
            data=dataclasses.replace(_w1_train.data, **_W1_STAGE2_DATA),
            weight_loader=weight_loaders.CheckpointWeightLoader(
                "./checkpoints/pi05_dos_w1_lora_train/w1_lora_v1_1k_idxfix/999/params"
            ),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=200, peak_lr=2.5e-5, decay_steps=10_000, decay_lr=2.5e-6
            ),
            batch_size=_bs,
            num_workers=_nw,
            num_train_steps=10_000,
            save_interval=1_000,
            keep_period=5_000,
            fsdp_devices=1,
        )
    )


# W1 v3 uses dedicated normalization assets for each dataset.
_w1_v3_template = next(config for config in _CONFIGS if config.name == "pi05_w1_stage2_bs24")
for _repo_id in ("w1_sim_audit_v3", "w1_sim_v3"):
    _audit_run = _repo_id == "w1_sim_audit_v3"
    _CONFIGS.append(
        dataclasses.replace(
            _w1_v3_template,
            name=f"pi05_{_repo_id}",
            data=dataclasses.replace(
                _w1_v3_template.data,
                repo_id=_repo_id,
                assets=AssetsConfig(asset_id=_repo_id),
            ),
            batch_size=2 if _audit_run else 24,
            num_workers=2 if _audit_run else 12,
            num_train_steps=8 if _audit_run else _w1_v3_template.num_train_steps,
            save_interval=8 if _audit_run else 1000,
            log_interval=1 if _audit_run else _w1_v3_template.log_interval,
            wandb_enabled=False,
        )
    )


_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
