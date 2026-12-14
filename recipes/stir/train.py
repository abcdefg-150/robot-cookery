from dataclasses import dataclass, fields, replace

import optax
from pathlib import Path
import sys

from openpi.training import data_loader
from openpi.training.config import LeRobotW1DataConfig, get_config
from openpi.training.optimizer import CosineDecaySchedule
from openpi.training.weight_loaders import CheckpointWeightLoader

root = Path(__file__).resolve().parent
code = Path(__file__).resolve().parents[2]
old = root / "checkpoints/3000"
repo = "w1_real_stir_118_quantile_v1"
checkpoint = root / "checkpoints/3000/params"
full_prompt = "Pick up the spatula, stir the ingredients, and return the spatula to its starting spot."
sys.path.insert(0, str(code))
from scripts.train import main


class FullStirPromptDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        print("FULL_STIR_WINDOWS", len(dataset), flush=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        item["prompt"] = full_prompt
        return item


class FullStirDataConfig(LeRobotW1DataConfig):
    def create(self, assets_dirs, model_config):
        return replace(
            super().create(assets_dirs, model_config), sampling_mode="uniform_frame"
        )


@dataclass(frozen=True)
class ContinuationSchedule:
    def create(self):
        original = CosineDecaySchedule(
            warmup_steps=100, peak_lr=5e-6, decay_steps=5000, decay_lr=5e-7
        ).create()
        boundary = 3001
        floor = 5e-7
        continued = optax.cosine_decay_schedule(
            init_value=original(boundary) - floor, decay_steps=10000 - boundary
        )
        return optax.join_schedules(
            [original, lambda count: floor + continued(count)], [boundary]
        )


if __name__ == "__main__":
    assert (root / "checkpoints/3000/train_state/manifest.ocdbt").is_file()

    create_dataset = data_loader.create_torch_dataset
    data_loader.create_torch_dataset = lambda *a, **k: FullStirPromptDataset(
        create_dataset(*a, **k)
    )
    cfg = get_config("pi05_w1_sim_v3")
    factory = FullStirDataConfig(
        **{f.name: getattr(cfg.data, f.name) for f in fields(cfg.data)}
    )
    data = replace(
        factory,
        repo_id=repo,
        assets=replace(cfg.data.assets, assets_dir=str(old / "assets"), asset_id=repo),
    )
    print("RTC_TRAINING", checkpoint, "full_only", full_prompt, flush=True)
    main(
        replace(
            cfg,
            data=data,
            exp_name="rcw1_real_stir_full_only_rtc_bs16_10k",
            checkpoint_dir_override=str(root / "checkpoints"),
            weight_loader=CheckpointWeightLoader(str(checkpoint)),
            num_train_steps=10000,
            num_epochs=None,
            batch_size=16,
            fsdp_devices=1,
            num_workers=4,
            resume=True,
            overwrite=False,
            wandb_enabled=False,
            log_interval=20,
            save_interval=500,
            keep_period=500,
            lr_schedule=ContinuationSchedule(),
        )
    )
