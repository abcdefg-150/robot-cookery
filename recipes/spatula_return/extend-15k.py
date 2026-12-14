from dataclasses import replace
from pathlib import Path
import sys

from openpi.training.config import get_config
from openpi.training.optimizer import CosineDecaySchedule
from openpi.training.weight_loaders import CheckpointWeightLoader

root = Path(__file__).resolve().parent
code = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(code))
from scripts.train import main

if __name__ == "__main__":
    repo = "w1_real_spatula_return_20261207_v1"
    checkpoint = code / "checkpoints/table30v2_multitask_baseline_w1/params"
    cfg = get_config("pi05_w1_sim_v3")
    data = replace(
        cfg.data,
        repo_id=repo,
        assets=replace(cfg.data.assets, assets_dir=str(root / "assets"), asset_id=repo),
    )
    dc = data.create(cfg.assets_dirs, cfg.model)
    assert (
        dc.prompt_from_task and dc.use_quantile_norm and cfg.model.action_horizon == 16
    )
    assert data.use_delta_joint_actions
    print("RETURN_RTC_TRAIN", checkpoint, repo, flush=True)
    main(
        replace(
            cfg,
            data=data,
            exp_name="rcw1_real_spatula_return_table30_rtc_15k_v1",
            checkpoint_dir_override=str(root / "checkpoints-15k"),
            weight_loader=CheckpointWeightLoader(str(checkpoint)),
            num_train_steps=15000,
            num_epochs=None,
            batch_size=63,
            fsdp_devices=1,
            num_workers=8,
            resume=True,
            overwrite=False,
            wandb_enabled=False,
            log_interval=20,
            save_interval=500,
            keep_period=500,
            lr_schedule=CosineDecaySchedule(
                warmup_steps=200, peak_lr=5e-6, decay_steps=10000, decay_lr=5e-7
            ),
        )
    )
