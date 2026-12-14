"""Initialize a new W1 fine-tuning run from a published inference checkpoint."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "pepper_rtc": "w1_real_pepper_mixed_rtc_resume_20261209_v1",
    "stir_full": "w1_real_stir_118_quantile_v1",
    "spatula_return": "w1_real_spatula_return_20261207_v1",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=DATA)
    ap.add_argument("--dataset-root", type=Path, default=ROOT / "datasets")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.steps < 2 or args.batch < 1 or args.workers < 0:
        ap.error("Expected steps >= 2, batch >= 1, workers >= 0")
    if args.output.exists() or args.output.is_symlink():
        ap.error("Choose a new output directory")
    settings = json.loads((ROOT / "configs/profiles.example.json").read_text())[
        "models"
    ][args.profile]
    ck = (args.checkpoint or ROOT / settings["checkpoint"]).resolve()
    asset = settings["asset_id"]
    dataset = DATA[args.profile]
    data_dir = args.dataset_root.resolve() / dataset
    for f in (
        ck / "params/manifest.ocdbt",
        ck / "assets" / asset / "norm_stats.json",
        data_dir / "meta/info.json",
        data_dir / "meta/tasks.parquet",
    ):
        if not f.is_file():
            ap.error(f"Missing {f}")
    if not any((data_dir / "data").rglob("*.parquet")):
        ap.error(f"No training samples under {data_dir}")
    os.environ["HF_LEROBOT_HOME"] = str(data_dir.parent)
    os.environ.setdefault("WANDB_MODE", "disabled")
    from openpi.training.config import get_config
    from openpi.training.optimizer import CosineDecaySchedule
    from openpi.training.weight_loaders import CheckpointWeightLoader
    from openpi.training import data_loader
    from scripts.train import main as train

    cfg = get_config(settings["train_config"])
    factory = cfg.data
    if args.profile == "stir_full":
        from recipes.stir.train import FullStirPromptDataset

        create = data_loader.create_torch_dataset
        data_loader.create_torch_dataset = lambda *a, **kw: FullStirPromptDataset(
            create(*a, **kw)
        )
    if args.profile == "pepper_rtc":
        from recipes.pepper.train import sampler

        data_loader.make_task_balanced_sampler = sampler
    sampling = "uniform_frame" if args.profile == "stir_full" else "balanced_task"
    data = replace(
        factory,
        repo_id=dataset,
        base_config=replace(factory.base_config, sampling_mode=sampling),
        assets=replace(factory.assets, assets_dir=str(ck / "assets"), asset_id=asset),
    )
    train(
        replace(
            cfg,
            data=data,
            exp_name=f"w1_{args.profile}",
            weight_loader=CheckpointWeightLoader(str(ck / "params")),
            checkpoint_dir_override=str(args.output.resolve()),
            resume=False,
            overwrite=False,
            wandb_enabled=False,
            num_epochs=None,
            num_train_steps=args.steps,
            batch_size=args.batch,
            num_workers=args.workers,
            fsdp_devices=1,
            save_interval=min(500, args.steps),
            lr_schedule=CosineDecaySchedule(
                warmup_steps=min(100, args.steps // 2),
                peak_lr=5e-6,
                decay_steps=args.steps,
                decay_lr=5e-7,
            ),
        )
    )


if __name__ == "__main__":
    main()
