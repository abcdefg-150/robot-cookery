from dataclasses import fields, replace
from pathlib import Path
import json
import os
import sys

import numpy as np
from openpi.models import pi0
from openpi.training import data_loader
from openpi.training.config import LeRobotW1DataConfig, get_config
from openpi.training.optimizer import CosineDecaySchedule
from torch.utils.data import Sampler

ROOT = Path(__file__).resolve().parent
OPENPI = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "checkpoints/11000"
ASSET = "w1_real_pepper_quantile_v1"
REPO = "w1_real_pepper_mixed_rtc_resume_20261209_v1"
sys.path.insert(0, str(OPENPI))
from scripts.train import main


class InterleavedData(LeRobotW1DataConfig):
    def create(self, assets_dirs, model_config):
        return replace(
            super().create(assets_dirs, model_config), sampling_mode="balanced_task"
        )


class MixedSampler(Sampler):
    def __init__(self, ids, frames, rows, seed):
        self.ids = ids
        self.rng = np.random.default_rng(seed)
        self.rows = rows
        self.cohorts = {fresh: [] for fresh in (False, True)}
        self.windows = {}
        self.focus = {}
        self.focus_queues = {}
        self.queues = {}
        for i, r in enumerate(rows):
            self.cohorts[r["is_new"]].append(i)
            ix = np.flatnonzero(ids == i)
            self.windows[i] = ix
            self.queues[i] = iter(())
            self.focus_queues[i] = iter(())
            if r["is_new"]:
                # Closing frame indices precomputed from original gripper traces.
                closing = np.asarray(r["closing"], dtype=int)
                around = np.unique((closing[:, None] + np.arange(-19, 5)).ravel())
                self.focus[i] = ix[np.isin(frames[ix], around)]
        assert self.cohorts[True] and self.cohorts[False]
        assert all(self.windows[i].size for i in range(len(rows)))
        self.cohort_order = {fresh: [] for fresh in (False, True)}
        self.previous = {fresh: None for fresh in (False, True)}
        self.old_layout = None
        self.fresh_count = 0
        print(
            "MIXED_SAMPLING 60% new / 40% old; focus windows",
            {rows[i]["id"]: len(ix) for i, ix in self.focus.items()},
            flush=True,
        )

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        for step in range(len(self)):
            fresh = (True, False, True, False, True)[step % 5]
            order = self.cohort_order[fresh]
            if not order:
                order.extend(self.rng.permutation(self.cohorts[fresh]).tolist())
            pick = next(
                (
                    j
                    for j, i in enumerate(order)
                    if i != self.previous[fresh]
                    and (fresh or self.rows[i]["group"] != self.old_layout)
                ),
                0,
            )
            i = order.pop(pick)
            self.previous[fresh] = i
            if not fresh:
                self.old_layout = self.rows[i]["group"]
            else:
                self.fresh_count += 1
            focus = fresh and self.fresh_count % 5 in (0, 2) and self.focus[i].size > 0
            pool = self.focus[i] if focus else self.windows[i]
            queues = self.focus_queues if focus else self.queues
            index = next(queues[i], None)
            if index is None:
                queues[i] = iter(self.rng.permutation(pool))
                index = next(queues[i])
            yield int(index)


def sampler(dataset, seed=42):
    rows = json.loads((ROOT / "selection.json").read_text())
    raw = data_loader._unwrap_to_raw(dataset)
    ix = data_loader._start_indices(dataset)
    if raw is None or ix is None:
        raise RuntimeError("Expected complete episode windows")
    ep = data_loader._arrow_column(raw.hf_dataset, "episode_index")[ix]
    fr = data_loader._arrow_column(raw.hf_dataset, "frame_index")[ix]
    assert np.array_equal(np.unique(ep), np.arange(len(rows)))
    return MixedSampler(ep, fr, rows, seed)


if __name__ == "__main__":
    assert Path(pi0.__file__).resolve() == OPENPI / "src/openpi/models/pi0.py"
    base = get_config("pi05_w1_sim_v3")
    factory = InterleavedData(
        **{f.name: getattr(base.data, f.name) for f in fields(base.data)}
    )
    data = replace(
        factory,
        repo_id=REPO,
        assets=replace(
            base.data.assets, assets_dir=str(ORIGINAL / "assets"), asset_id=ASSET
        ),
    )
    model_data = data.create(base.assets_dirs, base.model)
    assert (
        model_data.use_quantile_norm
        and model_data.prompt_from_task
        and data.use_delta_joint_actions
    )
    assert base.model.action_horizon == 16
    assert (ROOT / "checkpoints/11000/train_state/manifest.ocdbt").is_file()
    data_loader.make_task_balanced_sampler = sampler
    print(
        "RTC 0..6 | source",
        ORIGINAL,
        "| cumulative train state target 16001",
        flush=True,
    )
    main(
        replace(
            base,
            data=data,
            exp_name="rcw1_pepper_mixed_rtc_5k",
            checkpoint_dir_override=str(ROOT / "checkpoints"),
            num_train_steps=16001,
            num_epochs=None,
            batch_size=int(os.environ.get("PEPPER_BATCH", "72")),
            fsdp_devices=1,
            num_workers=8,
            resume=True,
            overwrite=False,
            wandb_enabled=False,
            log_interval=20,
            save_interval=500,
            keep_period=2000,
            lr_schedule=CosineDecaySchedule(
                warmup_steps=200, peak_lr=1e-5, decay_steps=20000, decay_lr=1e-6
            ),
        )
    )
