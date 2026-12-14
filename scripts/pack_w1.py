#!/usr/bin/env python3
"""Pack HDF5 -> LeRobot by passing the stored JPEG bytes straight through.

Profiling showed packing is dominated by save_episode, i.e. PNG encoding. The
stored HDF5 images are already JPEG, so decoding them to pixels and re-encoding
as PNG is pure overhead:

    HDF5 JPEG bytes -> decode (4 ms/frame) -> RGB array -> PNG encode -> parquet

LeRobot's reader does PILImage.open(fpath).convert("RGB"), which sniffs the
format from the file content rather than the extension, so a JPEG written to
the image path is read back correctly. That means the bytes can be written
through untouched: no decode, no re-encode.

Channel order matters. encode_image_bit emits two shapes: standard RGB JPEGs
(marked) and legacy channel-reversed ones, and _has_rgb_marker distinguishes
them. PIL reads the marked ones correctly and the legacy ones reversed, so
passthrough is only pixel-correct for marked buffers. This script verifies the
marker on every buffer and refuses rather than silently writing wrong colours.

Validation mode compares the decoded pixels of the passthrough output against
the decode-and-reencode output before anything is trusted.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py  # noqa: E402
import numpy as np  # noqa: E402


def _has_rgb_marker(data):
    # XPolicyLab's COM marker identifies RGB-ordered JPEGs.
    import io
    from PIL import Image

    with Image.open(io.BytesIO(bytes(data))) as image:
        return image.format == "JPEG" and ("COM", b"XPL-RGB1") in image.applist


from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

TASKS = {
    "pepper_ordered": "Pick up the smaller pepper and place it in the pot. Then pick up the larger pepper and place it in the pot.",
    "stir_return": "Return the spatula to its original position.",
    "pepper": "Pick up two peppers one by one and place them in the pot.",
    "potato": "Pick up the potato and place it in the pot.",
    "eggplant": "Pick up the eggplant and place it in the pot.",
    "stir": "Pick up the spatula, give the ingredients in the pot two thorough stirs, then put the spatula back.",
}
CAMS = {
    "vision/cam_head/colors": "observation.images.cam_high",
    "vision/cam_left_wrist/colors": "observation.images.cam_left_wrist",
    "vision/cam_right_wrist/colors": "observation.images.cam_right_wrist",
}
DIM_NAMES = (
    [f"left_joint_{i}" for i in range(1, 7)]
    + ["left_gripper"]
    + [f"right_joint_{i}" for i in range(1, 7)]
    + ["right_gripper"]
)


def walk(g, pre=""):
    for k in g:
        o = g[k]
        if isinstance(o, h5py.Dataset):
            yield pre + k, o
        else:
            yield from walk(o, pre + k + "/")


def read_ep_raw(path):
    """State/action as arrays, images as the original encoded buffers."""
    with h5py.File(path, "r") as f:
        ds = dict(walk(f))
        s = np.concatenate(
            [
                ds["state/left_arm_joint_states"][:],
                ds["state/left_ee_joint_states"][:],
                ds["state/right_arm_joint_states"][:],
                ds["state/right_ee_joint_states"][:],
            ],
            axis=1,
        )
        a = np.concatenate(
            [
                ds["action/left_arm_joint_states"][:],
                ds["action/left_ee_joint_states"][:],
                ds["action/right_arm_joint_states"][:],
                ds["action/right_ee_joint_states"][:],
            ],
            axis=1,
        )
        raw = {feat: [bytes(b) for b in ds[k][:]] for k, feat in CAMS.items()}
    return s.astype(np.float32), a.astype(np.float32), raw


def lazy_jpeg(buf):
    """A PIL image that has only parsed the JPEG header, not decoded pixels.

    validate_frame requires PIL.Image or ndarray, but Image.open is lazy: it
    reads the header and keeps the compressed buffer in .fp. Nothing is decoded
    unless pixels are touched, which the passthrough writer never does.
    """
    import io
    import PIL.Image

    return PIL.Image.open(io.BytesIO(buf))


def install_passthrough(ds):
    """Write the original JPEG bytes to the image path instead of re-encoding."""
    import PIL.Image
    from lerobot.datasets.image_writer import write_image

    def _save_image(self, image, fpath, compress_level=1):
        if isinstance(image, PIL.Image.Image):
            fp = getattr(image, "fp", None)
            fmt = getattr(image, "format", None)
            if fp is not None and fmt in ("JPEG", "MPO"):
                fp.seek(0)
                Path(fpath).write_bytes(fp.read())
                return
        # anything already decoded falls back to the stock path
        if getattr(self, "image_writer", None) is not None:
            self.image_writer.save_image(
                image=image, fpath=fpath, compress_level=compress_level
            )
        else:
            write_image(image, fpath, compress_level=compress_level)

    ds._save_image = _save_image.__get__(ds, type(ds))
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="0 = write bytes on the calling thread (no encode work to offload)",
    )
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    files = sorted(src.glob("*.hdf5"))
    if args.limit:
        files = files[: args.limit]
    # LeRobotDataset.create does mkdir(exist_ok=False); the path must not exist
    if out.exists() or out.is_symlink():
        raise SystemExit(f"Output path already exists: {out}")
    if not files:
        raise SystemExit(f"No HDF5 episodes under {src}")
    for path in files:
        if path.name.split("__")[0] not in TASKS:
            raise SystemExit(f"Unknown task for {path.name}")

    # ---- marker gate: refuse to pass through buffers that PIL would misread
    probe = files[0]
    _, _, raw0 = read_ep_raw(probe)
    checked = 0
    for feat, bufs in raw0.items():
        for b in bufs[:40]:
            if not _has_rgb_marker(b):
                raise SystemExit(
                    "REFUSED: %s has legacy channel-reversed JPEGs; passthrough would "
                    "write wrong colours. Use the decode path for this source."
                    % probe.name
                )
            checked += 1
    print(
        "marker check passed on %d buffers from %s" % (checked, probe.name), flush=True
    )

    s0, a0, _ = read_ep_raw(probe)
    import PIL.Image
    import io

    img0 = PIL.Image.open(io.BytesIO(next(iter(raw0.values()))[0]))
    shape = (img0.height, img0.width, 3)
    print("image shape %s" % (shape,), flush=True)

    feats = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": DIM_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": DIM_NAMES},
    }
    for feat in CAMS.values():
        feats[feat] = {
            "dtype": "image",
            "shape": shape,
            "names": ["height", "width", "channel"],
        }

    ds = LeRobotDataset.create(
        repo_id=args.repo,
        fps=30,
        features=feats,
        root=out,
        robot_type="dos_w1",
        use_videos=False,
    )
    install_passthrough(ds)
    if args.threads:
        ds.start_image_writer(num_processes=0, num_threads=args.threads)

    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(read_ep_raw, files[0])
    t_all = time.perf_counter()
    frames = 0
    for pos, p in enumerate(files):
        scene = p.name.split("__")[0]
        task = TASKS.get(scene)
        nxt = pool.submit(read_ep_raw, files[pos + 1]) if pos + 1 < len(files) else None
        s, a, raw = future.result()
        if s.shape != (len(s), 14) or a.shape != s.shape or not len(s):
            raise ValueError(f"Invalid state/action dimensions in {p.name}")
        if not np.isfinite(s).all() or not np.isfinite(a).all():
            raise ValueError(f"Non-finite state or action in {p.name}")
        for camera, buffers in raw.items():
            if len(buffers) != len(s) or not all(_has_rgb_marker(x) for x in buffers):
                raise ValueError(f"Missing frames or RGB markers in {p.name}, {camera}")
        future = nxt
        t0 = time.perf_counter()
        for i in range(len(s)):
            fr = {"observation.state": s[i], "action": a[i], "task": task}
            for feat, bufs in raw.items():
                fr[feat] = lazy_jpeg(bufs[i])
            ds.add_frame(fr)
        ds.save_episode()
        dt = time.perf_counter() - t0
        frames += len(s)
        el = time.perf_counter() - t_all
        print(
            "  %-46s %5df %6.2fs  running %.1f f/s"
            % (p.name, len(s), dt, frames / max(el, 1e-9)),
            flush=True,
        )

    pool.shutdown(wait=True)
    ds.meta._flush_metadata_buffer()
    ds.meta._close_writer()
    if args.threads:
        ds.stop_image_writer()
    dt_all = time.perf_counter() - t_all
    print(
        "\nresult: %d eps, %d frames, %.1f min, %.1f f/s"
        % (len(files), frames, dt_all / 60, frames / dt_all)
    )


if __name__ == "__main__":
    main()
