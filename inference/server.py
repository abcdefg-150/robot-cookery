#!/usr/bin/env python3
"""Persistent W1/OpenPI policy service. Start and stop this on the remote host."""

import argparse
import asyncio
from dataclasses import replace
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
import uuid

from eval_common import WIRE, checked_actions, profiles, request_prefix


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/profiles.example.json",
    )
    parser.add_argument("--profile", default="stir_full")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--step",
        help="Explicit step, or latest complete step in this checkpoint branch",
    )
    parser.add_argument("--asset-id")
    parser.add_argument(
        "--source", type=Path, help="Directory containing the openpi Python package"
    )
    parser.add_argument("--train-config")
    parser.add_argument("--rtc", choices=["none", "prefix", "overlap"])
    parser.add_argument(
        "--backend",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Explicit inference backend; never automatically falls back to CPU",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument(
        "--openpi-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--client-source", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    registry = profiles(args.profiles)
    if args.list:
        for name, profile in registry["models"].items():
            print(name, json.dumps(profile, ensure_ascii=False))
        return args, None
    if args.profile not in registry["models"]:
        parser.error("Unknown profile; add it to profiles.json or choose --list")
    settings = dict(registry["models"][args.profile])
    for key, value in [
        ("checkpoint", args.checkpoint),
        ("asset_id", args.asset_id),
        ("source", args.source),
        ("train_config", args.train_config),
        ("rtc", args.rtc),
    ]:
        if value is not None:
            settings[key] = str(value)
    if not 1 <= args.port <= 65535 or args.cpu_threads < 1:
        parser.error("Invalid port or thread count")
    if args.sampling_steps is not None and args.sampling_steps < 1:
        parser.error("--sampling-steps must be positive")
    return args, settings


def select_checkpoint(settings, step):
    path = Path(settings["checkpoint"]).expanduser().resolve()

    def complete(candidate):
        return (
            (candidate / "_CHECKPOINT_METADATA").is_file()
            and (candidate / "params/manifest.ocdbt").is_file()
            and any((candidate / "assets").glob("*/norm_stats.json"))
        )

    if step == "latest":
        choices = [
            p
            for p in path.parent.iterdir()
            if p.is_dir() and p.name.isdigit() and complete(p)
        ]
        if not choices:
            raise RuntimeError("No complete checkpoint in " + str(path.parent))
        path = max(choices, key=lambda p: int(p.name))
    elif step is not None:
        path = path.parent / str(int(step))
    if not complete(path):
        raise RuntimeError(
            "Incomplete checkpoint: "
            + str(path)
            + ". Supply --checkpoint or --step explicitly."
        )
    return path


def load_policy(args, settings):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if args.backend == "cuda" else ""
    os.environ["JAX_PLATFORMS"] = args.backend
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    if args.backend == "cpu" and hasattr(os, "sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cores[-min(args.cpu_threads, len(cores)) :])
    source = Path(settings["source"]).expanduser().resolve()
    client_source = (
        args.client_source or args.openpi_root / "packages/openpi-client/src"
    )
    if not (source / "openpi/policies/policy.py").is_file():
        raise RuntimeError("OpenPI source missing: " + str(source))
    checkpoint = select_checkpoint(settings, args.step)
    norm_files = list((checkpoint / "assets").glob("*/norm_stats.json"))
    asset_id = settings["asset_id"]
    if asset_id == "auto":
        if len(norm_files) != 1:
            raise RuntimeError("Multiple normalization assets; specify --asset-id")
        asset_id = norm_files[0].parent.name
    norm = checkpoint / "assets" / asset_id / "norm_stats.json"
    if not norm.is_file():
        raise RuntimeError("Normalization asset not found: " + str(norm))
    sys.path[:0] = [str(source), str(client_source.resolve())]
    os.chdir(args.openpi_root)
    import jax
    from openpi.training.config import get_config
    from openpi.policies.policy import Policy
    from openpi.models.pi0 import Pi0
    from openpi.policies.policy_config import create_trained_policy

    policy_source = Path(inspect.getfile(Policy)).resolve()
    if not policy_source.is_relative_to(source):
        raise RuntimeError("Wrong OpenPI module imported: " + str(policy_source))
    if settings["rtc"] != "none":
        if (
            "rtc_prefix_actions" not in inspect.getsource(Policy.infer)
            or "action_prefix" not in inspect.signature(Pi0.sample_actions).parameters
        ):
            raise RuntimeError(
                "Selected source lacks RTC prefix sampling; supply a compatible --source"
            )
    config = get_config(settings["train_config"])
    config = replace(
        config,
        data=replace(
            config.data,
            repo_id=asset_id,
            assets=replace(
                config.data.assets,
                assets_dir=str(checkpoint / "assets"),
                asset_id=asset_id,
            ),
        ),
    )
    data = config.data.create(config.assets_dirs, config.model)
    if (
        config.model.action_horizon != 16
        or not data.use_quantile_norm
        or not config.data.use_delta_joint_actions
    ):
        raise RuntimeError(
            "Expected W1 horizon 16, quantile normalization and delta-joint training transforms"
        )
    kwargs = {} if args.sampling_steps is None else {"num_steps": args.sampling_steps}
    policy = create_trained_policy(config, checkpoint, sample_kwargs=kwargs)
    policy._rng = jax.random.key(args.model_seed)
    default_steps = inspect.signature(policy._model.sample_actions).parameters.get(
        "num_steps"
    )
    metadata = {
        **policy.metadata,
        "wire_contract": WIRE,
        "server_id": uuid.uuid4().hex,
        "profile": args.profile,
        "checkpoint": str(checkpoint),
        "asset_id": asset_id,
        "norm_sha256": hashlib.sha256(norm.read_bytes()).hexdigest(),
        "policy_source": str(policy_source),
        "policy_source_sha256": hashlib.sha256(policy_source.read_bytes()).hexdigest(),
        "rtc": settings["rtc"],
        "rtc_implementation": "prefix_sampler"
        if settings["rtc"] != "none"
        else "disabled",
        "overlap_adapter": settings["rtc"] == "overlap",
        "backend": args.backend,
        "gpu": args.gpu if args.backend == "cuda" else None,
        "prompts": settings.get("prompts", {}),
        "recommended_tasks": settings.get("recommended_tasks", []),
        "sampling_steps": args.sampling_steps
        if args.sampling_steps is not None
        else default_steps.default
        if default_steps
        else None,
        "default_model_seed": args.model_seed,
        "persistent": True,
        "process_pid": os.getpid(),
        "image_encodings": ["raw", "png", "jpeg"],
        "devices": [str(d) for d in jax.devices()],
    }
    return policy, metadata


class PolicyService:
    def __init__(self, policy, metadata, inference_runner=None):
        self.policy = policy
        self.metadata = metadata
        self.busy = False
        self.inference_runner = inference_runner or asyncio.to_thread

    def infer(self, observation):
        import numpy as np

        data = dict(observation)
        data.pop("__task__", None)
        encoding = data.pop("__image_encoding__", "raw")
        if encoding not in ["raw", "png", "jpeg"]:
            raise ValueError("Unknown image encoding")
        for key in [
            "observation/image",
            "observation/left_wrist_image",
            "observation/right_wrist_image",
        ]:
            image = data[key]
            if encoding != "raw":
                import cv2

                image = cv2.imdecode(
                    np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if image is None:
                    raise ValueError("Invalid compressed camera frame")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
            ):
                raise ValueError("Camera input must decode to uint8 RGB HWC")
            data[key] = image
        if not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
            raise ValueError("A nonempty prompt is required")
        if (
            np.asarray(data.get("observation/state")).shape != (14,)
            or not np.isfinite(data["observation/state"]).all()
        ):
            raise ValueError("A 14-D measured state is required")
        prefix = request_prefix(data, self.metadata["rtc"])
        for field in ["rtc_prefix_actions", "rtc_overlap_actions", "rtc_delay_steps"]:
            data.pop(field, None)
        if prefix is not None and len(prefix):
            data["rtc_prefix_actions"] = prefix
        result = self.policy.infer(data)
        result["actions"] = checked_actions(result["actions"], prefix)
        return result

    async def handler(self, websocket):
        from openpi_client import msgpack_numpy

        if self.busy:
            await websocket.send(
                "This policy is serving another evaluation. Retry after that client disconnects."
            )
            await websocket.close(code=1013)
            return
        self.busy = True
        packer = msgpack_numpy.Packer()
        try:
            await websocket.send(packer.pack(self.metadata))
            async for message in websocket:
                request = msgpack_numpy.unpackb(message)
                if request.get("__command__") == "reset":
                    import jax

                    seed = int(request.get("seed", 0))
                    self.policy._rng = jax.random.key(seed)
                    await websocket.send(
                        packer.pack({"reset": True, "model_seed": seed})
                    )
                    continue
                started = time.monotonic()
                response = await self.inference_runner(self.infer, request)
                response["server_timing"] = {
                    "infer_ms": 1000 * (time.monotonic() - started)
                }
                await websocket.send(packer.pack(response))
        except Exception:
            logging.exception(
                "Evaluation connection ended with an error; policy remains loaded"
            )
            try:
                logging.exception("Inference failed")
                await websocket.send("Inference failed")
                await websocket.close(code=1011)
            except Exception:
                pass
        finally:
            self.busy = False
            logging.info(
                "Client disconnected; persistent policy is ready for another evaluation"
            )


def main():
    args, settings = arguments()
    if settings is None:
        return
    if args.dry_run:
        print(
            json.dumps(
                {
                    "settings": settings,
                    "backend": args.backend,
                    "port": args.port,
                    "persistent": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    logging.basicConfig(level=logging.INFO)
    print(
        f"Loading {args.profile}; requested backend={args.backend}, physical GPU={args.gpu if args.backend == 'cuda' else None}; no automatic CPU fallback.",
        flush=True,
    )
    policy, metadata = load_policy(args, settings)
    print("POLICY_READY " + json.dumps(metadata, ensure_ascii=False), flush=True)
    service = PolicyService(policy, metadata)

    async def serve():
        from websockets.asyncio.server import serve

        async with serve(
            service.handler,
            args.host,
            args.port,
            compression=None,
            max_size=None,
            ping_timeout=None,
        ):
            print(
                f"Listening on ws://{args.host}:{args.port}; Ctrl+C stops the service.",
                flush=True,
            )
            await asyncio.Future()

    asyncio.run(serve())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Policy service stopped.")
