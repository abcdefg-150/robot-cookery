"""Configuration and wire contract shared by independently run processes."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIRE = {
    "version": "w1-eval-v2",
    "action_dim": 14,
    "action_horizon": 16,
    "joint_unit": "rad",
    "state_gripper_max_m": 0.072,
    "action_gripper_max_m": 0.0479,
    "joint_actions": "absolute_after_server_transforms",
    "control_hz": 30,
    "physics_hz": 250,
    "rtc_modes": ["none", "prefix", "overlap"],
    "max_prefix_steps": 6,
}


def profiles(path=None):
    value = json.loads(Path(path or ROOT / "profiles.json").read_text())
    if not isinstance(value.get("models"), dict) or not isinstance(
        value.get("tasks"), dict
    ):
        raise ValueError("Profiles must contain models and tasks objects")
    return value


def validate_schedule(horizon, execute, delay, mode):
    if mode not in WIRE["rtc_modes"]:
        raise ValueError("Unknown RTC mode: " + str(mode))
    if not 1 <= execute <= horizon:
        raise ValueError("execute_steps must be within the model horizon")
    if mode == "none" and delay:
        raise ValueError("RTC none requires delay_steps=0")
    if not 0 <= delay <= 6 or execute + delay > horizon or delay > execute:
        raise ValueError("Committed delay must be 0–6 and fit after execute_steps")


def request_prefix(observation, mode):
    import numpy as np

    has_prefix = "rtc_prefix_actions" in observation
    has_overlap = "rtc_overlap_actions" in observation
    if has_prefix and has_overlap:
        raise ValueError("Do not mix prefix and overlap request fields")
    if mode == "none":
        if has_prefix or has_overlap or "rtc_delay_steps" in observation:
            raise ValueError("This server runs without RTC")
        return None
    if mode == "prefix":
        if has_overlap or "rtc_delay_steps" in observation:
            raise ValueError("This server expects rtc_prefix_actions")
        prefix = observation.get("rtc_prefix_actions")
    else:
        if has_prefix:
            raise ValueError("This server expects overlap + delay fields")
        overlap = observation.get("rtc_overlap_actions")
        if overlap is None:
            if "rtc_delay_steps" in observation:
                raise ValueError("Delay without overlap")
            return None
        count = observation.get("rtc_delay_steps")
        if not isinstance(count, int) or not 0 <= count <= 6:
            raise ValueError("Overlap delay must be an integer in 0–6")
        overlap = np.asarray(overlap, dtype=np.float32)
        if (
            overlap.ndim != 2
            or overlap.shape[1] != 14
            or count > len(overlap)
            or not np.isfinite(overlap).all()
        ):
            raise ValueError("Invalid overlap array")
        prefix = overlap[:count]
    if prefix is None:
        return None
    prefix = np.asarray(prefix, dtype=np.float32)
    if (
        prefix.ndim != 2
        or prefix.shape[1] != 14
        or len(prefix) > 6
        or not np.isfinite(prefix).all()
    ):
        raise ValueError("Invalid physical action prefix")
    return prefix.copy()


def checked_actions(actions, prefix=None, horizon=16):
    import numpy as np

    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (horizon, 14) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite ({horizon},14) actions; got {actions.shape}")
    if prefix is not None and len(prefix):
        prefix = np.asarray(prefix, dtype=np.float32)
        error = float(np.max(abs(actions[: len(prefix)] - prefix)))
        if error > 1e-5:
            raise ValueError(
                f"RTC prefix mismatch ({error:.9g}); refusing to patch the output"
            )
    return actions.copy()


def parse_seeds(text):
    seeds = []
    for entry in text.split(","):
        if ":" in entry:
            start, stop = map(int, entry.split(":"))
            if stop <= start:
                raise ValueError("Seed ranges use start:stop with stop excluded")
            seeds.extend(range(start, stop))
        else:
            seeds.append(int(entry))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and unique")
    return seeds


def latency_trace(path):
    import math

    value = json.loads(Path(path).read_text())
    if isinstance(value, dict) and "latency_ms" in value:
        values = [math.ceil(float(ms) * 30 / 1000) for ms in value["latency_ms"]]
    else:
        values = value.get("delay_steps") if isinstance(value, dict) else value
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(n, int) or not 0 <= n <= 6 for n in values)
    ):
        raise ValueError(
            "Latency trace must contain 0–6 control-step delays (training range). Milliseconds are rounded up at 30 Hz."
        )
    return values


def timing_summary(timings):
    if not timings:
        return {}
    import numpy as np

    def stats(values):
        return {
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }

    totals = [1000 * t["total_s"] for t in timings]
    server = [t.get("server_timing", {}).get("infer_ms") for t in timings]
    server = [x for x in server if x is not None]
    waits = [
        1000 * t["post_prefix_wait_s"] for t in timings if "post_prefix_wait_s" in t
    ]
    return {
        "requests": len(timings),
        "total_request_ms": stats(totals),
        "encode_ms": stats([1000 * t["encode_s"] for t in timings]),
        "round_trip_ms": stats([1000 * t["round_trip_s"] for t in timings]),
        "server_processing_ms": stats(server) if server else None,
        "request_bytes": stats([t["request_bytes"] for t in timings]),
        "post_commit_wait_ms": stats(waits) if waits else None,
        "nominal_replan_period_ms_8_steps": 1000 * 8 / 30,
        "nominal_commit_budget_ms_4_steps": 1000 * 4 / 30,
    }


def json_default(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n"
    )
