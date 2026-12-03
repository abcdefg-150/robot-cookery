"""Measure individual stirring attempts in a W1 native episode (including failed episodes)."""
import argparse
from itertools import chain, groupby
import json
import math
from pathlib import Path

FOODS = ("green_pepper", "eggplant", "potato", "small_pepper")
STROKES = {"STIR_PUSH", "STIR_REVERSE"}


def summarize_episode(folder):
    attempts = []
    pending_miss = None
    adjusted = False
    with (folder / "extra/ground_truth.jsonl").open() as stream:
        rows = (json.loads(line) for line in stream)
        for phase, group in groupby(rows, key=lambda row: row["fsm_state"]):
            if phase not in STROKES:
                if pending_miss is not None and phase in {"STIR_RECOVERY_ADJUST", "STIR_REPOSITION"}:
                    adjusted = True
                continue
            first = next(group)
            peak = dict.fromkeys(FOODS, 0.)
            contacted = set()
            for row in chain([first], group):
                for food in FOODS:
                    key = food + "_pose"
                    d = math.dist(row["poses"][key][:2], first["poses"][key][:2])
                    peak[food] = max(d, peak[food])
                for event in row["contacts"]:
                    bodies = set(event["bodies"])
                    if "spatula" in bodies and event["impulse_Ns"] > 1e-7:
                        contacted.update(bodies.intersection(FOODS))
            pushed = any(peak[food] >= .005 for food in contacted)
            record = dict(phase=phase, start=first["timestamp"], end=row["timestamp"],
                          sampled_contacts=sorted(contacted), peak_xy_m=peak,
                          recovered_from_attempt=None)
            if pushed and adjusted and pending_miss is not None and attempts[pending_miss]["phase"] == phase:
                record["recovered_from_attempt"] = pending_miss
            attempts.append(record)
            pending_miss = len(attempts) - 1 if not contacted else None
            adjusted = False
    return attempts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_episode(args.episode), indent=2))
