"""Physical probe evidence and safe expert-suffix selection for recovery data."""
import numpy as np

RECOVERY_INSTRUCTION = (
    "Use the held spatula to stir the vegetables in the pan by contacting and gently pushing them "
    "with short back-and-forth strokes for at least two seconds, then return "
    "the spatula to its starting spot and both arms to their starting positions."
)


class RecoveryProbe:
    def __init__(self, foods, maximum_food_motion_m=.002):
        self.initial = {k: np.asarray(v, dtype=float).copy() for k, v in foods.items()}
        self.maximum_food_motion_m = float(maximum_food_motion_m)
        self.contact_s = 0.
        self.maximum_planar_motion_m = 0.
        self.samples = 0
        self.duration_s = 0.

    def observe(self, dt, contacted_foods, foods):
        self.samples += 1
        self.duration_s += dt
        if set(contacted_foods) & set(self.initial):
            self.contact_s += dt
        for name, initial in self.initial.items():
            self.maximum_planar_motion_m = max(self.maximum_planar_motion_m,
                float(np.linalg.norm(np.asarray(foods[name])[:2] - initial[:2])))

    def report(self):
        return {'miss_verified': bool(self.samples >= 2 and self.contact_s == 0.
                    and self.maximum_planar_motion_m < self.maximum_food_motion_m),
                'samples': self.samples, 'duration_s': self.duration_s,
                'force_contact_duration_s': self.contact_s,
                'maximum_food_planar_motion_m': self.maximum_planar_motion_m,
                'maximum_miss_food_motion_m': self.maximum_food_motion_m}


def expert_suffix_indices(mask):
    """Reject holes: action chunks must never bridge excluded perturbations."""
    mask = np.asarray(mask)
    if mask.ndim != 1 or not np.isin(mask, [0, 1]).all():
        raise ValueError('Expert supervision mask must be a one-dimensional boolean mask')
    ids = np.flatnonzero(mask)
    if len(ids) < 2 or not np.array_equal(ids, np.arange(ids[0], len(mask))):
        raise ValueError('Recovery supervision must be one contiguous expert suffix with at least two frames')
    return ids
