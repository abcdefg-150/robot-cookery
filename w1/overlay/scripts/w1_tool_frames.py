"""Metric spatula work frames and conservative planar push geometry."""
import numpy as np
from scipy.spatial.transform import Rotation


def tool_frames(metadata):
    """X: blade centre toward its lip; Z: orthogonalized working-face normal."""
    x = np.asarray(metadata['blade_tip'],dtype=float)-np.asarray(metadata['blade_center'],dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all() or np.linalg.norm(x)<1e-8:
        raise ValueError('Blade work direction needs distinct finite centre and tip points')
    x /= np.linalg.norm(x)
    z = np.asarray(metadata['working_face_normal_tool_local'], dtype=float)
    z = z - x * (z @ x)
    if not np.isfinite(z).all() or np.linalg.norm(z) < 1e-8:
        raise ValueError('Working-face normal must be transverse to the tool shaft')
    z /= np.linalg.norm(z)
    rotation = np.column_stack([x, np.cross(z, x), z])
    result = {}
    for name, key in [('spatula_work', 'blade_center'), ('spatula_tip', 'blade_tip')]:
        offset = np.asarray(metadata[key], dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError('Expected a finite metric tool-frame origin')
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = offset
        result[name] = matrix
    return result


def frame_poses(world_from_tool, frames):
    result = {}
    for name, tool_from_frame in frames.items():
        matrix = np.asarray(world_from_tool) @ tool_from_frame
        xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
        result[name + '_pose'] = np.r_[matrix[:3, 3], xyzw[[3, 0, 1, 2]]].tolist()
    return result


def bounded_push_distance(start, direction, food_hulls, pan_center, safe_radius,
                          requested, blade_half_width=.040, blade_front_reach=.035):
    """Shorten a stroke if a food hull in its corridor would approach the rim.

    This is a translation envelope, not a prediction of contact dynamics.
    Physical contacts, containment and motion still require independent checks.
    """
    start = np.asarray(start, dtype=float)[:2]
    axis = np.asarray(direction, dtype=float)[:2].copy()
    axis /= np.linalg.norm(axis)
    lateral = np.array([-axis[1], axis[0]])
    center = np.asarray(pan_center, dtype=float)[:2]
    if not np.isfinite(requested) or requested <= 0 or safe_radius <= 0:
        raise ValueError('Expected positive finite stroke and pan radius')
    allowed = float(requested)
    guarded = []
    for name, hull in food_hulls.items():
        hull = np.asarray(hull, dtype=float)[:, :2]
        along = (hull - start) @ axis
        cross = (hull - start) @ lateral
        if (along.max() < -.005 or along.min() > requested + blade_front_reach + .002
                or cross.min() > blade_half_width or cross.max() < -blade_half_width):
            continue
        delta = hull - center
        # Positive ray-circle distance for every point of the observed hull.
        b = delta @ axis
        disc = b*b + safe_radius**2 - np.sum(delta*delta, axis=1)
        room = float(np.min(-b + np.sqrt(np.maximum(0., disc))))
        if np.any(np.linalg.norm(delta, axis=1) > safe_radius):
            # Do not push an already wall-adjacent food further outward.
            outside = np.linalg.norm(delta, axis=1) > safe_radius
            if np.any(b[outside] > 0): room = 0.
        # Travel before the leading blade can reach this hull is free space,
        # not a translation of the food. Stop short if the hull has no room.
        gap = max(0., float(along.min()) - blade_front_reach)
        if room <= 0.: gap = max(0., gap - .002)
        allowed = min(allowed, gap + max(0., room))
        guarded.append(name)
    return allowed, guarded
