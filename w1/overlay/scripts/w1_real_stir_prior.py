"""Retarget measured relative wrist rotation without guessing real blade pitch."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPORTED_FROM_VIRTUAL = Rotation.from_euler('x', -np.pi/2).as_matrix()


def _rotation_matrix(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (3,3) or not np.isfinite(value).all()
            or not np.allclose(value.T@value,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(value),1.,atol=1e-5)):
        raise ValueError('Expected a finite proper rotation matrix')
    return value


def retarget_rotation(tool_reference, tcp_from_tool, relative_reported_xyzw, maximum_deg=6.):
    """Map a real reported-TCP body rotation into the held simulated tool.

    R_reported @ C = R_virtual. For a body increment D, the increment in
    virtual TCP axes is C.T @ D @ C. The actual sim grasp supplies TCP<-tool.
    This transfers the measured wrist change; it does not calibrate real
    tool inclination or copy real robot joint commands.
    """
    reference = _rotation_matrix(tool_reference)
    held = _rotation_matrix(tcp_from_tool)
    q = np.asarray(relative_reported_xyzw,dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1e-4:
        raise ValueError('Expected a normalized finite xyzw quaternion')
    if not np.isfinite(maximum_deg) or not 0.<maximum_deg<=10.:
        raise ValueError('Relative wrist prior must be bounded to at most ten degrees')
    vector = Rotation.from_quat(q).as_rotvec()
    angle = np.linalg.norm(vector)
    vector *= min(1.,np.deg2rad(maximum_deg)/max(angle,1e-12))
    c = REPORTED_FROM_VIRTUAL
    increment = c.T@Rotation.from_rotvec(vector).as_matrix()@c
    return reference@held.T@increment@held


class RealStirPrior:
    def __init__(self,path,episode='episode_0050',template_index=0):
        self.path = Path(path)
        source = json.loads(self.path.read_text())
        if source.get('schema')!='w1_real_stir_pose_prior_v1' or source.get('supervision_source')!='slave_feedback_only':
            raise ValueError('Real stirring prior must come from reviewed slave feedback')
        candidates = [t for t in source['templates'] if t['episode']==episode]
        self.template = candidates[int(template_index)]
        self.phase = np.asarray(self.template['phase'])
        if (not np.isfinite(self.phase).all() or np.any(np.diff(self.phase)<=0)
                or self.phase[0]!=0. or self.phase[-1]!=1.):
            raise ValueError('Expected strictly increasing cycle phase from zero to one')
        self.rotations = Slerp(self.phase,Rotation.from_quat(self.template['relative_tcp_quat_xyzw']))

    def relative_quaternion(self,phase):
        if not np.isfinite(phase) or not 0.<=phase<=1.:
            raise ValueError('Phase outside recorded cycle')
        return self.rotations(float(phase)).as_quat()

    def provenance(self):
        return {k:self.template[k] for k in ('episode','interval_s','source_feedback_sha256',
                                           'reference_kind','reference_phase','maximum_relative_rotation_deg')}
