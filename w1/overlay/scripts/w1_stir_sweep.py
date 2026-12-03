"""Anchored stirring lanes; targets never accumulate feedback-position drift."""
import numpy as np


def sweep_frame(anchor, heading, pan_center):
    anchor=np.asarray(anchor,dtype=float).copy()
    forward=np.array([np.cos(heading),np.sin(heading),0.])
    lateral=np.array([-forward[1],forward[0],0.])
    if np.dot(np.asarray(pan_center)[:2]-anchor[:2],lateral[:2])<0:lateral=-lateral
    return anchor,forward,lateral


def sweep_targets(anchor,forward,lateral,half_span,lane,height):
    if not .020<=half_span<=.040 or not 0.<=lane<=.035:
        raise ValueError('Sweep span/lane outside bounded stirring workspace')
    center=np.asarray(anchor)-.005*np.asarray(forward)+lane*np.asarray(lateral)
    positive=center+half_span*np.asarray(forward)
    negative=center-half_span*np.asarray(forward)
    positive[2]=negative[2]=height
    return positive,negative


def inward_cross_targets(anchor,forward,lateral,half_span,lane,height):
    """At the near endpoint, sweep inward instead of advancing toward the far wall."""
    _,near=sweep_targets(anchor,forward,lateral,half_span,0.,height)
    if not 0.<lane<=.035:
        raise ValueError('Cross stroke requires a positive bounded inward offset')
    return near+lane*np.asarray(lateral),near
