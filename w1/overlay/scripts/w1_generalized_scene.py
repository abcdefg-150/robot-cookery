"""Deterministic W1 scene variation and reachability-aware food assignment."""
import itertools
import numpy as np


def aabb_outside_cylinder(points, center, radius):
    """Conservative XY rejection only; never skips a box touching the bowl."""
    xy=np.asarray(points)[...,:2]-np.asarray(center)[:2]
    low=xy.min(axis=-2);high=xy.max(axis=-2)
    nearest=np.maximum(np.maximum(low,-high),0.)
    return np.linalg.norm(nearest,axis=-1)>radius


FOOD_ORDER=('green_pepper','small_pepper','potato','eggplant')
LEGACY_OWNER={'green_pepper':'left','eggplant':'left','small_pepper':'right','potato':'right'}
PROFILES=(
    {'id':'reference_dark','background':'dark','pan_yaw':0.,'sources':{}},
    {'id':'peppers_exchanged','background':'whiteboard','pan_yaw':0.,
     'sources':{'green_pepper':'small_pepper','small_pepper':'green_pepper'}},
    {'id':'handle_front','background':'whiteboard','pan_yaw':float(np.pi),'sources':{}},
    {'id':'potato_eggplant_exchanged','background':'whiteboard','pan_yaw':float(np.pi),
     'sources':{'potato':'eggplant','eggplant':'potato'}},
    {'id':'right_three','background':'whiteboard','pan_yaw':0.,'sources':{},
     'positions':{'potato':[-.39,-.20],'green_pepper':[.455,.055],
                  'small_pepper':[.40,-.11],'eggplant':[.49,-.22]}},
)


def sample_scene(seed,settings=None):
    settings=settings or {};rng=np.random.default_rng(np.random.SeedSequence([int(seed),8128]))
    profile=PROFILES[int(settings.get('profile_index',seed%len(PROFILES)))]
    jitter=float(settings.get('food_position_jitter_m',.004))
    yaw=float(settings.get('food_yaw_jitter_rad',.035))
    return {**profile,'seed':int(seed),'profile_index':PROFILES.index(profile),
            'food_jitter_xy':{k:rng.uniform(-jitter,jitter,2).tolist() for k in FOOD_ORDER},
            'food_yaw':{k:float(rng.uniform(-yaw,yaw)) for k in FOOD_ORDER},
            'light_scale':float(settings.get('light_scale',.45)*rng.uniform(.90,1.10)),
            'light_color_gain':rng.uniform(.97,1.03,3).tolist(),
            'source_basis':'Data3-inspired approximate layout templates, not calibrated object-pose replay',
            'real_reference_archive_sha256':'87b0832f78cb08102e453f70baa067726541204066d23f3dbc316a5899ba907a',
            'source_episodes':['episode_0040','episode_0043','episode_0049','episode_0050','episode_0052']}


def choose_assignment(positions,feasible):
    """Choose from genuinely feasible grasps; prefer the nearby arm over balance."""
    kinds=list(positions);best=None
    for choices in itertools.product(('left','right'),repeat=len(kinds)):
        if any(not feasible.get((kind,side),False) for kind,side in zip(kinds,choices)):continue
        cost=0.
        for kind,side in zip(kinds,choices):
            base=np.array([-.30 if side=='left' else .30,-.45])
            p=np.asarray(positions[kind]);cost+=float(np.sum((p-base)**2))
            if (side=='left' and p[0]>.10) or (side=='right' and p[0]<-.10):cost+=1.
        cost+=.005*(choices.count('left')-choices.count('right'))**2
        if best is None or cost<best[0]:best=(cost,dict(zip(kinds,choices)))
    if best is None:raise RuntimeError('No reachable arm assignment for all four vegetables')
    return best[1],best[0]


def collision_surface_samples(meshes,max_edge_m=.003,voxel_m=.002):
    """Sample the actual convex collision parts, including their face interiors.

    Global hull vertices omit neck/face points where a long tool crosses a
    bowl rim. Keep every part vertex in addition to voxel-thinned samples.
    """
    import trimesh
    original=[];dense=[]
    for mesh in meshes:
        original.append(np.asarray(mesh.vertices))
        vertices,_=trimesh.remesh.subdivide_to_size(mesh.vertices,mesh.faces,max_edge=max_edge_m,max_iter=7)
        dense.append(vertices)
    values=np.concatenate(dense)
    _,indices=np.unique(np.rint(values/voxel_m).astype(np.int64),axis=0,return_index=True)
    return np.unique(np.round(np.concatenate([values[np.sort(indices)],*original]),7),axis=0)


def handle_clearance(spheres,pan_pose,center,half_size):
    """Conservative sphere/OBB distance for the physical pan handle."""
    points=(spheres[...,:3]-pan_pose[:3,3])@pan_pose[:3,:3]-center
    outside=np.maximum(abs(points)-half_size,0)
    signed=np.linalg.norm(outside,axis=-1)+np.minimum(np.max(abs(points)-half_size,axis=-1),0)
    return float(np.min(signed-spheres[...,3]))


def box_parts_intersect_handle(tool_poses,part_centers,part_halves,pan_pose,handle_center,handle_half,margin=.002):
    """All 15 separating axes for each transformed tool-part box vs handle."""
    tool_poses=np.asarray(tool_poses);rotation=pan_pose[:3,:3].T@tool_poses[:,:3,:3]
    centers=np.asarray(part_centers)@tool_poses[:,:3,:3].transpose(0,2,1)+tool_poses[:,None,:3,3]
    origin=pan_pose[:3,3]+pan_pose[:3,:3]@handle_center
    t=(centers-origin)@pan_pose[:3,:3]
    a=np.asarray(handle_half)+margin;b=np.asarray(part_halves)+margin
    absolute=abs(rotation)+1e-9
    separated=np.any(abs(t)>a+np.einsum('nij,pj->npi',absolute,b),axis=-1)
    separated|=np.any(abs(np.einsum('npi,nij->npj',t,rotation))>np.einsum('i,nij->nj',a,absolute)[:,None,:]+b,axis=-1)
    for i in range(3):
        i1=(i+1)%3;i2=(i+2)%3
        for j in range(3):
            j1=(j+1)%3;j2=(j+2)%3
            projected=abs(t[:,:,i2]*rotation[:,None,i1,j]-t[:,:,i1]*rotation[:,None,i2,j])
            bound=(a[i1]*absolute[:,None,i2,j]+a[i2]*absolute[:,None,i1,j]+
                   b[None,:,j1]*absolute[:,None,i,j2]+b[None,:,j2]*absolute[:,None,i,j1])
            separated|=projected>bound
    return bool(np.any(~separated))
