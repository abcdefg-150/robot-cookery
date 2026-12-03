"""Trim empty cells from the conservative G2 finger sphere cover.

The old cover filled each finger's entire AABB, including empty space around
its narrow tip. Cells are removed only when a separating hull plane proves
that the complete cell lies outside the physical mesh's convex hull.
"""
from pathlib import Path
import argparse
import json
import shutil
import hashlib
import numpy as np
import trimesh
import yaml
from scipy.spatial import ConvexHull, cKDTree

ROOT=Path(__file__).resolve().parents[1]


def trim_cover(mesh, spheres):
    low,high=mesh.bounds
    half=(high-low)/np.maximum(1,np.ceil((high-low)/.012).astype(int))/2
    equations=ConvexHull(mesh.vertices).equations
    centers=np.asarray([x['center'] for x in spheres])
    radii=np.asarray([x['radius'] for x in spheres])
    if not np.allclose(radii,np.linalg.norm(half)):
        raise ValueError('Expected the original conservative 12 mm AABB-cell cover')
    separated=np.any(centers@equations[:,:3].T+equations[:,3]>
                     np.abs(equations[:,:3])@half+1e-9,axis=1)
    kept=[x for x,remove in zip(spheres,separated) if not remove]
    # Every surface vertex must remain covered, in addition to the analytic
    # cell/hull separation proof that protects the complete solid volume.
    distance=cKDTree([x['center'] for x in kept]).query(mesh.vertices)[0]
    maximum=float(np.max(distance-radii[0]))
    if maximum>1e-8:raise RuntimeError('Trimmed spheres fail mesh-vertex coverage')
    return kept,{'original_spheres':len(spheres),'retained_spheres':len(kept),
        'sphere_radius_m':float(radii[0]),'maximum_vertex_distance_minus_radius_m':maximum,
        'volume_cover_proof':'Every removed AABB cell is wholly outside at least one convex-hull halfspace; all retained cells keep their full circumscribed sphere.',
        'mesh_sha256':hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest()}


def prepare(destination):
    source=ROOT/'assets/embodiments/w1-g2-black-real-v2'
    if destination.exists():raise FileExistsError(destination)
    shutil.copytree(source,destination)
    content=yaml.safe_load((source/'collision_spheres.yml').read_text())
    reports={}
    for name in ('g2_left_link','g2_right_link'):
        mesh=trimesh.load(ROOT/f'w1_urdf/meshes/{name}.STL',force='mesh')
        content['collision_spheres'][name],reports[name]=trim_cover(mesh,content['collision_spheres'][name])
    (destination/'collision_spheres.yml').write_text(yaml.safe_dump(content,sort_keys=False))
    template=(source/'curobo_tmp.yml').read_text().replace('w1-g2-black-real-v2',destination.name)
    (destination/'curobo_tmp.yml').write_text(template)
    (destination/'curobo.yml').write_text(template.replace('${ASSETS_PATH}',str(ROOT)))
    (destination/'collision_cover_validation.json').write_text(json.dumps({'status':'passed','links':reports,
        'physical_mesh_modified':False,'collision_sphere_buffer_modified':False},indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'assets/embodiments/w1-g2-black-diagonal-v14')
    prepare(p.parse_args().output)
