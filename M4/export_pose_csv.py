"""
Stage C.1 — Export per-jersey per-frame pose CSV for UE consumption.

Reads Reconstruction/pose/<M>_<Q>_world.npz produced by lift_pose_to_world.py.
For each jersey, writes Reconstruction/export/<M>_<Q>/pose/<jersey>.csv with:

    frame, t_s, present,
    pelvis_x, pelvis_y, pelvis_z,    # world meters
    root_yaw,                         # court-frame yaw degrees
    orient_x, orient_y, orient_z,    # SMPL global orient axis-angle
    j01_x, j01_y, j01_z, ..., j23_x, j23_y, j23_z  # SMPL body pose (23 joints * axis-angle)

Total 23*3 + 3 orient + 3 pelvis + 1 yaw = 76 numeric cols. The UE side reads
this CSV and uses UPoseableMeshComponent::SetBoneRotationByName per joint.

SMPL joint order (index 1-23 for body_pose):
    1  left_hip         13 left_collar
    2  right_hip        14 right_collar
    3  spine1           15 head
    4  left_knee        16 left_shoulder
    5  right_knee       17 right_shoulder
    6  spine2           18 left_elbow
    7  left_ankle       19 right_elbow
    8  right_ankle      20 left_wrist
    9  spine3           21 right_wrist
    10 left_foot        22 left_hand
    11 right_foot       23 right_hand
    12 neck
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, argparse, numpy as np, pandas as pd

PROJ = PROJECT_ROOT
FPS  = 30.0

SMPL_JOINT_NAMES = [
    'left_hip','right_hip','spine1','left_knee','right_knee','spine2',
    'left_ankle','right_ankle','spine3','left_foot','right_foot','neck',
    'left_collar','right_collar','head','left_shoulder','right_shoulder',
    'left_elbow','right_elbow','left_wrist','right_wrist','left_hand','right_hand',
]
assert len(SMPL_JOINT_NAMES) == 23

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--src', default='world_smooth_sam30',
                    help='basename in Reconstruction/pose/, e.g. world, world_smooth, world_smooth_sam30')
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    npz = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_{args.src}.npz', allow_pickle=True)
    jerseys = [str(x) for x in npz['jerseys']]
    fmin, fmax = npz['frame_range']
    print(f'jerseys: {jerseys}   frames {fmin}..{fmax}')

    out_dir = f'{PROJ}/Reconstruction/export/{M}_{Q}/pose'
    os.makedirs(out_dir, exist_ok=True)

    cols = ['frame','t_s','present',
            'pelvis_x','pelvis_y','pelvis_z','root_yaw',
            'orient_x','orient_y','orient_z']
    for name in SMPL_JOINT_NAMES:
        cols += [f'{name}_x', f'{name}_y', f'{name}_z']

    for j in jerseys:
        frames  = npz[f'{j}/frames']
        present = npz[f'{j}/present']
        body_aa = npz[f'{j}/body_pose_axisangle']   # (N, 23, 3)
        orient_aa = npz[f'{j}/global_orient_axisangle']  # (N, 3)
        pelvis = npz[f'{j}/pelvis_world_m']         # (N, 3)
        yaw    = npz[f'{j}/yaw_court_deg']          # (N,)

        n = len(frames)
        rows = []
        for i in range(n):
            row = {
                'frame':    int(frames[i]),
                't_s':      (int(frames[i]) - int(fmin)) / FPS,
                'present':  int(bool(present[i])),
                'pelvis_x': float(pelvis[i, 0]),
                'pelvis_y': float(pelvis[i, 1]),
                'pelvis_z': float(pelvis[i, 2]),
                'root_yaw': float(yaw[i]),
                'orient_x': float(orient_aa[i, 0]),
                'orient_y': float(orient_aa[i, 1]),
                'orient_z': float(orient_aa[i, 2]),
            }
            for k, name in enumerate(SMPL_JOINT_NAMES):
                row[f'{name}_x'] = float(body_aa[i, k, 0])
                row[f'{name}_y'] = float(body_aa[i, k, 1])
                row[f'{name}_z'] = float(body_aa[i, k, 2])
            rows.append(row)
        df = pd.DataFrame(rows)[cols]
        p = f'{out_dir}/{j}.csv'
        df.to_csv(p, index=False, float_format='%.5f')
        print(f'wrote {p}  rows={len(df)}  present={int(present.sum())}')

if __name__ == '__main__':
    main()
