"""
Stage B — Lift HMR2 SMPL params from camera frame to world (court) frame,
merge with our known player world position (x_m, y_m) from tracks so pelvis
lands at the correct court spot with feet on Z=0.

Input:  Reconstruction/pose/<M>_<Q>_hmr2.npz  (per-jersey per-frame SMPL params)
        Reconstruction/tracks/<M>_<Q>_players.parquet  (world x_m,y_m,yaw)
Output: Reconstruction/pose/<M>_<Q>_world.npz
        per-jersey arrays: root_t_world (n,3), root_R_world (n,3,3),
                           body_pose_axisangle (n,23,3), betas (n,10),
                           present (n,) bool, frames (n,)
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, argparse, numpy as np, pandas as pd
import warnings
warnings.filterwarnings('ignore')
from scipy.spatial.transform import Rotation

PROJ = PROJECT_ROOT

def rotmat_to_axisangle(R):
    """R: (..., 3, 3) rotation matrices -> (..., 3) axis-angle.
    Uses scipy's Rotation.from_matrix which correctly handles both
    theta=0 and theta=pi degenerate cases (the naive skew-symmetric
    formula silently returns [0,0,0] when sin(theta) is near zero)."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape
    flat = R.reshape(-1, 3, 3)
    aa = Rotation.from_matrix(flat).as_rotvec()
    return aa.reshape(shape[:-2] + (3,)).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--suffix', default='', help='e.g. "_sam30" to load _hmr2_sam30.npz')
    args = ap.parse_args()
    M, Q = args.match, args.quarter
    SUF = args.suffix

    hmr = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2{SUF}.npz', allow_pickle=True)
    jerseys = [str(x) for x in hmr['jerseys']]
    print(f'jerseys: {jerseys}')

    tracks = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')

    out = {}
    out['jerseys'] = np.array(jerseys)
    out['frame_range'] = hmr['frame_range']

    for j in jerseys:
        frames = hmr[f'{j}/frames']
        present = hmr[f'{j}/present']
        body_R = hmr[f'{j}/body_pose']         # (N, 23, 3, 3)
        betas  = hmr[f'{j}/betas']             # (N, 10)
        orient_R = hmr[f'{j}/global_orient']   # (N, 1, 3, 3)

        # Convert rotation matrices -> axis-angle for AnimSequence-friendly export.
        # Not-present frames hold zero-matrices in the batch output; scipy rejects
        # those, so temporarily substitute identity, convert, and re-zero after.
        eye = np.eye(3, dtype=body_R.dtype)
        body_safe = body_R.copy()
        orient_safe = orient_R.copy()
        body_safe[~present]   = eye
        orient_safe[~present] = eye
        body_pose_aa     = rotmat_to_axisangle(body_safe)         # (N, 23, 3)
        global_orient_aa = rotmat_to_axisangle(orient_safe)[:,0]  # (N, 3)
        body_pose_aa[~present]     = 0
        global_orient_aa[~present] = 0

        # Attach world position from tracks (x_m, y_m)
        j_tracks = tracks[tracks.jersey == j].set_index('frame')
        n = len(frames)
        pelvis_world = np.zeros((n, 3), dtype=np.float32)
        yaw_world    = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            f = int(frames[i])
            if f in j_tracks.index:
                row = j_tracks.loc[f]
                # Pelvis Z ~ 0.95 m so feet land on the ground for typical SMPL height
                pelvis_world[i] = [float(row.x_m), float(row.y_m), 0.95]
                yaw_world[i]    = float(row.yaw_deg)

        out[f'{j}/frames']              = frames
        out[f'{j}/present']             = present
        out[f'{j}/body_pose_axisangle'] = body_pose_aa.astype(np.float32)
        out[f'{j}/global_orient_axisangle'] = global_orient_aa.astype(np.float32)
        out[f'{j}/betas']               = betas.astype(np.float32)
        out[f'{j}/pelvis_world_m']      = pelvis_world
        out[f'{j}/yaw_court_deg']       = yaw_world

    out_path = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world{SUF}.npz'
    np.savez_compressed(out_path, **out)
    print(f'wrote {out_path}')

if __name__ == '__main__':
    main()
