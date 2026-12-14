"""Stage C.2 — Per-jersey per-frame COMPONENT-space quaternion export for the
UE Manny retarget.

For each SMPL joint k (0..23), walks the kinematic tree once and outputs the
joint's component-space rotation as a quaternion. SMPL's rest pose has zero
local rotations everywhere, so the rest component rotation is identity for
every joint and Delta[k] = Current[k]. UE side just composes with the Manny
rest component rotation and sets the bone.

Coordinate frame: kept in SMPL frame (RH, x-right, y-up, z-forward) here.
The UE side does the SMPL→UE remap (permutation + handedness flip). Keeping
it in SMPL frame in the CSV means we can iterate on the mapping in C++
without re-running this exporter.

Output: Reconstruction/export/<M>_<Q>/pose_bones/<jersey>.csv
Columns: frame, t_s, present, pelvis_x, pelvis_y, pelvis_z, root_yaw,
         j00_qw, j00_qx, j00_qy, j00_qz, ..., j23_qw, j23_qx, j23_qy, j23_qz
Quaternion convention: (w, x, y, z).
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, argparse, numpy as np, pandas as pd

PROJ = PROJECT_ROOT
FPS  = 30.0

# SMPL 24-joint kinematic tree, parent[k] is the parent of joint k (-1 = root)
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
                16, 17, 18, 19, 20, 21]

def aa_to_quat(aa):
    """aa: (..., 3) axis-angle -> (..., 4) quat (w, x, y, z)."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    theta = np.clip(theta, 1e-8, None)
    axis = aa / theta
    return np.concatenate([np.cos(theta/2), axis * np.sin(theta/2)], axis=-1)

def quat_mul(a, b):
    """Hamilton product of two (w, x, y, z) quaternions, batched."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)

def fk_component_quats_batch(body_aa, orient_aa, yaw_deg=None, tilt_aa=None):
    """
    body_aa: (N, 23, 3) local rotations of joints 1..23.
    orient_aa: (N, 3) local rotation of joint 0. Ignored — HMR2's global_orient
      has the ±180° flip ambiguity we want to avoid; we bake our own tracked
      yaw (from MHR nose/ear/shoulders) into the pelvis quat instead.
    yaw_deg: (N,) per-frame scene yaw in degrees. Scene convention:
      yaw = 0° → body faces +X (court +X), yaw = 90° → body faces +Z (which is
      -court_Y).  Canonical SMPL faces +Z. To make canonical body face scene
      direction (cos y, 0, sin y), rotate around SMPL +Y by (π/2 − y).
    tilt_aa: (N, 3) optional heading-free pelvis pitch/roll (stage 2, GVHMR),
      used as the root rotation when yaw_deg is None. Facing yaw is still
      applied on top of it downstream.
    Returns comp_q: (N, 24, 4) PELVIS-RELATIVE component quaternions.
    """
    N = body_aa.shape[0]
    q_local = np.zeros((N, 24, 4), dtype=np.float64)
    if yaw_deg is None and tilt_aa is not None:
        q_local[:, 0] = aa_to_quat(tilt_aa)
    elif yaw_deg is None:
        q_local[:, 0, 0] = 1.0                # identity for root
    else:
        theta = np.pi / 2 - np.deg2rad(np.asarray(yaw_deg))
        q_local[:, 0, 0] = np.cos(theta / 2)      # w
        q_local[:, 0, 2] = np.sin(theta / 2)      # y (SMPL Y-up)
    q_local[:, 1:] = aa_to_quat(body_aa)

    comp = np.zeros_like(q_local)
    comp[:, 0] = q_local[:, 0]
    for k in range(1, 24):
        parent = SMPL_PARENTS[k]
        comp[:, k] = quat_mul(comp[:, parent], q_local[:, k])
    return comp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--src', default='world_smooth_sam30')
    ap.add_argument('--frame-range', nargs=2, type=int, default=None,
                    metavar=('START', 'END'),
                    help='Only export frames in [START, END] (absolute frame numbers).')
    ap.add_argument('--out-suffix', default='',
                    help='Suffix appended to the output CSV directory name. Use '
                         '"_clip" alongside --frame-range to keep clip CSVs separate.')
    ap.add_argument('--tilt', action='store_true',
                    help='Bake <J>/root_tilt_axisangle (from fuse_gvhmr.py) into the pelvis.')
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    npz = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_{args.src}.npz',
                  allow_pickle=True)
    jerseys = [str(x) for x in npz['jerseys']]
    fmin = int(npz['frame_range'][0])
    print(f'jerseys: {jerseys}  frames start {fmin}')

    out_dir = f'{PROJ}/Reconstruction/export/{M}_{Q}/pose_bones{args.out_suffix}'
    os.makedirs(out_dir, exist_ok=True)

    for j in jerseys:
        frames  = npz[f'{j}/frames'].astype(np.int64)
        present = npz[f'{j}/present']
        body_aa = np.asarray(npz[f'{j}/body_pose_axisangle'], dtype=np.float64)
        orient  = np.asarray(npz[f'{j}/global_orient_axisangle'], dtype=np.float64)
        pelvis  = np.asarray(npz[f'{j}/pelvis_world_m'], dtype=np.float64)
        yaw     = np.asarray(npz[f'{j}/yaw_court_deg'], dtype=np.float64)
        tilt    = np.asarray(npz[f'{j}/root_tilt_axisangle'], dtype=np.float64) if args.tilt else None

        if args.frame_range is not None:
            fs, fe = args.frame_range
            mask = (frames >= fs) & (frames <= fe)
            frames = frames[mask]; present = present[mask]
            body_aa = body_aa[mask]; orient = orient[mask]
            pelvis = pelvis[mask]; yaw = yaw[mask]
            if tilt is not None: tilt = tilt[mask]
            if frames.size == 0:
                print(f'{j}: no frames in [{fs}, {fe}], skipping'); continue

        # yaw_deg=None → identity pelvis, character stands in the Meshcapade
        # rest orientation. We'll drive world yaw via the actor rotation instead
        # (the SMPL→Meshcapade component frame doesn't align on Y).
        comp = fk_component_quats_batch(body_aa, orient, yaw_deg=None, tilt_aa=tilt)

        cols = ['frame', 't_s', 'present',
                'pelvis_x', 'pelvis_y', 'pelvis_z', 'root_yaw']
        for k in range(24):
            cols += [f'j{k:02d}_qw', f'j{k:02d}_qx',
                     f'j{k:02d}_qy', f'j{k:02d}_qz']

        N = len(frames)
        data = np.zeros((N, len(cols)), dtype=np.float64)
        data[:, 0] = frames
        data[:, 1] = (frames - fmin) / FPS
        data[:, 2] = present.astype(np.int32)
        data[:, 3:6] = pelvis
        data[:, 6] = yaw
        data[:, 7:7 + 96] = comp.reshape(N, 96)

        df = pd.DataFrame(data, columns=cols)
        df['frame']   = df['frame'].astype(int)
        df['present'] = df['present'].astype(int)
        p = f'{out_dir}/{j}.csv'
        df.to_csv(p, index=False, float_format='%.5f')
        print(f'wrote {p}  rows={N}  present={int(present.sum())}')

if __name__ == '__main__':
    main()
