"""
Temporal smoothing of the HMR2 world-lifted pose.

For each jersey:
  - body_pose (23 joints, axis-angle):  aa -> quat -> align handedness ->
                                        1-D Gaussian per component -> renorm -> aa
  - global_orient (axis-angle): same treatment
  - pelvis_world_m (x, y, z): 1-D Gaussian scalar
  - yaw_court_deg: smoothed via (sin, cos) to handle wraparound

Input:  Reconstruction/pose/<M>_<Q>_world.npz
Output: Reconstruction/pose/<M>_<Q>_world_smooth.npz
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import argparse, os, numpy as np
from scipy.ndimage import gaussian_filter1d
import warnings
warnings.filterwarnings('ignore')

PROJ = PROJECT_ROOT

def aa_to_quat(aa):
    """aa: (..., 3) axis-angle. Returns (..., 4) quat [w, x, y, z]."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True).clip(1e-8)
    axis = aa / theta
    q = np.concatenate([np.cos(theta/2), axis * np.sin(theta/2)], axis=-1)
    return q

def quat_to_aa(q):
    """q: (..., 4) quaternion [w, x, y, z]. Returns (..., 3) axis-angle."""
    w = q[..., 0:1].clip(-1, 1)
    theta = 2 * np.arccos(w)
    s = np.sqrt(1 - w * w)
    small = (s < 1e-6)
    axis = np.where(small, np.zeros_like(q[..., 1:4]), q[..., 1:4] / np.where(small, 1, s))
    return axis * theta

def smooth_quat_series(qs, sigma=3.0, reject_deg=None, win=15):
    """qs: (N, 4). Aligns handedness, optionally rejects flip outliers, then Gaussian-smooths.

    reject_deg: if set, any frame whose angular distance from the local
      Gaussian-weighted mean quaternion exceeds this threshold is replaced
      with that local mean (fixes HMR2 front/back / upside-down flips that
      the ±q handedness alignment can't catch).
    win: half-window (frames) used to compute the local mean.
    """
    N = qs.shape[0]
    aligned = qs.copy()
    for i in range(1, N):
        if np.dot(aligned[i], aligned[i-1]) < 0:
            aligned[i] = -aligned[i]

    if reject_deg is not None:
        thr = np.deg2rad(reject_deg)
        # Iterate a few times: reject, take local mean of surviving, reject again.
        for _ in range(3):
            local = np.zeros_like(aligned)
            for c in range(4):
                local[:, c] = gaussian_filter1d(aligned[:, c], sigma=float(win)/2.0)
            ln = np.linalg.norm(local, axis=1, keepdims=True).clip(1e-8)
            local /= ln
            dots = np.abs((aligned * local).sum(-1)).clip(-1, 1)
            ang = 2 * np.arccos(dots)
            bad = ang > thr
            if not bad.any():
                break
            aligned[bad] = local[bad]

    smoothed = np.zeros_like(aligned)
    for c in range(4):
        smoothed[:, c] = gaussian_filter1d(aligned[:, c], sigma=sigma)
    n = np.linalg.norm(smoothed, axis=1, keepdims=True).clip(1e-8)
    smoothed /= n
    return smoothed

def smooth_angle_series(deg, sigma=3.0):
    """Smooth a wrap-around angle in degrees via sin/cos."""
    rad = np.deg2rad(deg)
    s = np.sin(rad); c = np.cos(rad)
    s = gaussian_filter1d(s, sigma=sigma)
    c = gaussian_filter1d(c, sigma=sigma)
    return np.rad2deg(np.arctan2(s, c))

def smooth_scalar(x, sigma=3.0):
    return gaussian_filter1d(x, sigma=sigma)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--sigma_rot', type=float, default=2.5, help='Gaussian sigma for rotations, in frames')
    ap.add_argument('--sigma_pos', type=float, default=3.0, help='Gaussian sigma for pelvis, in frames')
    ap.add_argument('--suffix', default='', help='e.g. "_sam30"')
    ap.add_argument('--reject_deg', type=float, default=60.0,
                    help='global_orient: replace frames >this° from local mean')
    ap.add_argument('--reject_win', type=int, default=15,
                    help='half-window (frames) for local mean used in rejection')
    args = ap.parse_args()
    M, Q = args.match, args.quarter
    SUF = args.suffix

    world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world{SUF}.npz', allow_pickle=True)
    jerseys = [str(x) for x in world['jerseys']]
    print(f'jerseys: {jerseys}')

    out = {}
    out['jerseys'] = np.array(jerseys)
    out['frame_range'] = world['frame_range']

    for j in jerseys:
        frames  = world[f'{j}/frames']
        present = world[f'{j}/present']
        body_aa = world[f'{j}/body_pose_axisangle']        # (N, 23, 3)
        orient_aa = world[f'{j}/global_orient_axisangle']  # (N, 3)
        pelvis  = world[f'{j}/pelvis_world_m']             # (N, 3)
        yaw     = world[f'{j}/yaw_court_deg']              # (N,)
        betas   = world[f'{j}/betas']                       # (N, 10)

        # For missing frames, fill with previous good value so smoothing doesn't
        # get pulled toward zeros.
        n = len(frames)
        last_body = np.zeros((23, 3), dtype=np.float32)
        last_orient = np.zeros(3, dtype=np.float32)
        last_pelvis = np.zeros(3, dtype=np.float32); last_pelvis[2] = 0.95
        last_yaw = 0.0
        body_aa_filled   = body_aa.copy()
        orient_aa_filled = orient_aa.copy()
        pelvis_filled    = pelvis.copy()
        yaw_filled       = yaw.copy()
        for i in range(n):
            if present[i]:
                last_body = body_aa[i]; last_orient = orient_aa[i]
                last_pelvis = pelvis[i]; last_yaw = yaw[i]
            else:
                body_aa_filled[i]   = last_body
                orient_aa_filled[i] = last_orient
                pelvis_filled[i]    = last_pelvis
                yaw_filled[i]       = last_yaw

        # Smooth body pose per joint (light rejection; body-pose flips are rarer)
        body_smoothed = np.zeros_like(body_aa_filled)
        for k in range(23):
            qs = aa_to_quat(body_aa_filled[:, k, :])       # (N, 4)
            qs_sm = smooth_quat_series(qs, sigma=args.sigma_rot,
                                       reject_deg=90.0, win=10)
            body_smoothed[:, k, :] = quat_to_aa(qs_sm)

        # Smooth global orient with aggressive flip rejection
        qs = aa_to_quat(orient_aa_filled)
        qs_sm = smooth_quat_series(qs, sigma=args.sigma_rot,
                                   reject_deg=args.reject_deg, win=args.reject_win)
        orient_smoothed = quat_to_aa(qs_sm)

        # Smooth pelvis + yaw
        pelvis_sm = np.stack([smooth_scalar(pelvis_filled[:, c], args.sigma_pos) for c in range(3)], axis=1)
        yaw_sm    = smooth_angle_series(yaw_filled, args.sigma_pos)

        out[f'{j}/frames'] = frames
        out[f'{j}/present'] = present
        out[f'{j}/body_pose_axisangle'] = body_smoothed.astype(np.float32)
        out[f'{j}/global_orient_axisangle'] = orient_smoothed.astype(np.float32)
        out[f'{j}/pelvis_world_m'] = pelvis_sm.astype(np.float32)
        out[f'{j}/yaw_court_deg']  = yaw_sm.astype(np.float32)
        out[f'{j}/betas'] = betas

    out_path = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth{SUF}.npz'
    np.savez_compressed(out_path, **out)
    print(f'wrote {out_path}')

if __name__ == '__main__':
    main()
