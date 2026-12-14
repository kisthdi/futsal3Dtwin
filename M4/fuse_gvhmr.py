"""Stage 2: fuse GVHMR body motion into the world-smooth MHR-yaw npz.

  body_pose (joints 1-21)  GVHMR, slerped back toward HMR2 where ViTPose can't see
                           the legs (occlusion: GVHMR invents poses there)
  root tilt (pitch/roll)   written as '<J>/root_tilt_axisangle' but NOT used by default:
                           on this overhead fisheye GVHMR's gravity is biased away from
                           the camera (standing players lean back ~12 deg facing it and
                           forward ~6 deg facing away; sprinters show no forward lean)
  hands (22, 23), pelvis   unchanged (tracked court trajectory, MHR yaw)

GVHMR outputs come from GVHMR/tools/gvhmr_infer.py (frame 0 = npz frame_range[0]).
Writes <src>_gvhmr.npz. export_bone_quats.py --tilt would bake the tilt into the pelvis.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, argparse, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

PROJ = PROJECT_ROOT
M, Q = os.environ.get('MATCH', '664481WE'), os.environ.get('QUARTER', 'Q01')          # env QUARTER selects the quarter
JERSEYS = ['B1', 'B2', 'B3', 'B4', 'B5', 'R1', 'R2', 'R3', 'R4', 'R5']
LEG_KP = [11, 12, 13, 14, 15, 16]   # COCO hips, knees, ankles
CONF_LO, CONF_HI = 0.30, 0.50       # mean leg confidence: <= LO -> HMR2, >= HI -> GVHMR
SIG_W = 3.0                         # frames, blend-weight smoothing (no pops at switches)
SIG_TILT = 3.0                      # frames
SIG_GV = float(os.environ.get('SIG_GV', 2.5))   # frames, GVHMR pose smoothing (raw GVHMR is ~30% jitterier than HMR2)
MAX_TILT = 30.0                     # deg


def heading_free_tilt(go):
    """Global orient (gravity world, y up) -> tilt rotvec with the heading about y removed."""
    Rg = R.from_rotvec(go)
    f = Rg.apply([0.0, 0.0, 1.0])
    head = np.arctan2(f[:, 0], f[:, 2])
    return (R.from_euler('y', -head) * Rg).as_rotvec()


def blend(aa_a, aa_b, w):
    """per-joint slerp from a to b by w (N,) ; aa (N,J,3)."""
    N, Jn, _ = aa_a.shape
    Ra = R.from_rotvec(aa_a.reshape(-1, 3)); Rb = R.from_rotvec(aa_b.reshape(-1, 3))
    d = (Ra.inv() * Rb).as_rotvec() * np.repeat(w, Jn)[:, None]
    return (Ra * R.from_rotvec(d)).as_rotvec().reshape(N, Jn, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='world_smooth_sam30_mhryaw')
    ap.add_argument('--gv-dir', default=f'{PROJ}/Reconstruction/pose/gvhmr')
    ap.add_argument('--gv-suffix', default='')          # '_partial' for the smoke test
    a = ap.parse_args()
    z = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_{a.src}.npz', allow_pickle=True)
    kv = {k: z[k] for k in z.files}
    for j in JERSEYS:
        g = np.load(f'{a.gv_dir}/{j}_gvhmr{a.gv_suffix}.npz')
        body = np.asarray(kv[f'{j}/body_pose_axisangle'], dtype=np.float64).reshape(len(kv[f'{j}/frames']), 23, 3)
        n = len(g['body_pose'])
        conf = g['kp_conf'][:, LEG_KP].mean(1)
        w = gaussian_filter1d(np.clip((conf - CONF_LO) / (CONF_HI - CONF_LO), 0, 1), SIG_W, mode='nearest')
        gv = g['body_pose'].reshape(n, 21, 3)
        if SIG_GV > 0:   # sign-continuous quaternion smoothing, per joint
            qg = R.from_rotvec(gv.reshape(-1, 3)).as_quat().reshape(n, 21, 4)
            for t in range(1, n):
                qg[t] *= np.sign(np.sum(qg[t] * qg[t - 1], -1, keepdims=True) + 1e-12)
            qg = gaussian_filter1d(qg, SIG_GV, axis=0, mode='nearest')
            gv = R.from_quat(qg.reshape(-1, 4)).as_rotvec().reshape(n, 21, 3)
        body[:n, :21] = blend(body[:n, :21], gv, w)

        tilt = heading_free_tilt(g['global_orient'])
        tilt = np.stack([gaussian_filter1d(tilt[:, c], SIG_TILT, mode='nearest') for c in range(3)], 1)
        ang = np.degrees(np.linalg.norm(tilt, axis=1))
        tilt *= (np.minimum(ang, MAX_TILT) / np.maximum(ang, 1e-6))[:, None] * w[:, None]
        full_tilt = np.zeros((len(body), 3)); full_tilt[:n] = tilt

        kv[f'{j}/body_pose_axisangle'] = body.reshape(z[f'{j}/body_pose_axisangle'].shape).astype(np.float32)
        kv[f'{j}/root_tilt_axisangle'] = full_tilt.astype(np.float32)
        t = np.degrees(np.linalg.norm(full_tilt[:n], axis=1))
        print(f'{j}: {n} GVHMR frames | GVHMR weight mean {w.mean():.2f}, HMR2 fallback (w<0.5) {np.mean(w < 0.5):.1%} '
              f'| tilt p50 {np.median(t):.1f} p95 {np.percentile(t, 95):.1f} deg')
    out = f'{PROJ}/Reconstruction/pose/{M}_{Q}_{a.src}_gvhmr{a.gv_suffix}.npz'
    np.savez_compressed(out, **kv)
    print('wrote', out)


if __name__ == '__main__':
    main()
