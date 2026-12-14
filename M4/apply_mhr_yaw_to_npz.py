"""Apply MHR-derived yaw (from Q01-wide inference) to the world-smooth npz.

Steps:
  1. Load MHR Q01 results (yaw at every 5th frame per player).
  2. Compute MHR-derived scene yaw per sample frame per player using
     nose+ear+shoulder combined.
  3. Interpolate yaw across all 22050 Q01 frames (linear on unwrapped angle).
  4. Write world_smooth_sam30_mhryaw.npz: same content as world_smooth_sam30
     but with yaw_court_deg replaced by MHR-derived yaw (and body_pose is
     stripped of global_orient's yaw component so the CSV+UE pipeline picks
     up the MHR yaw as the sole facing).

Note: this npz drives export_bone_quats.py which SKIPS global_orient by
design, so we don't need to zero out global_orient — the yaw_court_deg
field is what the UE side uses for facing.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, json, pickle, numpy as np

PROJ = PROJECT_ROOT
M, Q = '664481WE', 'Q01'
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']

# Load MHR results
mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_q01_full_results.pkl', 'rb'))
meta = mhr['meta']
results = mhr['results']
sample_frames = meta.get('sample_frames') or sorted(int(k) for k in results.keys())
print(f'loaded MHR results: {len(results)} sample frames')

# Load original npz + calibration
world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
fmin, fmax = int(world['frame_range'][0]), int(world['frame_range'][1])
n_frames = fmax - fmin + 1

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}_iso.json'))
Rcam = np.array(cal['R'], dtype=np.float64)
R_cam2world = Rcam.T

def mhr_yaw_from_kp5(kp5):
    """kp5: (5,3) - nose, l_ear, r_ear, l_shoulder, r_shoulder in MHR camera frame."""
    nose, l_ear, r_ear, l_sh, r_sh = kp5[0], kp5[1], kp5[2], kp5[3], kp5[4]

    face = nose - 0.5 * (l_ear + r_ear); face[1] = 0.0
    fn = np.linalg.norm(face)
    sh = r_sh - l_sh
    perp = np.cross(np.array([0.0, 1.0, 0.0]), sh); perp[1] = 0.0
    sn = np.linalg.norm(perp)
    if fn < 1e-6 and sn < 1e-6: return None
    if fn > 1e-6: face /= fn
    if sn > 1e-6:
        perp /= sn
        if fn > 1e-6 and np.dot(face, perp) < 0: perp = -perp
    if fn > 1e-6 and sn > 1e-6: fwd_cam = 0.5 * face + 0.5 * perp
    elif fn > 1e-6: fwd_cam = face
    else: fwd_cam = perp
    n = np.linalg.norm(fwd_cam)
    if n < 1e-6: return None
    fwd_cam /= n
    fwd_world = R_cam2world @ fwd_cam
    return float(np.rad2deg(np.arctan2(-fwd_world[1], fwd_world[0])))

def unwrap_and_interp(sample_fs, sample_yaws, target_fs):
    """Given sparse (sample_fs, sample_yaws), unwrap and linear-interp onto target_fs."""
    if len(sample_fs) < 2:
        return np.full(len(target_fs), sample_yaws[0] if sample_yaws else 0.0)
    # Sort by frame
    order = np.argsort(sample_fs)
    sf = np.array(sample_fs)[order]; sy = np.array(sample_yaws)[order]
    # Unwrap
    unw = np.zeros_like(sy)
    unw[0] = sy[0]
    for i in range(1, len(sy)):
        d = (sy[i] - unw[i-1] + 180.0) % 360.0 - 180.0
        unw[i] = unw[i-1] + d
    return np.interp(target_fs, sf, unw)

# Build per-jersey yaw arrays over the full quarter.
new_yaw = {}
for j in JERSEYS:
    sample_fs, sample_yaws = [], []
    for f in sample_frames:
        r = results.get(str(f), {}).get(j)
        if r is None: continue
        y = mhr_yaw_from_kp5(r['kp5'])
        if y is None or not np.isfinite(y): continue
        sample_fs.append(int(f))
        sample_yaws.append(y)
    if not sample_fs:
        print(f'  {j}: NO MHR yaws')
        new_yaw[j] = np.zeros(n_frames, dtype=np.float32); continue
    all_fs = np.arange(fmin, fmax + 1)
    yaws = unwrap_and_interp(sample_fs, sample_yaws, all_fs)
    from scipy.ndimage import gaussian_filter1d
    yaws = gaussian_filter1d(yaws, sigma=2.0)   # same smoothing as the R3F viewer
    new_yaw[j] = yaws.astype(np.float32)
    print(f'  {j}: {len(sample_fs)}/{len(sample_frames)} MHR samples -> {n_frames} interpolated')

# Copy original npz and overwrite yaw_court_deg
out_path = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30_mhryaw.npz'
save_kv = {}
for k in world.files:
    save_kv[k] = world[k]
    for j in JERSEYS:
        if k == f'{j}/yaw_court_deg':
            save_kv[k] = new_yaw[j]
np.savez_compressed(out_path, **save_kv)
sz = os.path.getsize(out_path) / 1e6
print(f'wrote {out_path}  {sz:.1f} MB')
