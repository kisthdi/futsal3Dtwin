"""Bake R3F scene using SMPL body geometry + MHR-derived facing yaw.

Rationale:
  - SMPL is much less noisy per-frame (bone-length CV ~1.5% vs MHR ~3.3%).
  - MHR gives a facing direction that's unambiguous (nose vs ears cleanly
    resolve front/back — SMPL's global_orient guesses at 180° flips).

Pipeline per frame per player:
  1. Compute per-player facing from MHR 3D keypoints:
       forward_cam = nose - mid_ear, zero the vertical (camera-Y) component.
       forward_world = R_cam.T @ forward_cam   (fisheye calibration rotation).
       yaw_scene = atan2(-forward_world.y, forward_world.x).
  2. Run SMPL forward WITHOUT global_orient (canonical pose), then rotate the
     result by yaw_scene around the vertical axis.
  3. Translate to world (x, y) from tracks; Y auto-flipped for scene y-up.

2D overlay: fisheye reprojection of the resulting scene joints (calib is the
iso-focal fit; still not perfect but at least dimensionally consistent).
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, torch, warnings, subprocess, pickle
warnings.filterwarnings('ignore')
from smplx import SMPL
from scipy.ndimage import gaussian_filter1d
import pandas as pd
import cv2

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa/r3f'
os.makedirs(OUT, exist_ok=True)
M, Q         = '664481WE', 'Q01'
JERSEYS      = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
CENTER_FRAME = 25210
WINDOW_HALF  = 90
FPS_VID      = 30.0

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

# 1. Video clip
src = f'{PROJ}/Video/{M}_deid.mp4'
start_s = (CENTER_FRAME - WINDOW_HALF) / FPS_VID
dur_s   = (2 * WINDOW_HALF) / FPS_VID
clip_mp4 = f'{OUT}/clip.mp4'
subprocess.check_call([
    '/usr/bin/ffmpeg', '-y', '-ss', f'{start_s:.3f}',
    '-i', src, '-t', f'{dur_s:.3f}',
    '-c:v', 'libx264', '-crf', '28', '-preset', 'fast',
    '-pix_fmt', 'yuv420p', '-vf', 'scale=768:-2', '-an', clip_mp4,
], stderr=subprocess.DEVNULL)
print(f'wrote clip {os.path.getsize(clip_mp4)/1e6:.2f} MB')

# 2. Data
world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
fmin_series = int(world['frame_range'][0])
smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False)
smpl.eval()
f_start = CENTER_FRAME - WINDOW_HALF
f_end   = CENTER_FRAME + WINDOW_HALF

tracks = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')
tracks_by = {j: tracks[tracks.jersey == j].set_index('frame') for j in JERSEYS}
ball = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_ball.parquet').set_index('frame')

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}_iso.json'))
court_w, court_h = float(cal['court_size_m'][0]), float(cal['court_size_m'][1])
K = np.array(cal['K'], dtype=np.float64)
D = np.array(cal['D'], dtype=np.float64)
Rcam = np.array(cal['R'], dtype=np.float64)
tcam = np.array(cal['t'], dtype=np.float64).reshape(3, 1)
rvec, _ = cv2.Rodrigues(Rcam)
IMG_W, IMG_H = 1920, 1080

def project_world_pts(pts_world):
    proj, _ = cv2.fisheye.projectPoints(pts_world.reshape(-1, 1, 3),
                                        rvec, tcam, K, D)
    return proj.reshape(-1, 2)

# 3. MHR facing yaw per frame per player
mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_results.pkl', 'rb'))
mhr_res = mhr['results']
R_cam2world = Rcam.T   # world <- camera (since Rcam is world -> camera)

def mhr_yaw_deg(k3):
    """k3: (70,3) MHR keypoints in camera frame. Return facing yaw in scene deg."""
    nose = k3[0]; mid_ear = (k3[3] + k3[4]) / 2.0
    fwd_cam = nose - mid_ear
    fwd_cam[1] = 0.0   # zero vertical (camera-Y is down/up)
    n = np.linalg.norm(fwd_cam)
    if n < 1e-6: return None
    fwd_cam /= n
    fwd_world = R_cam2world @ fwd_cam
    # Scene: x = world_x, z = -world_y. Yaw is atan2(scene_z, scene_x).
    return float(np.rad2deg(np.arctan2(-fwd_world[1], fwd_world[0])))

def unwrap_and_smooth(yaws_deg, pres):
    """Unwrap 360 discontinuities then Gaussian-smooth. NaN-safe."""
    y = np.array(yaws_deg, dtype=float)
    # Fill NaN by nearest present value first
    last = None
    for i in range(len(y)):
        if np.isnan(y[i]) and last is not None:
            y[i] = last
        elif not np.isnan(y[i]):
            last = y[i]
    # backward fill
    last = None
    for i in range(len(y) - 1, -1, -1):
        if np.isnan(y[i]) and last is not None:
            y[i] = last
        elif not np.isnan(y[i]):
            last = y[i]
    # Unwrap
    out = np.zeros_like(y)
    out[0] = y[0] if not np.isnan(y[0]) else 0.0
    for i in range(1, len(y)):
        if np.isnan(y[i]):
            out[i] = out[i-1]; continue
        d = (y[i] - out[i-1] + 180.0) % 360.0 - 180.0
        out[i] = out[i-1] + d
    return gaussian_filter1d(out, sigma=2.0)

def raw_yaw_from_hmr2_orient(orient_aa):
    """SMPL's own yaw (may be flipped 180°). Same convention as scene yaw."""
    from scipy.spatial.transform import Rotation as SciRot
    R = SciRot.from_rotvec(orient_aa)
    up = np.array([0.0, -1.0, 0.0])
    fwd = R.apply(np.array([0.0, 0.0, 1.0]))
    fwd_h = fwd - np.dot(fwd, up) * up
    n = np.linalg.norm(fwd_h)
    if n < 1e-6: return 0.0
    fwd_h /= n
    return float(np.rad2deg(np.arctan2(fwd_h[2], fwd_h[0])))

def circ_dist(a, b):
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)

per_player_yaw = {}
per_player_present = {}
flip_counts = {j: 0 for j in JERSEYS}
for j in JERSEYS:
    yaws, pres = [], []
    last = None
    for f in range(f_start, f_end + 1):
        idx = f - fmin_series
        p = bool(world[f'{j}/present'][idx])
        pres.append(p)
        if not p:
            yaws.append(last if last is not None else 0.0)
            continue
        orient = world[f'{j}/global_orient_axisangle'][idx]
        smpl_yaw = raw_yaw_from_hmr2_orient(orient)
        mres = mhr_res.get(str(f), {}).get(j)
        # If MHR facing available, flip SMPL by 180° only when it disagrees.
        if mres is not None:
            ref = mhr_yaw_deg(mres['pred_keypoints_3d'])
            if ref is not None:
                if circ_dist(smpl_yaw, ref) > 90.0:
                    smpl_yaw = smpl_yaw + 180.0
                    flip_counts[j] += 1
        # Continuity unwrap so smoothing doesn't fight 360° jumps.
        if last is not None:
            d = (smpl_yaw - last + 180.0) % 360.0 - 180.0
            smpl_yaw = last + d
        yaws.append(smpl_yaw)
        last = smpl_yaw
    per_player_yaw[j] = gaussian_filter1d(np.array(yaws), sigma=2.0)
    per_player_present[j] = np.array(pres, dtype=bool)
    print(f'  {j}: {flip_counts[j]:3d}/{sum(pres):3d} frames MHR-flipped')

# 4. SMPL canonical forward + Y sign detection
def smpl_canonical(body_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.zeros(3).unsqueeze(0))
    return out.joints[0, :24].numpy()

def detect_y_sign():
    dys = []
    for j in JERSEYS:
        for f in range(f_start, f_end + 1, 30):
            idx = f - fmin_series
            if not bool(world[f'{j}/present'][idx]): continue
            body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
            betas   = world[f'{j}/betas'][idx]
            jl = smpl_canonical(body_aa, betas)
            dys.append(jl[15, 1] - jl[0, 1])
    return (1.0 if np.mean(dys) > 0 else -1.0), float(np.mean(dys))
Y_SIGN, mean_dy = detect_y_sign()
print(f'Y sign auto-detected: {Y_SIGN}   (mean head-pelvis dy = {mean_dy:+.3f})')
HIP = 0.95

JERSEY_COLORS = {
    'R1': '#e64a3a', 'R2': '#f0684a', 'R3': '#f47c62',
    'R4': '#f89078', 'R5': '#fca48d',
    'B1': '#3a63e6', 'B2': '#4a75f0', 'B3': '#6288f4',
    'B4': '#7a9bf8', 'B5': '#92aefc',
}

# 5. Bake
frames = []
for f in range(f_start, f_end + 1):
    idx = f - fmin_series
    frame_players = {}
    reproj = {}
    for j in JERSEYS:
        if not bool(world[f'{j}/present'][idx]):
            frame_players[j] = None
            continue
        body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
        betas   = world[f'{j}/betas'][idx]
        jl = smpl_canonical(body_aa, betas)
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)
        yaw_rad = np.deg2rad(per_player_yaw[j][f - f_start])
        c, s = np.cos(yaw_rad), np.sin(yaw_rad)
        scene = np.zeros_like(jl)
        scene[:, 0] = wx + (c * jl[:, 0] + s * jl[:, 2])
        scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
        scene[:, 2] = -wy + (-s * jl[:, 0] + c * jl[:, 2])
        frame_players[j] = np.round(scene, 4).tolist()
        court = np.zeros_like(scene, dtype=np.float64)
        court[:, 0] = scene[:, 0]
        court[:, 1] = -scene[:, 2]
        court[:, 2] = scene[:, 1]
        reproj[j] = project_world_pts(court).round(1).tolist()

    if f in ball.index:
        br = ball.loc[f]
        bp_scene = [float(br.x_m), float(br.z_m), -float(br.y_m)]
        ball_court = np.array([[float(br.x_m), float(br.y_m), float(br.z_m)]])
        bpx = project_world_pts(ball_court).round(1)[0].tolist()
    else:
        bp_scene = None; bpx = None
    frames.append({'players': frame_players, 'ball': bp_scene,
                   'reproj': reproj, 'ball_px': bpx})

payload = {
    'centerFrame': CENTER_FRAME,
    'firstFrame':  f_start,
    'lastFrame':   f_end,
    'fps':         FPS_VID,
    'edges':       SMPL_EDGES,
    'court':       {'w': court_w, 'h': court_h},
    'imageSize':   [IMG_W, IMG_H],
    'jerseys':     JERSEYS,
    'colors':      JERSEY_COLORS,
    'frames':      frames,
    'skeleton':    'smpl_24_mhr_face',
}
with open(f'{OUT}/scene.json', 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   frames={len(frames)}')
