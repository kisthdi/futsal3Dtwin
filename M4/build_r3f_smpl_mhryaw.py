"""SMPL body pose + MHR-derived yaw (nose/ear + shoulders combined).

For each frame per player:
  fwd_face = normalize((nose - mid_ear) projected to horizontal camera plane)
  fwd_shoulder = normalize(-cross(up_cam, r_shoulder - l_shoulder))
  If dot(fwd_face, fwd_shoulder) < 0, flip fwd_shoulder (nose picks the sign).
  fwd = normalize(fwd_face + fwd_shoulder)
  fwd_world = R_cam2world @ fwd_cam
  yaw = atan2(-fwd_world.y, fwd_world.x)   (scene convention)
Apply yaw to a canonical SMPL body (global_orient = 0), translate to (x, y)
from tracks. Ground wedge indicates the resulting facing.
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

# SMPL fingertip vertices (thumb, index, middle, ring, pinky) → joints 24..33
FINGERTIP_VERTS = [2746, 2319, 2445, 2556, 2673,      # left hand
                   6191, 5782, 5905, 6016, 6133]      # right hand
HAND_EDGES = [(20, 24 + k) for k in range(5)] + [(21, 29 + k) for k in range(5)]
SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

# Video clip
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

# Data
world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30_mhryaw_wrists.npz')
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

R_cam2world = Rcam.T

mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_results.pkl', 'rb'))
mhr_res = mhr['results']

def mhr_combined_yaw(k3):
    """Nose+ear + shoulders combined. Returns scene yaw in degrees, or None."""
    nose = k3[0]; l_ear = k3[3]; r_ear = k3[4]
    l_sh = k3[5]; r_sh = k3[6]

    face = nose - 0.5 * (l_ear + r_ear)
    face[1] = 0.0
    fn = np.linalg.norm(face)

    # Camera Y is down; horizontal-plane perpendicular to shoulder line:
    # perp = -cross(up_cam, shoulders) = -((-Y) x sh) = Y x sh  (up_cam = -Y)
    sh = r_sh - l_sh
    perp = np.cross(np.array([0.0, 1.0, 0.0]), sh)
    perp[1] = 0.0
    sn = np.linalg.norm(perp)

    if fn < 1e-6 and sn < 1e-6:
        return None
    if fn > 1e-6: face /= fn
    if sn > 1e-6:
        perp /= sn
        # Nose picks the sign of the shoulder-perpendicular.
        if fn > 1e-6 and np.dot(face, perp) < 0:
            perp = -perp

    if fn > 1e-6 and sn > 1e-6:
        # Weighted mix — face is unambiguous, shoulders add torso rotation.
        fwd_cam = 0.5 * face + 0.5 * perp
    elif fn > 1e-6:
        fwd_cam = face
    else:
        fwd_cam = perp   # ambiguous — best we can do

    n = np.linalg.norm(fwd_cam)
    if n < 1e-6: return None
    fwd_cam /= n
    fwd_world = R_cam2world @ fwd_cam
    return float(np.rad2deg(np.arctan2(-fwd_world[1], fwd_world[0])))

# Compute yaw per player per frame
per_player_yaw = {}
per_player_present = {}
covered = {j: 0 for j in JERSEYS}
for j in JERSEYS:
    yaws, pres = [], []
    last = None
    for f in range(f_start, f_end + 1):
        idx = f - fmin_series
        p = bool(world[f'{j}/present'][idx])
        pres.append(p)
        yaw = None
        mres = mhr_res.get(str(f), {}).get(j)
        if mres is not None:
            yaw = mhr_combined_yaw(mres['pred_keypoints_3d'])
            if yaw is not None: covered[j] += 1
        if yaw is None:
            yaw = last if last is not None else 0.0
        if last is not None:
            d = (yaw - last + 180.0) % 360.0 - 180.0
            yaw = last + d
        yaws.append(yaw)
        last = yaw
    per_player_yaw[j] = gaussian_filter1d(np.array(yaws), sigma=2.0)
    per_player_present[j] = np.array(pres, dtype=bool)
    print(f'  {j}: MHR yaw covered {covered[j]}/{sum(pres)} frames')

# SMPL canonical
def smpl_canonical(body_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.zeros(3).unsqueeze(0))
    return np.concatenate([out.joints[0, :24].numpy(),
                           out.vertices[0, FINGERTIP_VERTS].numpy()], axis=0)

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

frames = []
for f in range(f_start, f_end + 1):
    idx = f - fmin_series
    frame_players = {}
    reproj = {}
    arrows = {}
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
        # MHR yaw is defined so facing = (cos yaw, 0, sin yaw). Canonical SMPL
        # faces +Z; rotation by θ around Y maps +Z → (sin θ, cos θ). So the
        # body rotation angle we need is (π/2 − yaw), not yaw directly.
        yaw_rad = np.deg2rad(per_player_yaw[j][f - f_start])
        body_rot = np.pi / 2 - yaw_rad
        c, s = np.cos(body_rot), np.sin(body_rot)
        scene = np.zeros_like(jl)
        scene[:, 0] = wx + (c * jl[:, 0] + s * jl[:, 2])
        scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
        scene[:, 2] = -wy + (-s * jl[:, 0] + c * jl[:, 2])
        frame_players[j] = np.round(scene, 4).tolist()
        court = np.zeros_like(scene, dtype=np.float64)
        court[:, 0] = scene[:, 0]; court[:, 1] = -scene[:, 2]; court[:, 2] = scene[:, 1]
        reproj[j] = project_world_pts(court).round(1).tolist()
        # Ground wedge: base under pelvis, tip 1.2 m in facing direction.
        fwd_x, fwd_z = np.cos(yaw_rad), np.sin(yaw_rad)
        base = [round(float(scene[0,0]), 3), 0.02, round(float(scene[0,2]), 3)]
        tip  = [round(base[0] + 1.2 * fwd_x, 3), 0.02, round(base[2] + 1.2 * fwd_z, 3)]
        arrows[j] = [base, tip]

    if f in ball.index:
        br = ball.loc[f]
        bp_scene = [float(br.x_m), float(br.z_m), -float(br.y_m)]
        ball_court = np.array([[float(br.x_m), float(br.y_m), float(br.z_m)]])
        bpx = project_world_pts(ball_court).round(1)[0].tolist()
    else:
        bp_scene = None; bpx = None
    frames.append({'players': frame_players, 'ball': bp_scene,
                   'reproj': reproj, 'ball_px': bpx, 'arrows': arrows})

payload = {
    'centerFrame': CENTER_FRAME,
    'firstFrame':  f_start, 'lastFrame':   f_end, 'fps': FPS_VID,
    'edges':   SMPL_EDGES + HAND_EDGES, 'numJoints': 34, 'court': {'w': court_w, 'h': court_h},
    'imageSize': [IMG_W, IMG_H], 'jerseys': JERSEYS, 'colors': JERSEY_COLORS,
    'frames':  frames, 'skeleton': 'smpl_24_mhr_yaw_mhr_wrists',
}
with open(f'{OUT}/scene.json', 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   frames={len(frames)}')
