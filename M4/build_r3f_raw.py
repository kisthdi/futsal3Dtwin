"""Bake R3F scene using RAW HMR2 output only — no yaw fixing, no ball, no
velocity, no mask, no smoothing. Global orient goes straight into SMPL forward.
Position from tracks parquet (world x, y). Fisheye calib: iso-focal.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, torch, warnings, subprocess
warnings.filterwarnings('ignore')
from smplx import SMPL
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

# 3. RAW HMR2 forward — pass global_orient directly.
def smpl_raw(body_aa, betas, orient_aa):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(orient_aa).unsqueeze(0))
    return out.joints[0, :24].numpy()

# 4. Y sign — HMR2 outputs y-down; flip to scene y-up.
def detect_y_sign():
    dys = []
    for j in JERSEYS:
        for f in range(f_start, f_end + 1, 30):
            idx = f - fmin_series
            if not bool(world[f'{j}/present'][idx]): continue
            body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
            betas   = world[f'{j}/betas'][idx]
            orient  = world[f'{j}/global_orient_axisangle'][idx]
            jl = smpl_raw(body_aa, betas, orient)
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
    arrows = {}
    for j in JERSEYS:
        if not bool(world[f'{j}/present'][idx]):
            frame_players[j] = None
            continue
        body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
        betas   = world[f'{j}/betas'][idx]
        orient  = world[f'{j}/global_orient_axisangle'][idx]
        jl = smpl_raw(body_aa, betas, orient)   # raw HMR2, orient baked in
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)
        # No yaw rotation — just translate. Y flipped for scene y-up.
        scene = np.zeros_like(jl)
        scene[:, 0] = wx + jl[:, 0]
        scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
        scene[:, 2] = -wy + jl[:, 2]
        frame_players[j] = np.round(scene, 4).tolist()

        # Torso-facing arrow: from mid-hip on the ground plane, pointing forward.
        # forward = cross(spine, shoulders) in scene coords, projected to horizontal.
        pelvis = scene[0]; neck = scene[12]
        lsh = scene[16]; rsh = scene[17]
        spine_v = neck - pelvis
        sh_v = rsh - lsh
        # cross(spine, shoulders) points opposite the facing direction in our
        # right-handed scene (Y up, X court-x, Z=-court-y). Negate to get forward.
        fwd = -np.cross(spine_v, sh_v)
        fwd[1] = 0.0  # horizontal only
        n = np.linalg.norm(fwd)
        if n > 1e-6:
            fwd /= n
            base = np.array([pelvis[0], 0.02, pelvis[2]])
            tip  = base + 1.2 * fwd
            arrows[j] = [base.round(3).tolist(), tip.round(3).tolist()]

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
                   'reproj': reproj, 'ball_px': bpx, 'arrows': arrows})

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
}
with open(f'{OUT}/scene.json', 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   frames={len(frames)}')
