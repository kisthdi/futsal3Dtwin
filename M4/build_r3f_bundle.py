"""Bake data for the R3F/Three.js artifact showing the whole match scene.

Reset yaw pipeline: derive facing from SMPL body geometry (shoulders + spine
cross) which is direction-agnostic UP TO SIGN, then resolve the sign against
tracked velocity when the player is moving. Also emit a per-frame fisheye
reprojection so the viewer can overlay the reconstructed 3D pose onto the
source video and verify visually.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, torch, warnings, subprocess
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
FMIN_BATCH   = 11220
CENTER_FRAME = 25210
WINDOW_HALF  = 90
FPS_VID      = 30.0
SPEED_THRESH = 0.5    # m/s above which velocity direction is trusted

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

# 1. Video clip -----------------------------------------------------------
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

# 2. Load models + data --------------------------------------------------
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

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}.json'))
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

# 3. SMPL forward in canonical frame (orient = 0) -------------------------
def smpl_canonical(body_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.zeros(3).unsqueeze(0))
    return out.joints[0, :24].numpy()

# HMR2 outputs SMPL with Y-down convention (image y-down). To render into a
# Y-up scene we negate Y. Pelvis is lifted so feet land near the floor.
HIP = 0.95

def body_forward_from_joints(jl):
    """SMPL body geometry gives a forward vector UP TO SIGN."""
    left_sh, right_sh = jl[16], jl[17]
    head, pelvis      = jl[15], jl[0]
    spine     = head - pelvis
    shoulders = right_sh - left_sh
    # cross(spine, shoulders) = forward in the body's local frame.
    fwd = np.cross(spine, shoulders)
    n = np.linalg.norm(fwd)
    if n < 1e-6: return None
    return fwd / n

def yaw_from_forward(fwd_scene_xz):
    """fwd is in scene XZ plane (Y up). Yaw = arctan2(-z, x): rotation about +Y
    such that yaw=0 → +X, yaw=90° → +Z (matches Three.js convention)."""
    return float(np.arctan2(fwd_scene_xz[1], fwd_scene_xz[0]))

def canonical_forward_to_scene_xz(fwd_smpl):
    """SMPL local (X right, Y down, Z forward) → scene (X, Z=-Y_world_court).
    We only need horizontal (XZ), ignore Y."""
    return np.array([fwd_smpl[0], fwd_smpl[2]])  # scene_x, scene_z

# --- Per player: yaw candidate from HMR2 orient, plus ball + velocity refs
def raw_yaw_from_hmr2_orient(orient_aa):
    """Extract yaw (rotation about world-up = -Y_smpl) from HMR2 orient."""
    from scipy.spatial.transform import Rotation as SciRot
    R = SciRot.from_rotvec(orient_aa)
    up = np.array([0.0, -1.0, 0.0])
    fwd = R.apply(np.array([0.0, 0.0, 1.0]))
    fwd_h = fwd - np.dot(fwd, up) * up
    n = np.linalg.norm(fwd_h)
    if n < 1e-6: return 0.0
    fwd_h /= n
    # Same scene mapping as canonical_forward_to_scene_xz: scene_x=fwd.x, scene_z=fwd.z.
    return float(np.rad2deg(np.arctan2(fwd_h[2], fwd_h[0])))

per_player_yaw_raw = {}
per_player_speed   = {}
per_player_veldir  = {}
per_player_balldir = {}
per_player_present = {}
for j in JERSEYS:
    yaws, speeds, veldirs, balldirs, pres = [], [], [], [], []
    j_tracks = tracks_by[j]
    for f in range(f_start, f_end + 1):
        idx = f - fmin_series
        p = bool(world[f'{j}/present'][idx])
        pres.append(p)
        if p:
            orient = world[f'{j}/global_orient_axisangle'][idx]
            yaws.append(raw_yaw_from_hmr2_orient(orient))
        else:
            yaws.append(0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            vx, vy = float(row.vx), float(row.vy)
            sp = float(np.hypot(vx, vy))
            speeds.append(sp)
            veldirs.append(float(np.rad2deg(np.arctan2(-vy, vx))))
            # Ball direction in scene XZ (from player to ball).
            if f in ball.index:
                br = ball.loc[f]
                dx = float(br.x_m) - float(row.x_m)
                dz = -(float(br.y_m) - float(row.y_m))    # scene z = -court y
                d  = float(np.hypot(dx, dz))
                balldirs.append(float(np.rad2deg(np.arctan2(dz, dx)))
                                if d > 0.3 else np.nan)
            else:
                balldirs.append(np.nan)
        else:
            speeds.append(0.0); veldirs.append(np.nan); balldirs.append(np.nan)
    per_player_yaw_raw[j] = np.array(yaws)
    per_player_speed[j]   = np.array(speeds)
    per_player_veldir[j]  = np.array(veldirs)
    per_player_balldir[j] = np.array(balldirs)
    per_player_present[j] = np.array(pres, dtype=bool)

def circ_dist(a, b):
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)

# --- Resolve the ±180° sign: ball direction > velocity > previous > raw
per_player_yaw = {}
for j in JERSEYS:
    raw = per_player_yaw_raw[j]
    speed = per_player_speed[j]
    veldir = per_player_veldir[j]
    balldir = per_player_balldir[j]
    pres = per_player_present[j]
    N = len(raw)
    resolved = np.zeros(N)
    last = None
    for i in range(N):
        if not pres[i]:
            resolved[i] = last if last is not None else 0.0
            continue
        cand_a, cand_b = raw[i], raw[i] + 180.0
        # Priority: face-the-ball > moving-in-direction > previous > raw
        if not np.isnan(balldir[i]):
            ref = balldir[i]
        elif speed[i] > SPEED_THRESH and not np.isnan(veldir[i]):
            ref = veldir[i]
        elif last is not None:
            ref = last
        else:
            ref = raw[i]
        best = cand_a if circ_dist(cand_a, ref) <= circ_dist(cand_b, ref) else cand_b
        if last is not None:
            delta = (best - last + 180.0) % 360.0 - 180.0
            best = last + delta
        resolved[i] = best
        last = best
    per_player_yaw[j] = gaussian_filter1d(resolved, sigma=2.0)

# 4. Auto-detect Y sign for scene rendering ------------------------------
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

# 5. Bake per-frame scene joints + 2D reprojection ------------------------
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
    for j in JERSEYS:
        if not bool(world[f'{j}/present'][idx]):
            frame_players[j] = None
            continue
        body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
        betas   = world[f'{j}/betas'][idx]
        jl = smpl_canonical(body_aa, betas)   # in SMPL local frame
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)
        yaw_rad = np.deg2rad(per_player_yaw[j][f - f_start])
        c, s = np.cos(yaw_rad), np.sin(yaw_rad)
        # Rotate SMPL local (x, z) around vertical by yaw_rad, then translate.
        # scene_x = wx + (c * jl_x + s * jl_z)
        # scene_z = -wy + (-s * jl_x + c * jl_z)
        scene = np.zeros_like(jl)
        scene[:, 0] = wx + (c * jl[:, 0] + s * jl[:, 2])
        scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
        scene[:, 2] = -wy + (-s * jl[:, 0] + c * jl[:, 2])
        frame_players[j] = np.round(scene, 4).tolist()

        # 2D reprojection: convert scene (X, Y_up, Z_scene) back to court
        # world (X_court, Y_court, Z_up) and project through fisheye.
        court = np.zeros_like(scene, dtype=np.float64)
        court[:, 0] = scene[:, 0]
        court[:, 1] = -scene[:, 2]         # scene Z = -court Y  → court Y = -scene Z
        court[:, 2] = scene[:, 1]          # scene Y = court Z (up)
        px = project_world_pts(court).round(1).tolist()
        reproj[j] = px

    # Ball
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
}
with open(f'{OUT}/scene.json', 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   '
      f'frames={len(frames)}')
