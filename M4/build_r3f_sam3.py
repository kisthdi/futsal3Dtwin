"""Bake R3F scene using SAM3 masks to resolve HMR2 front/back facing.

Same pipeline as build_r3f_bundle.py, but adds a SAM3-mask-based signal to the
yaw resolver. For each frame per player, project SMPL limb joints for both
candidate yaws (raw and raw+180°) through the fisheye and count how many land
inside the SAM3 mask. The correct facing puts asymmetric limbs (front knee,
forward arm) on the actual silhouette bulges; the wrong flip puts them on the
empty side of the mask. Priority: mask (if decisive) > ball > velocity > prev.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, torch, warnings, subprocess, gzip, functools
warnings.filterwarnings('ignore')
from smplx import SMPL
from scipy.ndimage import gaussian_filter1d
import pandas as pd
import cv2
from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa/r3f'
os.makedirs(OUT, exist_ok=True)
M, Q         = '664481WE', 'Q01'
JERSEYS      = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
FMIN_BATCH   = 11220
CENTER_FRAME = 25210
WINDOW_HALF  = 90
FPS_VID      = 30.0
SPEED_THRESH = 0.5
MASK_MIN_MARGIN = 2   # candidate must beat other by >=2 limb joints to be trusted

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]
# Asymmetric limbs — these differ between front-facing and back-facing.
LIMB_JOINTS = [4, 5, 7, 8, 10, 11, 18, 19, 20, 21]

# 1. Video clip ------------------------------------------------------------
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

# 2. Load data + calib -----------------------------------------------------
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

# 3. SAM3 mask loader ------------------------------------------------------
MASK_DIR = f'{PROJ}/Reconstruction/cache/sam30_masks/player_masks_sam30/{M}'
try:
    with open(f'{MASK_DIR}/links.json') as f: MASK_LINKS = json.load(f)
except Exception:
    MASK_LINKS = {}

@functools.lru_cache(maxsize=8)
def load_mask_clip(base):
    with gzip.open(f'{MASK_DIR}/masks/{M}__{base}.json.gz', 'rt') as fp:
        d = json.load(fp)
    return {e['framenum']: e['objects'] for e in d['frames']}

def get_sam3_mask(f_abs, jersey):
    base = int(f_abs // 100 * 100)
    sess = MASK_LINKS.get(str(base), {})
    target_oid = None
    for oid, info in sess.items():
        if info.get('player') == jersey:
            target_oid = int(oid); break
    if target_oid is None: return None
    try:
        objs = load_mask_clip(base).get(f_abs)
    except Exception:
        return None
    if not objs: return None
    for o in objs:
        if o['obj_id'] == target_oid and 'rle' in o:
            return coco_mask.decode(o['rle'])
    return None

# 4. SMPL forward ----------------------------------------------------------
def smpl_canonical(body_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.zeros(3).unsqueeze(0))
    return out.joints[0, :24].numpy()

HIP = 0.95

def raw_yaw_from_hmr2_orient(orient_aa):
    from scipy.spatial.transform import Rotation as SciRot
    R = SciRot.from_rotvec(orient_aa)
    up = np.array([0.0, -1.0, 0.0])
    fwd = R.apply(np.array([0.0, 0.0, 1.0]))
    fwd_h = fwd - np.dot(fwd, up) * up
    n = np.linalg.norm(fwd_h)
    if n < 1e-6: return 0.0
    fwd_h /= n
    return float(np.rad2deg(np.arctan2(fwd_h[2], fwd_h[0])))

# 5. Y sign detection ------------------------------------------------------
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

# 6. Cache per-player-per-frame joint arrays + yaw candidates + mask scores
def joints_at_yaw(jl, wx, wy, yaw_deg):
    yaw_rad = np.deg2rad(yaw_deg)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    scene = np.zeros_like(jl)
    scene[:, 0] = wx + (c * jl[:, 0] + s * jl[:, 2])
    scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
    scene[:, 2] = -wy + (-s * jl[:, 0] + c * jl[:, 2])
    return scene

def project_scene_to_px(scene_joints):
    court = np.zeros_like(scene_joints, dtype=np.float64)
    court[:, 0] = scene_joints[:, 0]
    court[:, 1] = -scene_joints[:, 2]
    court[:, 2] = scene_joints[:, 1]
    return project_world_pts(court)

def mask_score(px_joints, mask):
    """Fraction of limb joints landing inside mask."""
    H, W = mask.shape
    hit = 0; total = 0
    for k in LIMB_JOINTS:
        x, y = int(round(px_joints[k, 0])), int(round(px_joints[k, 1]))
        if 0 <= x < W and 0 <= y < H:
            total += 1
            if mask[y, x] > 0:
                hit += 1
    return hit, total

per_player_yaw_raw = {}
per_player_speed   = {}
per_player_veldir  = {}
per_player_balldir = {}
per_player_present = {}
per_player_mask_pick = {}  # +1: candidate A (raw), -1: candidate B (raw+180), 0: no signal
mask_hits_a = {j: 0 for j in JERSEYS}
mask_hits_b = {j: 0 for j in JERSEYS}
mask_seen   = {j: 0 for j in JERSEYS}

for j in JERSEYS:
    yaws, speeds, veldirs, balldirs, pres, mask_picks = [], [], [], [], [], []
    j_tracks = tracks_by[j]
    for f in range(f_start, f_end + 1):
        idx = f - fmin_series
        p = bool(world[f'{j}/present'][idx])
        pres.append(p)
        raw_y = 0.0
        if p:
            orient = world[f'{j}/global_orient_axisangle'][idx]
            raw_y = raw_yaw_from_hmr2_orient(orient)
        yaws.append(raw_y)

        # velocity + ball dirs
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            vx, vy = float(row.vx), float(row.vy)
            sp = float(np.hypot(vx, vy))
            speeds.append(sp)
            veldirs.append(float(np.rad2deg(np.arctan2(-vy, vx))))
            if f in ball.index:
                br = ball.loc[f]
                dx = float(br.x_m) - float(row.x_m)
                dz = -(float(br.y_m) - float(row.y_m))
                d  = float(np.hypot(dx, dz))
                balldirs.append(float(np.rad2deg(np.arctan2(dz, dx)))
                                if d > 0.3 else np.nan)
            else:
                balldirs.append(np.nan)
        else:
            speeds.append(0.0); veldirs.append(np.nan); balldirs.append(np.nan)

        # SAM3 mask scoring — uses the iso-focal recalibration.
        pick = 0
        if p and f in j_tracks.index:
            mk = get_sam3_mask(f, j)
            if mk is not None:
                body_aa = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
                betas   = world[f'{j}/betas'][idx]
                jl = smpl_canonical(body_aa, betas)
                row = j_tracks.loc[f]
                wx, wy = float(row.x_m), float(row.y_m)
                scene_a = joints_at_yaw(jl, wx, wy, raw_y)
                scene_b = joints_at_yaw(jl, wx, wy, raw_y + 180.0)
                px_a = project_scene_to_px(scene_a)
                px_b = project_scene_to_px(scene_b)
                hit_a, tot_a = mask_score(px_a, mk)
                hit_b, tot_b = mask_score(px_b, mk)
                if tot_a >= 6 and tot_b >= 6:
                    mask_hits_a[j] += hit_a; mask_hits_b[j] += hit_b
                    mask_seen[j] += 1
                    if hit_a - hit_b >= MASK_MIN_MARGIN:
                        pick = +1
                    elif hit_b - hit_a >= MASK_MIN_MARGIN:
                        pick = -1
        mask_picks.append(pick)

    per_player_yaw_raw[j] = np.array(yaws)
    per_player_speed[j]   = np.array(speeds)
    per_player_veldir[j]  = np.array(veldirs)
    per_player_balldir[j] = np.array(balldirs)
    per_player_present[j] = np.array(pres, dtype=bool)
    per_player_mask_pick[j] = np.array(mask_picks, dtype=int)

print('Per-jersey SAM3 mask picks (frames with signal / present):')
for j in JERSEYS:
    picks = per_player_mask_pick[j]
    n_pick = int(np.sum(picks != 0))
    n_pres = int(np.sum(per_player_present[j]))
    n_seen = mask_seen[j]
    ha, hb = mask_hits_a[j], mask_hits_b[j]
    print(f'  {j}: mask-decided={n_pick}/{n_pres}  raw-wins={int(np.sum(picks>0))} '
          f'flip-wins={int(np.sum(picks<0))}  (sum limbs-in-mask A={ha} B={hb} over {n_seen} frames)')

def circ_dist(a, b):
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)

# 7. Resolve ±180 sign: mask (if decisive) > ball > velocity > previous > raw
per_player_yaw = {}
for j in JERSEYS:
    raw = per_player_yaw_raw[j]
    speed = per_player_speed[j]
    veldir = per_player_veldir[j]
    balldir = per_player_balldir[j]
    pres = per_player_present[j]
    mpick = per_player_mask_pick[j]
    N = len(raw)
    resolved = np.zeros(N)
    last = None
    for i in range(N):
        if not pres[i]:
            resolved[i] = last if last is not None else 0.0
            continue
        cand_a, cand_b = raw[i], raw[i] + 180.0
        if mpick[i] > 0:
            best = cand_a
        elif mpick[i] < 0:
            best = cand_b
        else:
            # Fallback: velocity direction if moving, else previous, else raw.
            # No ball anchor (ball tracking is unreliable).
            if speed[i] > SPEED_THRESH and not np.isnan(veldir[i]):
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

# 8. Bake scene ------------------------------------------------------------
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
        jl = smpl_canonical(body_aa, betas)
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)
        scene = joints_at_yaw(jl, wx, wy, per_player_yaw[j][f - f_start])
        frame_players[j] = np.round(scene, 4).tolist()
        px = project_scene_to_px(scene).round(1).tolist()
        reproj[j] = px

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
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   frames={len(frames)}')
