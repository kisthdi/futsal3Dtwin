"""Bake R3F scene from WHAM output.

Steps:
  1. Load WHAM's per-track SMPL params (from /tmp/wham_out/clip/wham_output.pkl)
     and per-track 2D bboxes (from tracking_results.pth).
  2. Match each WHAM track to one of our jerseys (R1..B5) by comparing
     bbox 2D centers against our jerseys' world positions reprojected through
     the fisheye calibration.
  3. Emit scene.json in the format the existing R3F page consumes.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, torch, warnings, subprocess, joblib
warnings.filterwarnings('ignore')
from smplx import SMPL
from scipy.optimize import linear_sum_assignment
import pandas as pd
import cv2

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa/r3f'
os.makedirs(OUT, exist_ok=True)
M, Q          = '664481WE', 'Q01'
JERSEYS       = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
FMIN_BATCH    = 11220
CENTER_FRAME  = 25210
WINDOW_HALF   = 90
FPS_VID       = 30.0
CLIP_START_F  = CENTER_FRAME - WINDOW_HALF        # abs video frame at wham idx 0
WHAM_CLIP_W   = 768                                # clip.mp4 was scaled to 768 wide
ORIG_W        = 1920
BBOX_SCALE    = ORIG_W / WHAM_CLIP_W               # 2.5

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

# 1. Load WHAM outputs -----------------------------------------------------
wham = joblib.load('/tmp/wham_out/clip/wham_output.pkl')
tracking = joblib.load('/tmp/wham_out/clip/tracking_results.pth')
wham_ids = sorted(wham.keys())
print(f'WHAM tracks: {wham_ids}')

# 2. Load tracks + fisheye calibration -------------------------------------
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

# 3. Match WHAM tracks to jerseys -----------------------------------------
# For each WHAM track: compute median bbox center (in original 1920x1080 space).
# For each jersey: reproject median world position (in the WHAM frame span)
# through the fisheye. Assignment via Hungarian on 2D distance.
def median_bbox_center_original(track_id):
    bb = tracking[track_id]['bbox']         # (N, 3) = (cx, cy, s) in 768x432
    fids = tracking[track_id]['frame_id']
    cx, cy = np.median(bb[:, 0]), np.median(bb[:, 1])
    scale_x = ORIG_W / WHAM_CLIP_W
    # clip height is 432 for a 1920x1080 source scaled to 768; use same factor.
    return np.array([cx * scale_x, cy * scale_x])

def jersey_median_repro(jersey):
    j_tracks = tracks_by[jersey]
    frames_in_window = [f for f in j_tracks.index
                        if CLIP_START_F <= f <= CLIP_START_F + 2 * WINDOW_HALF]
    if not frames_in_window:
        return None
    xs, ys = [], []
    for f in frames_in_window:
        row = j_tracks.loc[f]
        xs.append(float(row.x_m)); ys.append(float(row.y_m))
    x_m, y_m = np.median(xs), np.median(ys)
    px = project_world_pts(np.array([[x_m, y_m, 0.95]]))[0]
    return px

wham_centers = {tid: median_bbox_center_original(tid) for tid in wham_ids}
jersey_pos   = {j: jersey_median_repro(j) for j in JERSEYS
                if jersey_median_repro(j) is not None}

# Build cost matrix and solve Hungarian
J = list(jersey_pos.keys())
T = list(wham_ids)
cost = np.zeros((len(J), len(T)))
for i, j in enumerate(J):
    jp = jersey_pos[j]
    for k, tid in enumerate(T):
        wc = wham_centers[tid]
        cost[i, k] = float(np.linalg.norm(jp - wc))
row_ind, col_ind = linear_sum_assignment(cost)
match = {}   # jersey -> wham_track_id
for i, k in zip(row_ind, col_ind):
    # Reject far matches (>150 px = about 4 body widths)
    if cost[i, k] < 200:
        match[J[i]] = T[k]
print('Jersey -> WHAM track match:')
for j in JERSEYS:
    if j in match:
        print(f'  {j:3s} -> {match[j]:3d}   (cost={cost[J.index(j), T.index(match[j])]:.1f}px)')
    else:
        print(f'  {j:3s} -> (unmatched)')

# 4. Build the per-frame scene payload ------------------------------------
# WHAM 'pose' is [72] axis-angle per frame; [0:3] is global_orient, [3:72] is body.
# WHAM's frame_ids are 0-indexed w.r.t. the clip, so abs = CLIP_START_F + fid.
# We compute SMPL joints per frame per matched jersey using WHAM's pose + betas.
smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False)
smpl.eval()

def wham_joints(pose72, betas10):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas10).unsqueeze(0).float(),
                   body_pose=torch.tensor(pose72[3:72]).unsqueeze(0).float(),
                   global_orient=torch.tensor(pose72[0:3]).unsqueeze(0).float())
    return out.joints[0, :24].numpy()

# Sign detection using WHAM's own outputs
def detect_y_sign():
    dys = []
    for tid in T[:3]:
        d = wham[tid]
        for i in range(0, len(d['pose']), 20):
            j = wham_joints(d['pose'][i], d['betas'][i])
            dys.append(j[15, 1] - j[0, 1])
    return (1.0 if np.mean(dys) > 0 else -1.0), float(np.mean(dys))
Y_SIGN, mean_dy = detect_y_sign()
print(f'Y sign (WHAM output): {Y_SIGN}  (head-pelvis {mean_dy:+.3f})')
HIP = 0.95

# Index WHAM outputs by frame within track
wham_by_frame = {}
for tid, d in wham.items():
    for k, fid in enumerate(d['frame_ids']):
        wham_by_frame[(tid, int(fid))] = k

JERSEY_COLORS = {
    'R1': '#e64a3a', 'R2': '#f0684a', 'R3': '#f47c62',
    'R4': '#f89078', 'R5': '#fca48d',
    'B1': '#3a63e6', 'B2': '#4a75f0', 'B3': '#6288f4',
    'B4': '#7a9bf8', 'B5': '#92aefc',
}

f_start = CLIP_START_F
f_end   = CLIP_START_F + 2 * WINDOW_HALF
frames = []
for f in range(f_start, f_end + 1):
    fid = f - CLIP_START_F                   # WHAM frame index
    frame_players = {}
    reproj = {}
    for j in JERSEYS:
        tid = match.get(j)
        if tid is None or (tid, fid) not in wham_by_frame:
            frame_players[j] = None
            continue
        k = wham_by_frame[(tid, fid)]
        pose = wham[tid]['pose'][k]          # (72,)
        betas = wham[tid]['betas'][k]         # (10,)
        jl = wham_joints(pose, betas)         # (24, 3) in WHAM's SMPL frame

        # World position from tracking (jersey-labeled) — WHAM's trans is per-crop.
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)

        # Scene coords: X = court X, Y = up (Y_SIGN * jl.y + HIP), Z = -court Y
        scene = np.zeros_like(jl)
        scene[:, 0] = wx + jl[:, 0]
        scene[:, 1] = HIP + Y_SIGN * jl[:, 1]
        scene[:, 2] = -wy + jl[:, 2]
        frame_players[j] = np.round(scene, 4).tolist()

        # 2D reproj: scene -> court -> fisheye
        court = np.zeros_like(scene, dtype=np.float64)
        court[:, 0] = scene[:, 0]
        court[:, 1] = -scene[:, 2]
        court[:, 2] = scene[:, 1]
        px = project_world_pts(court).round(1).tolist()
        reproj[j] = px

    if f in ball.index:
        br = ball.loc[f]
        bp = [float(br.x_m), float(br.z_m), -float(br.y_m)]
        bpx = project_world_pts(np.array([[float(br.x_m), float(br.y_m), float(br.z_m)]])).round(1)[0].tolist()
    else:
        bp = None; bpx = None
    frames.append({'players': frame_players, 'ball': bp, 'reproj': reproj, 'ball_px': bpx})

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
