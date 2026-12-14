"""Bake R3F scene from SAM 3D Body (MHR) output.

- 3D view: pred_keypoints_3d (70 joints, body-local frame) translated to world (x, y)
  from tracks; Y flipped to scene y-up.
- 2D overlay: pred_keypoints_2d used DIRECTLY — image-space coords from MHR's own
  weak-perspective, no fisheye reprojection needed.
- Uses first 17 body kps + 6 feet for the drawn skeleton (skip hands/face detail).
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, json, pickle, subprocess

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa/r3f'
os.makedirs(OUT, exist_ok=True)
M, Q         = '664481WE', 'Q01'
JERSEYS      = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
CENTER_FRAME = 25210
WINDOW_HALF  = 90
FPS_VID      = 30.0
IMG_W, IMG_H = 1920, 1080

# MHR 70-kp layout (from sam_3d_body/metadata/mhr70.py — NOT COCO order):
#   0 nose, 1 l-eye, 2 r-eye, 3 l-ear, 4 r-ear
#   5 l-shoulder, 6 r-shoulder, 7 l-elbow, 8 r-elbow
#   9 l-hip, 10 r-hip, 11 l-knee, 12 r-knee, 13 l-ankle, 14 r-ankle
#   15 l-big-toe, 16 l-small-toe, 17 l-heel
#   18 r-big-toe, 19 r-small-toe, 20 r-heel
#   21-40 right hand (thumb, index, middle, ring, pinky × 4 joints), 41 r-wrist
#   42-61 left hand, 62 l-wrist
#   63 l-olecranon, 64 r-olecranon, 65 l-cubital-fossa, 66 r-cubital-fossa
#   67 l-acromion, 68 r-acromion, 69 neck
L_HIP, R_HIP, NECK, L_WRIST, R_WRIST = 9, 10, 69, 62, 41
MHR_EDGES = [
    # head/face
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 69),
    # shoulders + neck + torso
    (5, 69), (6, 69), (5, 9), (6, 10), (9, 10),
    # arms
    (5, 7), (7, 62), (6, 8), (8, 41),
    # legs
    (9, 11), (11, 13), (10, 12), (12, 14),
    # feet
    (13, 15), (13, 16), (13, 17), (14, 18), (14, 19), (14, 20),
]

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

# 2. Load MHR + tracks
import pandas as pd
mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_results.pkl', 'rb'))
results = mhr['results']

tracks = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')
tracks_by = {j: tracks[tracks.jersey == j].set_index('frame') for j in JERSEYS}
ball = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_ball.parquet').set_index('frame')

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}_iso.json'))
court_w, court_h = float(cal['court_size_m'][0]), float(cal['court_size_m'][1])
K = np.array(cal['K'], dtype=np.float64)
D = np.array(cal['D'], dtype=np.float64)
Rcam = np.array(cal['R'], dtype=np.float64)
tcam = np.array(cal['t'], dtype=np.float64).reshape(3, 1)
import cv2
rvec, _ = cv2.Rodrigues(Rcam)

def project_world_pts(pts_world):
    proj, _ = cv2.fisheye.projectPoints(pts_world.reshape(-1, 1, 3),
                                        rvec, tcam, K, D)
    return proj.reshape(-1, 2)

# 3. Determine Y sign from MHR joints — head is negative-y in body frame if y-up.
def detect_y_sign():
    dys = []
    for f_str, per_j in list(results.items())[::30]:
        for j, out in per_j.items():
            k3 = out['pred_keypoints_3d']
            head_y = float(k3[0, 1])       # nose
            hip_y  = float((k3[L_HIP, 1] + k3[R_HIP, 1]) / 2)
            dys.append(head_y - hip_y)
    return (1.0 if np.mean(dys) > 0 else -1.0), float(np.mean(dys))
Y_SIGN, mean_dy = detect_y_sign()
print(f'Y sign (MHR body frame): {Y_SIGN}   (head-hip dy = {mean_dy:+.3f})')
HIP = 0.95

JERSEY_COLORS = {
    'R1': '#e64a3a', 'R2': '#f0684a', 'R3': '#f47c62',
    'R4': '#f89078', 'R5': '#fca48d',
    'B1': '#3a63e6', 'B2': '#4a75f0', 'B3': '#6288f4',
    'B4': '#7a9bf8', 'B5': '#92aefc',
}

# 4. Bake
f_start = CENTER_FRAME - WINDOW_HALF
f_end   = CENTER_FRAME + WINDOW_HALF
frames = []
for f in range(f_start, f_end + 1):
    per_j = results.get(str(f), {})
    frame_players = {}
    reproj = {}
    for j in JERSEYS:
        out = per_j.get(j)
        if out is None:
            frame_players[j] = None
            continue
        k3 = out['pred_keypoints_3d']         # (70, 3) body-local
        k2 = out['pred_keypoints_2d']         # (70, 2) image px
        # World position from tracks (fall back to 0 if missing).
        j_tracks = tracks_by[j]
        wx, wy = (0.0, 0.0)
        if f in j_tracks.index:
            row = j_tracks.loc[f]
            wx, wy = float(row.x_m), float(row.y_m)
        # Center MHR joints on hips, then translate to world x/y.
        # Body local: X right, Y down/up (Y_SIGN), Z fwd.
        # Scene: X court-x, Y up (HIP + Y_SIGN * (jl.y - hip.y)), Z = -court-y.
        hip_local = (k3[L_HIP] + k3[R_HIP]) / 2.0
        scene = np.zeros_like(k3)
        scene[:, 0] = wx + (k3[:, 0] - hip_local[0])
        scene[:, 1] = HIP + Y_SIGN * (k3[:, 1] - hip_local[1])
        scene[:, 2] = -wy + (k3[:, 2] - hip_local[2])
        frame_players[j] = np.round(scene, 4).tolist()
        # 2D overlay: use MHR image-space kps DIRECTLY.
        reproj[j] = np.round(k2, 1).tolist()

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
    'edges':       MHR_EDGES,
    'court':       {'w': court_w, 'h': court_h},
    'imageSize':   [IMG_W, IMG_H],
    'jerseys':     JERSEYS,
    'colors':      JERSEY_COLORS,
    'frames':      frames,
    'skeleton':    'mhr70_body_feet',
}
with open(f'{OUT}/scene.json', 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print(f'wrote scene {os.path.getsize(f"{OUT}/scene.json")/1e6:.2f} MB   frames={len(frames)}')
