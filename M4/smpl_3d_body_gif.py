"""Ground-truth diagnostic: render R1's SMPL body (mesh + skeleton) from the
exported world-smoothed pose, plus a video crop that follows R1 via the fisheye
reprojection of tracked (x_m, y_m). If the SMPL body here looks like natural
running/kicking, the pose recovery is correct and any weirdness in UE is
downstream.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, os, torch, warnings, cv2, json, gzip, functools
warnings.filterwarnings('ignore')
from smplx import SMPL
from PIL import Image
import pandas as pd
from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa'
M, Q, JERSEY = '664481WE', 'Q01', 'R1'
FMIN_BATCH = 11220
CENTER_FRAME = 25210
START_S = (CENTER_FRAME - FMIN_BATCH - 60) / 30.0
DUR_S, FPS_OUT = 6.0, 5         # slower playback
FPS_VID = 30.0
PANEL_W, PANEL_H = 420, 720     # taller so full body + head + toe fits
SCALE = 310.0                   # smaller so full body fits vertically
VID_CROP_W, VID_CROP_H = 320, 720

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

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
tracks = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')
r1_tracks = tracks[tracks.jersey == JERSEY].set_index('frame')

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}.json'))
K = np.array(cal['K'], dtype=np.float64)
D = np.array(cal['D'], dtype=np.float64)
R = np.array(cal['R'], dtype=np.float64)
t = np.array(cal['t'], dtype=np.float64).reshape(3, 1)
rvec, _ = cv2.Rodrigues(R)

def project_world(pts_world):
    proj, _ = cv2.fisheye.projectPoints(pts_world.reshape(-1, 1, 3),
                                        rvec, t, K, D)
    return proj.reshape(-1, 2)

smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False)
smpl.eval()

def smpl_forward(body_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.zeros(1, 3))
    return out.vertices[0].numpy(), out.joints[0, :24].numpy()

def draw_body(panel, verts, joints, yaw_deg):
    """Render at camera azimuth yaw_deg around SMPL Y axis.
    yaw=0 → front (X, -Y), yaw=90 → side (Z, -Y). SMPL y-up → negate for image y-down."""
    ph, pw = panel.shape[:2]
    cx, cy = pw // 2, ph // 2 + 30
    a = np.deg2rad(yaw_deg)
    ca, sa = np.cos(a), np.sin(a)
    # X screen = X*cos + Z*sin ; Y screen = -Y (up in image)
    v2 = np.stack([verts[:, 0] * ca + verts[:, 2] * sa,
                   -verts[:, 1]], -1)
    j2 = np.stack([joints[:, 0] * ca + joints[:, 2] * sa,
                   -joints[:, 1]], -1)
    v2 = (v2 * SCALE + np.array([cx, cy])).astype(int)
    j2 = (j2 * SCALE + np.array([cx, cy])).astype(int)
    for x, y in v2:
        if 0 <= x < pw and 0 <= y < ph:
            panel[y, x] = (180, 200, 220)
    for a2, b2 in SMPL_EDGES:
        cv2.line(panel, tuple(j2[a2]), tuple(j2[b2]), (60, 220, 60), 2, cv2.LINE_AA)
    for k in range(24):
        cv2.circle(panel, tuple(j2[k]), 3, (60, 60, 220), -1)

f_start = FMIN_BATCH + int(START_S * FPS_VID)
f_end   = FMIN_BATCH + int((START_S + DUR_S) * FPS_VID)
step = int(round(FPS_VID / FPS_OUT))
frames_pil = []
fmin_series = int(world['frame_range'][0])

cap = cv2.VideoCapture(f'{PROJ}/Video/{M}_deid.mp4')
vidw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vidh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

def render_one_frame(f_abs, yaw_front=0.0, yaw_side=90.0, pause_label=None):
    """Render a single combo frame. If yaw_front/yaw_side deviate from 0/90,
    both SMPL panels rotate together — used for the 360° pause."""
    idx = f_abs - fmin_series
    if not bool(world[f'{JERSEY}/present'][idx]): return None
    body_aa = world[f'{JERSEY}/body_pose_axisangle'][idx].reshape(-1)
    beta    = world[f'{JERSEY}/betas'][idx]
    verts, joints = smpl_forward(body_aa, beta)

    front = np.full((PANEL_H, PANEL_W, 3), 30, dtype=np.uint8)
    side  = np.full((PANEL_H, PANEL_W, 3), 30, dtype=np.uint8)
    draw_body(front, verts, joints, yaw_front)
    draw_body(side,  verts, joints, yaw_side)
    lbl_f = pause_label or f'FRONT (yaw={int(yaw_front)}°)'
    lbl_s = pause_label or f'SIDE (yaw={int(yaw_side)}°)'
    cv2.putText(front, lbl_f, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv2.LINE_AA)
    cv2.putText(side, lbl_s, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv2.LINE_AA)
    return front, side


def render_full_frame(f_abs, yaw_front=0.0, yaw_side=90.0, video_lock_frame=None):
    result = render_one_frame(f_abs, yaw_front, yaw_side)
    if result is None: return None
    front, side = result
    show_f = video_lock_frame if video_lock_frame is not None else f_abs
    cap.set(cv2.CAP_PROP_POS_FRAMES, show_f)
    ok, img = cap.read()
    if ok and show_f in r1_tracks.index:
        row = r1_tracks.loc[show_f]
        head_world = np.array([[float(row.x_m), float(row.y_m), 1.7]])
        foot_world = np.array([[float(row.x_m), float(row.y_m), 0.0]])
        head_px = project_world(head_world)[0]
        foot_px = project_world(foot_world)[0]
        cx_i = int((head_px[0] + foot_px[0]) / 2)
        cy_i = int((head_px[1] + foot_px[1]) / 2)
        x0 = max(0, cx_i - VID_CROP_W // 2); y0 = max(0, cy_i - VID_CROP_H // 2)
        x1 = min(vidw, x0 + VID_CROP_W); x0 = x1 - VID_CROP_W
        y1 = min(vidh, y0 + VID_CROP_H); y0 = y1 - VID_CROP_H
        crop = img[y0:y1, x0:x1].copy()
        mk = get_sam3_mask(show_f, JERSEY)
        if mk is not None:
            mk_crop = mk[y0:y1, x0:x1]
            tint = np.zeros_like(crop); tint[..., 1] = 220
            a = 0.55 * mk_crop[..., None]
            crop = (crop * (1 - a) + tint * a).astype(np.uint8)
        crop = cv2.resize(crop, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        lbl = f'VIDEO + SAM3.0 (f={show_f})'
        if video_lock_frame is not None:
            lbl += '  [PAUSED]'
        cv2.putText(crop, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(crop, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255,255,255), 1, cv2.LINE_AA)
    else:
        crop = np.full((PANEL_H, PANEL_W, 3), 20, dtype=np.uint8)
    combo = np.hstack([front, side, crop])
    return Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB))


# Phase 1: normal playback from start to just before CENTER_FRAME.
for f_abs in range(f_start, CENTER_FRAME, step):
    im = render_full_frame(f_abs)
    if im is not None: frames_pil.append(im)

# Phase 2: 360° rotation pause at CENTER_FRAME.
ROT_STEP = 15   # degrees per frame -> 24 rotation frames = ~5 s at 5 fps
for yaw in range(0, 360, ROT_STEP):
    im = render_full_frame(CENTER_FRAME,
                           yaw_front=yaw, yaw_side=yaw + 90,
                           video_lock_frame=CENTER_FRAME)
    if im is not None: frames_pil.append(im)

# Phase 3: normal playback from CENTER_FRAME to end.
for f_abs in range(CENTER_FRAME, f_end + 1, step):
    im = render_full_frame(f_abs)
    if im is not None: frames_pil.append(im)

cap.release()

out = f'{OUT}/smpl_3d_body_R1_f{CENTER_FRAME}.gif'
frames_pil[0].save(out, save_all=True, append_images=frames_pil[1:],
                   duration=int(1000/FPS_OUT), loop=0, optimize=True)
print(f'wrote {out}  {os.path.getsize(out)} bytes  ({len(frames_pil)} frames)')
