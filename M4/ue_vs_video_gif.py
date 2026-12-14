"""Side-by-side comparison GIF: what we send to UE vs what's in the video.

Left panel:  3D SMPL skeleton reconstructed from the *exported pelvis-relative
             quats* (i.e. what UE Manny should reproduce). Rendered from a fixed
             front-view camera at fixed scale — no camera drift.
Right panel: the video crop with the 2D projected skeleton overlaid, so we can
             see whether the exported pose actually matches the player.

The two panels should look the same. If they don't, either the export or the
UE retarget is broken; if they do but the UE viewport doesn't match, the bug
is in the C++ retarget.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, cv2, os, torch, warnings, json, functools
warnings.filterwarnings('ignore')
from smplx import SMPL
from PIL import Image
from scipy.ndimage import gaussian_filter1d

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa'
M, Q, JERSEY = '664481WE', 'Q01', 'R1'
FMIN_BATCH = 11220
CENTER_FRAME = 25210
START_S = (CENTER_FRAME - FMIN_BATCH - 60) / 30.0
DUR_S, FPS_OUT = 6.0, 15
FPS_VID = 30.0
CROP_W, CROP_H = 300, 460
GIF_SCALE = 0.55

# SMPL kinematic tree + bone edges for skeleton drawing
SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
hmr   = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2_sam30.npz')
fmin  = int(world['frame_range'][0])

# SMPL model (used to get joint 3D positions given axis-angle)
smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False)
smpl.eval()

def smpl_joints_zero_orient(body_aa, betas):
    """Joints in SMPL local frame with global_orient=0 (person canonical facing).
    This mirrors what we ship to UE — the actor yaw handles world orientation.
    """
    zero_orient = np.zeros(3, dtype=np.float32)
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(zero_orient).unsqueeze(0))
    return out.joints[0, :24].numpy()

def smpl_joints_with_orient(body_aa, orient_aa, betas):
    """Joints with the recovered orient — used for 2D projection into the crop."""
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(orient_aa).unsqueeze(0))
    return out.joints[0, :24].numpy()

# 2D projection setup (same weak-perspective smoothing as five_panel_gif)
bbox_all  = hmr[f'{JERSEY}/bbox'].astype(np.float32)
cam_t_all = hmr[f'{JERSEY}/pred_cam_t'].astype(np.float32)
present   = hmr[f'{JERSEY}/present']
for i in range(1, len(bbox_all)):
    if not present[i]: bbox_all[i], cam_t_all[i] = bbox_all[i-1], cam_t_all[i-1]
bcx = (bbox_all[:,0]+bbox_all[:,2])/2; bcy = (bbox_all[:,1]+bbox_all[:,3])/2
bsize = np.maximum(bbox_all[:,2]-bbox_all[:,0], bbox_all[:,3]-bbox_all[:,1])
SIG = 12.0
bs_sm = np.exp(gaussian_filter1d(np.log(np.clip(bsize,1,None)), SIG))
cz_sm = np.exp(gaussian_filter1d(np.log(np.clip(cam_t_all[:,2],0.5,None)), SIG))
cx_sm = gaussian_filter1d(bcx, SIG); cy_sm = gaussian_filter1d(bcy, SIG)
tx_sm = gaussian_filter1d(cam_t_all[:,0], SIG); ty_sm = gaussian_filter1d(cam_t_all[:,1], SIG)

def project(j3d, idx):
    F = 5000.0
    v = j3d + np.array([tx_sm[idx], ty_sm[idx], cz_sm[idx]])
    uv = v[:, :2] / v[:, 2:]
    return uv * F * (bs_sm[idx] / 256.0) + np.array([cx_sm[idx], cy_sm[idx]])

# 3D-to-2D orthographic projection for the left "clean" panel.
# SMPL frame: +X right, +Y up, +Z forward. HMR2 outputs are y-DOWN so we flip
# the y sign for display. Camera looks along -Z toward the person.
LEFT_PANEL_SCALE = 220.0   # px per meter
def ortho_2d(joints3d, panel_w, panel_h):
    xs = joints3d[:, 0] * LEFT_PANEL_SCALE + panel_w / 2
    ys = joints3d[:, 1] * LEFT_PANEL_SCALE + panel_h / 2
    return np.stack([xs, ys], axis=1)

def draw_skeleton(canvas, pts2d, color, edges=SMPL_EDGES):
    pts = pts2d.astype(int)
    for a, b in edges:
        cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for k in range(24):
        cv2.circle(canvas, tuple(pts[k]), 3, color, -1)

cap = cv2.VideoCapture(f'{PROJ}/Video/{M}_deid.mp4')
f_start = fmin + int(START_S * FPS_VID)
f_end   = fmin + int((START_S + DUR_S) * FPS_VID)
step = int(round(FPS_VID / FPS_OUT))
frames_pil = []

for f_abs in range(f_start, f_end+1, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
    ok, img = cap.read()
    if not ok: break
    idx = f_abs - fmin
    if not bool(world[f'{JERSEY}/present'][idx]): continue

    body_aa   = world[f'{JERSEY}/body_pose_axisangle'][idx].reshape(-1)
    orient_aa = world[f'{JERSEY}/global_orient_axisangle'][idx]
    beta      = world[f'{JERSEY}/betas'][idx]

    # LEFT: SMPL joints with zero orient — this is what UE should reproduce.
    j3d_ue = smpl_joints_zero_orient(body_aa, beta)
    left = np.full((CROP_H, CROP_W, 3), 30, dtype=np.uint8)
    # HMR2 SMPL frame: y-down. Flip y so head appears at top of the panel.
    j2d_left = ortho_2d(j3d_ue * np.array([1.0, -1.0, 1.0]), CROP_W, CROP_H)
    draw_skeleton(left, j2d_left, (120, 220, 120))
    cv2.putText(left, 'UE INPUT (SMPL zero orient)', (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)

    # RIGHT: video crop with projected skeleton (WITH orient so it lands on the player).
    cx_i = int(cx_sm[idx]); cy_i = int(cy_sm[idx])
    x0 = max(0, cx_i - CROP_W//2); y0 = max(0, cy_i - CROP_H//2)
    x1 = min(1920, x0 + CROP_W); y1 = min(1080, y0 + CROP_H)
    right = img[y0:y1, x0:x1].copy()
    pad_x = CROP_W - (x1 - x0); pad_y = CROP_H - (y1 - y0)
    if pad_x or pad_y:
        right = cv2.copyMakeBorder(right, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT)

    j3d_vid = smpl_joints_with_orient(body_aa, orient_aa, beta)
    p2 = project(j3d_vid, idx).astype(int) - np.array([x0, y0])
    draw_skeleton(right, p2, (60, 60, 220))
    cv2.putText(right, 'VIDEO + projected skel', (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

    combo = np.hstack([left, right])
    combo = cv2.resize(combo, None, fx=GIF_SCALE, fy=GIF_SCALE,
                       interpolation=cv2.INTER_AREA)
    frames_pil.append(Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB)))
cap.release()

out = f'{OUT}/ue_vs_video_{JERSEY}_f{CENTER_FRAME}.gif'
frames_pil[0].save(out, save_all=True, append_images=frames_pil[1:],
                   duration=int(1000/FPS_OUT), loop=0, optimize=True)
print(f'wrote {out}  {os.path.getsize(out)} bytes  ({len(frames_pil)} frames)')
