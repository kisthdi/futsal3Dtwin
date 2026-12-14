"""All-players 2x5 grid GIF centered on frame 25210: one crop per jersey
with smoothed SMPL skeleton overlaid."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, cv2, os, torch, warnings, json, functools
warnings.filterwarnings('ignore')
from smplx import SMPL
from PIL import Image
from scipy.ndimage import gaussian_filter1d

PROJ = PROJECT_ROOT
OUT = f'{PROJ}/Reconstruction/qa'
M, Q = '664481WE', 'Q01'
JERSEYS = ['R1','R2','R3','R4','R5','B1','B2','B3','B4','B5']
FMIN_BATCH = 11220
CENTER_FRAME = 25210
START_S = (CENTER_FRAME - FMIN_BATCH - 60) / 30.0
DUR_S, FPS_OUT = 6.0, 12
FPS_VID = 30.0
CROP_W, CROP_H = 180, 300
GIF_SCALE = 0.42

sm  = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
hmr = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2_sam30.npz')
fmin = int(sm['frame_range'][0])

smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False)
smpl.eval()
def smpl_joints(body_aa, orient_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(orient_aa).unsqueeze(0))
    return out.joints[0, :24].numpy()

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),
              (2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),
              (14,17),(17,19),(19,21),(21,23)]

# per-jersey smoothed bbox/cam_t series for projection
def build_series(J):
    bbox = hmr[f'{J}/bbox'].astype(np.float32)
    ct   = hmr[f'{J}/pred_cam_t'].astype(np.float32)
    pr   = hmr[f'{J}/present']
    for i in range(1, len(bbox)):
        if not pr[i]: bbox[i], ct[i] = bbox[i-1], ct[i-1]
    bcx = (bbox[:,0]+bbox[:,2])/2; bcy = (bbox[:,1]+bbox[:,3])/2
    bs  = np.maximum(bbox[:,2]-bbox[:,0], bbox[:,3]-bbox[:,1])
    SIG=12.0
    return dict(
        bs=np.exp(gaussian_filter1d(np.log(np.clip(bs,1,None)), SIG)),
        cz=np.exp(gaussian_filter1d(np.log(np.clip(ct[:,2],0.5,None)), SIG)),
        cx=gaussian_filter1d(bcx, SIG), cy=gaussian_filter1d(bcy, SIG),
        tx=gaussian_filter1d(ct[:,0], SIG), ty=gaussian_filter1d(ct[:,1], SIG),
    )
S = {J: build_series(J) for J in JERSEYS}

def project(j3d, idx, s):
    F = 5000.0
    v = j3d + np.array([s['tx'][idx], s['ty'][idx], s['cz'][idx]])
    uv = v[:, :2] / v[:, 2:]
    return uv * F * (s['bs'][idx] / 256.0) + np.array([s['cx'][idx], s['cy'][idx]])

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
    tiles = []
    for J in JERSEYS:
        s = S[J]
        cx_i = int(s['cx'][idx]); cy_i = int(s['cy'][idx])
        x0 = max(0, cx_i - CROP_W//2); y0 = max(0, cy_i - CROP_H//2)
        x1 = min(1920, x0 + CROP_W); y1 = min(1080, y0 + CROP_H)
        pad_x = CROP_W - (x1 - x0); pad_y = CROP_H - (y1 - y0)
        panel = img[y0:y1, x0:x1].copy()
        if pad_x or pad_y:
            panel = cv2.copyMakeBorder(panel, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT)

        if bool(sm[f'{J}/present'][idx]):
            b_aa = sm[f'{J}/body_pose_axisangle'][idx].reshape(-1)
            o_aa = sm[f'{J}/global_orient_axisangle'][idx]
            beta = sm[f'{J}/betas'][idx]
            j3d = smpl_joints(b_aa, o_aa, beta)
            p2 = project(j3d, idx, s).astype(int)
            off = np.array([x0, y0])
            color = (60,60,220) if J.startswith('R') else (220,120,60)
            for a, b in SMPL_EDGES:
                cv2.line(panel, tuple(p2[a]-off), tuple(p2[b]-off), color, 2, cv2.LINE_AA)
            for k in range(24):
                cv2.circle(panel, tuple(p2[k]-off), 3, color, -1)
        else:
            cv2.putText(panel, 'not present', (8, CROP_H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1, cv2.LINE_AA)

        cv2.rectangle(panel, (0,0), (CROP_W-1, CROP_H-1),
                      (0,0,255) if J.startswith('R') else (255,100,0), 2)
        cv2.putText(panel, J, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(panel, J, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,0,220) if J.startswith('R') else (220,100,0), 2, cv2.LINE_AA)
        tiles.append(panel)

    row1 = np.hstack(tiles[:5])
    row2 = np.hstack(tiles[5:])
    combo = np.vstack([row1, row2])
    combo = cv2.resize(combo, None, fx=GIF_SCALE, fy=GIF_SCALE,
                       interpolation=cv2.INTER_AREA)
    frames_pil.append(Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB)))
cap.release()

out = f'{OUT}/all_players_grid_f25210.gif'
frames_pil[0].save(out, save_all=True, append_images=frames_pil[1:],
                   duration=int(1000/FPS_OUT), loop=0, optimize=True)
print(f'wrote {out}  {os.path.getsize(out)} bytes  ({len(frames_pil)} frames)')
