"""R1 five-panel GIF: raw skel | smoothed skel | OLD SAM3 mask | NEW SAM3 mask | bbox context."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, cv2, os, torch, warnings, gzip, json, functools
warnings.filterwarnings('ignore')
from smplx import SMPL
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from pycocotools import mask as coco_mask
import pandas as pd

PROJ = PROJECT_ROOT
OUT = f'{PROJ}/Reconstruction/qa'
M, Q, JERSEY = '664481WE', 'Q01', 'R1'
FMIN_BATCH = 11220
CENTER_FRAME = 25210
START_S = (CENTER_FRAME - FMIN_BATCH - 60) / 30.0
DUR_S, FPS_OUT = 6.0, 15
FPS_VID = 30.0
CROP_W, CROP_H = 240, 350
CTX_W, CTX_H = 500, 780
GIF_SCALE = 0.36

raw = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_sam30.npz')
sm  = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
hmr = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2_sam30.npz')
fmin = int(raw['frame_range'][0])
df = pd.read_csv(f'{PROJ}/Reconstruction/cache/{M}_{Q}_old_position/position_analysis_result_R1.csv').set_index('framenum')

def get_old_mask(f_abs):
    return None  # OLD SAM3 mask cache lived in /tmp and was wiped on reboot

NEW_DIR = f'{PROJ}/Reconstruction/cache/sam30_masks/player_masks_sam30/664481WE'
with open(f'{NEW_DIR}/links.json') as f: NEW_LINKS = json.load(f)

@functools.lru_cache(maxsize=8)
def load_new_clip(base):
    with gzip.open(f'{NEW_DIR}/masks/{M}__{base}.json.gz','rt') as fp:
        d = json.load(fp)
    return {e['framenum']: e['objects'] for e in d['frames']}

def get_new_mask(f_abs, jersey=JERSEY):
    base = int(f_abs // 100 * 100)
    sess = NEW_LINKS.get(str(base), {})
    target_oid = None
    for oid, info in sess.items():
        if info.get('player') == jersey:
            target_oid = int(oid); break
    if target_oid is None: return None
    objs = load_new_clip(base).get(f_abs)
    if not objs: return None
    for o in objs:
        if o['obj_id'] == target_oid and 'rle' in o:
            return coco_mask.decode(o['rle'])
    return None

bbox_all  = hmr[f'{JERSEY}/bbox'].astype(np.float32)
cam_t_all = hmr[f'{JERSEY}/pred_cam_t'].astype(np.float32)
present   = hmr[f'{JERSEY}/present']
sam3_used_arr = (hmr[f'{JERSEY}/mask_source'] == 1)
for i in range(1, len(bbox_all)):
    if not present[i]: bbox_all[i], cam_t_all[i] = bbox_all[i-1], cam_t_all[i-1]
bcx = (bbox_all[:,0]+bbox_all[:,2])/2; bcy = (bbox_all[:,1]+bbox_all[:,3])/2
bsize = np.maximum(bbox_all[:,2]-bbox_all[:,0], bbox_all[:,3]-bbox_all[:,1])
SIG = 12.0
bs_sm = np.exp(gaussian_filter1d(np.log(np.clip(bsize,1,None)), sigma=SIG))
cz_sm = np.exp(gaussian_filter1d(np.log(np.clip(cam_t_all[:,2],0.5,None)), sigma=SIG))
cx_sm = gaussian_filter1d(bcx, sigma=SIG); cy_sm = gaussian_filter1d(bcy, sigma=SIG)
tx_sm = gaussian_filter1d(cam_t_all[:,0], sigma=SIG); ty_sm = gaussian_filter1d(cam_t_all[:,1], sigma=SIG)

smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral', num_betas=10, create_transl=False)
smpl.eval()
def smpl_joints(body_aa, orient_aa, betas):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(orient_aa).unsqueeze(0))
    return out.joints[0, :24].numpy()

def project(j3d, idx):
    FOCAL = 5000.0
    v = j3d + np.array([tx_sm[idx], ty_sm[idx], cz_sm[idx]])
    uv = v[:, :2] / v[:, 2:]
    return uv * FOCAL * (bs_sm[idx] / 256.0) + np.array([cx_sm[idx], cy_sm[idx]])

SMPL_EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),(1,4),(4,7),(7,10),(2,5),(5,8),(8,11),(9,13),(13,16),(16,18),(18,20),(20,22),(9,14),(14,17),(17,19),(19,21),(21,23)]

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
    if not bool(raw[f'{JERSEY}/present'][idx]): continue
    betas = raw[f'{JERSEY}/betas'][idx]
    used = bool(sam3_used_arr[idx])
    orig_bbox = hmr[f'{JERSEY}/bbox'][idx]

    cx_i = int(cx_sm[idx]); cy_i = int(cy_sm[idx])
    x0 = max(0, cx_i - CROP_W//2); y0 = max(0, cy_i - CROP_H//2)
    x1 = min(1920, x0 + CROP_W); y1 = min(1080, y0 + CROP_H)
    raw_p = img[y0:y1, x0:x1].copy()
    sm_p  = img[y0:y1, x0:x1].copy()
    new_mp = img[y0:y1, x0:x1].copy()

    mk_n = get_new_mask(f_abs)
    if mk_n is not None:
        tint = np.zeros_like(new_mp); tint[..., 0] = 60; tint[..., 1] = 220
        a = 0.55 * mk_n[y0:y1, x0:x1][..., None]
        new_mp = (new_mp * (1 - a) + tint * a).astype(np.uint8)
    else:
        new_mp = (new_mp * 0.7 + 40).astype(np.uint8)

    def draw_skel(panel, aa, or_aa, color):
        j3d = smpl_joints(aa, or_aa, betas)
        p2 = project(j3d, idx).astype(int)
        off = np.array([x0, y0])
        for a, b in SMPL_EDGES:
            cv2.line(panel, tuple(p2[a]-off), tuple(p2[b]-off), color, 2, cv2.LINE_AA)
        for k in range(24):
            cv2.circle(panel, tuple(p2[k]-off), 3, color, -1)
    draw_skel(raw_p, raw[f'{JERSEY}/body_pose_axisangle'][idx].reshape(-1),
                     raw[f'{JERSEY}/global_orient_axisangle'][idx], (60,60,220))
    draw_skel(sm_p,  sm[f'{JERSEY}/body_pose_axisangle'][idx].reshape(-1),
                     sm[f'{JERSEY}/global_orient_axisangle'][idx], (100,200,100))

    cv2.putText(raw_p,  'RAW',    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60,60,220), 2, cv2.LINE_AA)
    cv2.putText(sm_p,   'SMOOTH', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,200,100), 2, cv2.LINE_AA)
    cv2.putText(new_mp, 'SAM3.0 MASK' if mk_n is not None else 'SAM3.0 MASK (miss)',
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60,220,60) if mk_n is not None else (150,150,150), 2, cv2.LINE_AA)

    x0c = max(0, cx_i - CTX_W//2); x0c = min(1920-CTX_W, x0c)
    y0c = max(0, cy_i - CTX_H//2); y0c = min(1080-CTX_H, y0c)
    ctx_p = img[y0c:y0c+CTX_H, x0c:x0c+CTX_W].copy()
    color_bb = (220, 60, 220) if used else (60, 220, 60)
    cv2.rectangle(ctx_p, (int(orig_bbox[0])-x0c, int(orig_bbox[1])-y0c),
                        (int(orig_bbox[2])-x0c, int(orig_bbox[3])-y0c), color_bb, 3)
    label = f'BBOX {"SAM3-tight" if used else "FIXED 336x672"}'
    cv2.putText(ctx_p, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bb, 2, cv2.LINE_AA)
    scale4 = CROP_H / ctx_p.shape[0]
    ctx_p = cv2.resize(ctx_p, None, fx=scale4, fy=scale4, interpolation=cv2.INTER_AREA)

    combo = np.hstack([raw_p, sm_p, new_mp, ctx_p])
    combo = cv2.resize(combo, None, fx=GIF_SCALE, fy=GIF_SCALE, interpolation=cv2.INTER_AREA)
    frames_pil.append(Image.fromarray(cv2.cvtColor(combo, cv2.COLOR_BGR2RGB)))
cap.release()

out_gif = f'{OUT}/r1_sam30_four_panel_f25210.gif'
frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:],
                    duration=int(1000/FPS_OUT), loop=0, optimize=True)
print(f'wrote {out_gif}  {os.path.getsize(out_gif)} bytes  ({len(frames_pil)} frames)')
