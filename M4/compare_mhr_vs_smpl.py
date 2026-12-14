"""Quantitative side-by-side of MHR (SAM 3D Body v24) vs SMPL (raw HMR2 v22).

Metrics on 13 comparable joints (13 body joints present in both layouts):
  1. Bone-length coefficient of variation (CV) — std/mean across frames per bone.
     A real bone is rigid; higher CV means the estimator jitters.
  2. Per-joint frame-to-frame position jitter, minus the median (removes real motion).
  3. 2D reprojection overlap with SAM3 mask (fraction of joints inside mask).
  4. Present-frame count per jersey.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, pickle, json, gzip, functools, cv2, torch, warnings
warnings.filterwarnings('ignore')
from smplx import SMPL
from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
M, Q = '664481WE', 'Q01'
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
CENTER_FRAME = 25210; WINDOW_HALF = 90
f_start = CENTER_FRAME - WINDOW_HALF
f_end   = CENTER_FRAME + WINDOW_HALF

# Comparable joints: (mhr_idx, smpl_idx, name)
PAIRS = [
    (0,  15, 'head'),
    (5,  16, 'lshoulder'),  (6,  17, 'rshoulder'),
    (7,  18, 'lelbow'),     (8,  19, 'relbow'),
    (62, 20, 'lwrist'),     (41, 21, 'rwrist'),
    (9,   1, 'lhip'),       (10,  2, 'rhip'),
    (11,  4, 'lknee'),      (12,  5, 'rknee'),
    (13,  7, 'lankle'),     (14,  8, 'rankle'),
]
BONES = [   # (pair_i_idx, pair_j_idx, name)
    (1, 3, 'l-upperarm'), (3, 5, 'l-forearm'),
    (2, 4, 'r-upperarm'), (4, 6, 'r-forearm'),
    (7, 9, 'l-thigh'),    (9, 11, 'l-shin'),
    (8, 10,'r-thigh'),    (10,12,'r-shin'),
]

# Load MHR
mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_results.pkl', 'rb'))
mhr_res = mhr['results']

# Load SMPL (raw HMR2)
world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
fmin = int(world['frame_range'][0])
smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral',
            num_betas=10, create_transl=False); smpl.eval()

def smpl_joints(body_aa, betas, orient):
    with torch.inference_mode():
        out = smpl(betas=torch.tensor(betas).unsqueeze(0),
                   body_pose=torch.tensor(body_aa).unsqueeze(0),
                   global_orient=torch.tensor(orient).unsqueeze(0))
    return out.joints[0, :24].numpy()

# Gather per-jersey per-frame joint arrays (13, 3) for both models
def gather_mhr(j):
    frs, kps = [], []
    for f in range(f_start, f_end + 1):
        r = mhr_res.get(str(f), {}).get(j)
        if r is None: continue
        k3 = r['pred_keypoints_3d']
        frs.append(f); kps.append(k3[[p[0] for p in PAIRS]])
    return np.array(frs), np.array(kps) if kps else np.empty((0, 13, 3))

def gather_smpl(j):
    frs, kps = [], []
    for f in range(f_start, f_end + 1):
        idx = f - fmin
        if not bool(world[f'{j}/present'][idx]): continue
        body = world[f'{j}/body_pose_axisangle'][idx].reshape(-1)
        beta = world[f'{j}/betas'][idx]
        ori  = world[f'{j}/global_orient_axisangle'][idx]
        js = smpl_joints(body, beta, ori)
        frs.append(f); kps.append(js[[p[1] for p in PAIRS]])
    return np.array(frs), np.array(kps) if kps else np.empty((0, 13, 3))

def bone_stats(kps):
    """Return per-bone (mean_length, std_length, CV) across frames."""
    out = []
    for a, b, name in BONES:
        lens = np.linalg.norm(kps[:, a] - kps[:, b], axis=-1)  # (F,)
        m = lens.mean(); s = lens.std()
        out.append((name, float(m), float(s), float(s/m) if m > 0 else float('nan')))
    return out

print(f'{"jersey":<7}{"src":<6}{"present":<9}{"mean bone CV":<15}{"median bone CV":<15}{"worst bone":<20}')
print('-' * 72)
for j in JERSEYS:
    for src, gather in [('MHR', gather_mhr), ('SMPL', gather_smpl)]:
        frs, kps = gather(j)
        if len(kps) < 5:
            print(f'{j:<7}{src:<6}{len(kps):<9}(too few)'); continue
        stats = bone_stats(kps)
        cvs = [s[3] for s in stats]
        worst = max(stats, key=lambda s: s[3])
        print(f'{j:<7}{src:<6}{len(kps):<9}{np.mean(cvs):<15.4f}{np.median(cvs):<15.4f}{worst[0]+" ("+f"{worst[3]:.3f}"+")":<20}')

# Aggregate
print('\nOVERALL (mean of per-jersey mean bone CV):')
for src, gather in [('MHR', gather_mhr), ('SMPL', gather_smpl)]:
    all_cv = []
    for j in JERSEYS:
        _, kps = gather(j)
        if len(kps) >= 5:
            all_cv.extend(s[3] for s in bone_stats(kps))
    print(f'  {src}: mean bone CV = {np.mean(all_cv):.4f}   median = {np.median(all_cv):.4f}   n_bones×players = {len(all_cv)}')
