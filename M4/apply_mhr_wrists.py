"""Overlay SAM 3D Body (MHR) wrist rotations onto the SMPL body pose (clip).

MHR joint frames carry rest-pose prerotations and MHR rests in an A-pose,
while SMPL rests in a T-pose with identity frames. So:
  W_j   = G_j @ G_rest_j^T            rotation from MHR rest (camera cancels)
  local = S^T @ W_elbow^T @ W_wrist @ S
where S rotates the SMPL T-pose forearm direction onto the MHR A-pose one.
MHR and SMPL share axes (Y up, +X left, +Z forward), so no axis swap.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, pickle, numpy as np, torch, warnings
from scipy.spatial.transform import Rotation as R
warnings.filterwarnings('ignore')
from smplx import SMPL

PROJ = PROJECT_ROOT
M, Q = '664481WE', 'Q01'
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
CLIP_START, CLIP_END = 25120, 25300
MAX_WRIST_DEG = 80.0   # anatomical sanity cap

# --- MHR rest skeleton -> rest global rotations + positions
rest = np.load(f'{PROJ}/Reconstruction/pose/sam3db/mhr_rest_skeleton.npz', allow_pickle=True)
pre, off, par = rest['pre'], rest['off'], rest['par']
names = list(rest['names']); idx = {n: i for i, n in enumerate(names)}
G_rest, P_rest = [None] * len(par), np.zeros((len(par), 3))
for i in range(len(par)):
    q = R.from_quat(pre[i])
    if par[i] < 0: G_rest[i], P_rest[i] = q, off[i]
    else:
        G_rest[i] = G_rest[par[i]] * q
        P_rest[i] = P_rest[par[i]] + G_rest[par[i]].apply(off[i])
G_rest = np.stack([g.as_matrix() for g in G_rest])

# --- SMPL T-pose forearm directions
smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'), gender='neutral', num_betas=10, create_transl=False)
with torch.inference_mode():
    J = smpl(betas=torch.zeros(1, 10), body_pose=torch.zeros(1, 69),
             global_orient=torch.zeros(1, 3)).joints[0, :24].numpy()

def align(a, b):
    """Minimal rotation matrix taking unit dir a onto unit dir b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8: return np.eye(3)
    return R.from_rotvec(v / np.linalg.norm(v) * np.arccos(np.clip(c, -1, 1))).as_matrix()

SIDES = {   # smpl wrist joint, smpl elbow joint, mhr lowarm, mhr wrist
    'L': (20, 18, idx['l_lowarm'], idx['l_wrist']),
    'R': (21, 19, idx['r_lowarm'], idx['r_wrist']),
}
S = {}
for s, (sw, se, ml, mw) in SIDES.items():
    S[s] = align(J[sw] - J[se], P_rest[mw] - P_rest[ml])

def wrist_local(rots, s):
    _, _, ml, mw = SIDES[s]
    We = rots[ml] @ G_rest[ml].T
    Ww = rots[mw] @ G_rest[mw].T
    return S[s].T @ We.T @ Ww @ S[s]

mhr = pickle.load(open(f'{PROJ}/Reconstruction/pose/sam3db/mhr_results.pkl', 'rb'))['results']
src = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30_mhryaw.npz'
world = np.load(src)
fmin = int(world['frame_range'][0])
kv = {k: world[k] for k in world.files}

for j in JERSEYS:
    body = np.asarray(kv[f'{j}/body_pose_axisangle'], dtype=np.float32).copy()
    hmr_deg, mhr_deg, used, capped = [], [], 0, 0
    for f in range(CLIP_START, CLIP_END + 1):
        r = mhr.get(str(f), {}).get(j)
        if r is None or r.get('pred_global_rots') is None: continue
        rots = np.asarray(r['pred_global_rots'], dtype=np.float64)
        i = f - fmin
        for s, (sw, _, _, _) in SIDES.items():
            aa = R.from_matrix(wrist_local(rots, s)).as_rotvec()
            ang = np.degrees(np.linalg.norm(aa))
            hmr_deg.append(np.degrees(np.linalg.norm(body[i, sw - 1])))
            if ang > MAX_WRIST_DEG: capped += 1; continue   # keep HMR2 value
            body[i, sw - 1] = aa.astype(np.float32); mhr_deg.append(ang)
        used += 1
    kv[f'{j}/body_pose_axisangle'] = body
    print(f'{j}: {used} frames  HMR2 wrist med={np.median(hmr_deg):5.1f}°  '
          f'MHR wrist med={np.median(mhr_deg):5.1f}° max={np.max(mhr_deg):5.1f}°  capped={capped}')

out = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30_mhryaw_wrists.npz'
np.savez_compressed(out, **kv)
print(f'wrote {out}')
