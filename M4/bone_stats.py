"""Per-bone swing/twist of the baked Ch38 locals relative to the Ch38 rest pose."""
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, 'M4'); import refine_motion as rm
rig = rm.Rig(f'{rm.EXP}/rest_ch38.json')
B = len(rig.bones)
restLocal = []
for b, p in enumerate(rig.parent):
    pm = rig.root_m if p is None else rig.restT[rig.idx[p]]
    restLocal.append(pm.T @ rig.restT[b])
child = {b: [c for c, p in enumerate(rig.parent) if p == rig.bones[b]] for b in range(B)}

def swing_twist(Dm, axis):
    q = R.from_matrix(Dm).as_quat()          # xyzw
    a = axis / np.linalg.norm(axis)
    proj = (q[:, :3] @ a)[:, None] * a
    tw = np.c_[proj, q[:, 3]]; tw /= np.linalg.norm(tw, axis=1, keepdims=True)
    twist = np.degrees(2 * np.arctan2(np.linalg.norm(tw[:, :3], axis=1) * np.sign(tw[:, :3] @ a), tw[:, 3]))
    twist = (twist + 180) % 360 - 180
    swing = R.from_quat(tw).inv() * R.from_quat(q)
    return np.abs(twist), np.degrees(np.linalg.norm(swing.as_rotvec(), axis=1))

tag = sys.argv[1] if len(sys.argv) > 1 else 'refined_full_gv_s2'
J = sys.argv[2] if len(sys.argv) > 2 else 'B3'
loc = np.fromfile(f'{rm.EXP}/{tag}/{J}_rot.bin', np.float32).reshape(-1, B, 4)
print(f'{tag} {J}: bone | twist p50 p95 | swing p50 p95 (deg vs Ch38 rest)')
for n in ['Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftUpLeg', 'LeftLeg']:
    b = rig.idx[n]
    L = R.from_quat(loc[:, b][:, [1, 2, 3, 0]]).as_matrix()
    D = np.einsum('ij,njk->nik', restLocal[b].T, L)
    ax = rig.local_t[child[b][0]] if child[b] else np.array([0, 0, 1.0])
    tw, sw = swing_twist(D, ax)
    print(f'{n:14s} | {np.median(tw):6.1f} {np.percentile(tw, 95):6.1f} | {np.median(sw):6.1f} {np.percentile(sw, 95):6.1f}')
