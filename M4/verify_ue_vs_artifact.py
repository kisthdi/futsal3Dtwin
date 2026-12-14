import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import json, numpy as np
ue = json.load(open('/tmp/ue_all_bones.json'))
sc = json.load(open(f'{PROJECT_ROOT}/Reconstruction/qa/r3f/scene.json'))
# SMPL joint idx ↔ UE bone (limb = parent->child)
LIMBS = [((1,4),('thigh_l','calf_l')),((4,7),('calf_l','foot_l')),((2,5),('thigh_r','calf_r')),((5,8),('calf_r','foot_r')),
         ((16,18),('upperarm_l','lowerarm_l')),((18,20),('lowerarm_l','hand_l')),((17,19),('upperarm_r','lowerarm_r')),
         ((19,21),('lowerarm_r','hand_r')),((0,12),('pelvis','neck_01')),((12,15),('neck_01','head'))]
def to_ue(p): return np.array([p[0], p[2], p[1]]) * 100.0   # scene (x, up, -court_y) -> UE (X, Y=-court_y, Z=up)
cos_all, pel_err = [], []
for j in ue:
    cs_j = []
    for fr, bones in ue[j].items():
        P = sc['frames'][int(fr)]['players'].get(j)
        if P is None: continue
        P = [to_ue(p) for p in P]
        for (a, b), (ua, ub) in LIMBS:
            e = P[b] - P[a]; g = np.array(bones[ub]) - np.array(bones[ua])
            cs_j.append(e @ g / np.linalg.norm(e) / np.linalg.norm(g))
        pel_err.append(np.linalg.norm((P[0] - np.array(bones['pelvis']))[:2]))
    cos_all += cs_j
    print(f'{j}: limb direction cosine vs artifact  mean={np.mean(cs_j):.3f}  min={np.min(cs_j):.3f}')
print(f'ALL: mean={np.mean(cos_all):.3f}  frac>0.95={np.mean(np.array(cos_all)>0.95):.2f}   pelvis XY offset median={np.median(pel_err):.1f} cm')
