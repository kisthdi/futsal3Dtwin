"""UV region map of Ch38's 1001 texture (skin + clothes; 1002 is hair only):
0 none, 1 torso (bib area), 2 sleeves (upper arm, short-sleeve length), 3 shorts, 4 socks, 5 shoes, 6 skin,
7 lower sleeve (Ch38's shirt is long-sleeved; skin for short-sleeved players).
Shirt triangles further from the spine than 92% of the shoulder-joint half-width are sleeves
(Ch38 rests in a T-pose). Input: Reconstruction/cache/kit/ch38_geom.json (M4/blender_export_shirt.py)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import json, numpy as np, cv2
P = f'{PROJECT_ROOT}/Reconstruction/cache/kit'
G = json.load(open(f'{P}/ch38_geom.json')); B = {k: np.array(v) for k, v in G['bones'].items()}
S = 4096; lab = np.zeros((S, S), np.uint8)
SHORT_SLEEVE = 0.17      # m of sleeve beyond the shoulder joint
lat = B['LeftArm'] - B['RightArm']; lat /= np.linalg.norm(lat)
mid = (B['LeftArm'] + B['RightArm']) / 2; sh = np.linalg.norm(B['LeftArm'] - B['RightArm']) / 2
for n, code in [('Ch38_Body', 6), ('Ch38_Shorts', 3), ('Ch38_Socks', 4), ('Ch38_Shoes', 5), ('Ch38_Shirt', 1)]:
    for tuv, txyz in zip(np.array(G[n]['uv']), np.array(G[n]['xyz'])):
        c = code
        if n == 'Ch38_Shirt':
            off = abs((txyz.mean(0) - mid) @ lat)
            if off > sh + SHORT_SLEEVE: c = 7
            elif off > sh * 0.92: c = 2
        pts = np.round(np.c_[tuv[:, 0] * S, (1 - tuv[:, 1]) * S]).astype(np.int32)
        cv2.fillConvexPoly(lab, pts, int(c))
lab = cv2.morphologyEx(lab, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
np.save(f'{P}/uv_labels_1001.npy', lab)
cols = np.array([[0, 0, 0], [40, 40, 220], [0, 200, 255], [90, 90, 90], [255, 255, 255], [120, 70, 20], [150, 180, 230], [0, 120, 0]], np.uint8)
cv2.imwrite(f'{P}/uv_labels_1001_preview.jpg', cv2.resize(cols[lab], (1024, 1024), interpolation=cv2.INTER_NEAREST))
print({k: int((lab == v).sum()) for k, v in [('torso', 1), ('sleeve', 2), ('shorts', 3), ('socks', 4), ('shoes', 5), ('skin', 6), ('lower_sleeve', 7)]})
