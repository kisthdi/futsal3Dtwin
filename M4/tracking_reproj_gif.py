"""Reproject tracked (x_m, y_m, yaw_deg) onto the fisheye video to validate
the tracking layer before we blame the retarget.

For each player at each frame, we place a colored disc at the tracked ground
position and draw an arrow along the tracked yaw_deg direction (1 m long,
also on the ground). Both are projected through cv2.fisheye using the fitted
K/D/R/t. If the discs land on players' feet and the arrows point where the
players face, the world-frame data flowing into UE is correct.

Output: Reconstruction/qa/tracking_reproj_f25210.gif — 6 s window, 15 fps.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import numpy as np, cv2, json, os
import pandas as pd
from PIL import Image

PROJ = PROJECT_ROOT
OUT  = f'{PROJ}/Reconstruction/qa'
M, Q = '664481WE', 'Q01'
FMIN_BATCH = 11220
CENTER_FRAME = 25210
START_S = (CENTER_FRAME - FMIN_BATCH - 60) / 30.0
DUR_S, FPS_OUT = 6.0, 10
FPS_VID = 30.0
GIF_SCALE = 0.32

cal = json.load(open(f'{PROJ}/Reconstruction/calib/{M}.json'))
K = np.array(cal['K'], dtype=np.float64)
D = np.array(cal['D'], dtype=np.float64)
R = np.array(cal['R'], dtype=np.float64)
t = np.array(cal['t'], dtype=np.float64).reshape(3, 1)

def project_world(pts_world):
    """pts_world: (N, 3). Returns (N, 2) pixel coords."""
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.fisheye.projectPoints(pts_world.reshape(-1, 1, 3),
                                        rvec, t, K, D)
    return proj.reshape(-1, 2)

tracks = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
COLORS = {  # BGR
    'B1':(255,120,50), 'B2':(255,140,70), 'B3':(255,160,90),
    'B4':(255,180,110),'B5':(255,200,130),
    'R1':(50,50,220),  'R2':(70,70,235),  'R3':(90,90,245),
    'R4':(110,110,255),'R5':(130,130,255),
}

cap = cv2.VideoCapture(f'{PROJ}/Video/{M}_deid.mp4')
f_start = FMIN_BATCH + int(START_S * FPS_VID)
f_end   = FMIN_BATCH + int((START_S + DUR_S) * FPS_VID)
step    = int(round(FPS_VID / FPS_OUT))
frames_pil = []

by_frame = {f: g for f, g in tracks.groupby('frame')}

for f_abs in range(f_start, f_end + 1, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
    ok, img = cap.read()
    if not ok: break

    g = by_frame.get(f_abs)
    if g is None: continue

    for _, r in g.iterrows():
        j = r['jersey']
        if j not in COLORS: continue
        x, y, yaw = float(r['x_m']), float(r['y_m']), float(r['yaw_deg'])
        # Ground point + 1 m arrow tip along yaw (Y up in court frame? no, court
        # frame has +X toward one goal, +Y toward one side, Z=0 = ground).
        base = np.array([[x, y, 0.0]])
        tip  = np.array([[x + np.cos(np.deg2rad(yaw)),
                          y + np.sin(np.deg2rad(yaw)),
                          0.0]])
        head = np.array([[x, y, 1.8]])   # head-height point for a vertical stick

        p_base = project_world(base)[0]
        p_tip  = project_world(tip)[0]
        p_head = project_world(head)[0]

        c = COLORS[j]
        pb = tuple(np.round(p_base).astype(int))
        pt = tuple(np.round(p_tip).astype(int))
        ph = tuple(np.round(p_head).astype(int))

        cv2.line(img, pb, ph, c, 2, cv2.LINE_AA)              # vertical stick
        cv2.circle(img, pb, 8, c, -1, cv2.LINE_AA)            # foot disc
        cv2.circle(img, pb, 8, (255,255,255), 1, cv2.LINE_AA)
        cv2.arrowedLine(img, pb, pt, (255,255,255), 2, cv2.LINE_AA, tipLength=0.3)
        cv2.putText(img, j, (pb[0]+8, pb[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(img, j, (pb[0]+8, pb[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    c, 1, cv2.LINE_AA)

    cv2.putText(img, f'frame {f_abs}   t={(f_abs-FMIN_BATCH)/FPS_VID:.2f}s',
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(img, f'frame {f_abs}   t={(f_abs-FMIN_BATCH)/FPS_VID:.2f}s',
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255,255,255), 1, cv2.LINE_AA)

    small = cv2.resize(img, None, fx=GIF_SCALE, fy=GIF_SCALE,
                       interpolation=cv2.INTER_AREA)
    frames_pil.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
cap.release()

out_gif = f'{OUT}/tracking_reproj_f25210.gif'
frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:],
                   duration=int(1000/FPS_OUT), loop=0, optimize=True)
print(f'wrote {out_gif}  {os.path.getsize(out_gif)} bytes  ({len(frames_pil)} frames)')
