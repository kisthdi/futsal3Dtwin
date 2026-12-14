"""
Render a preview MP4 showing the recovered 3D poses per player, overlaid on
the original fisheye video. Uses SMPL keypoints projected back into the image
via HMR2's camera params.

This is a visual sanity check for the whole M4 pipeline — no UE required.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, glob, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, cv2, torch, pandas as pd
from hmr2.models import HMR2, download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.configs import CACHE_DIR_4DHUMANS
from smplx import SMPL

PROJ = PROJECT_ROOT
# SMPL skeleton edges (parent -> child)
SMPL_EDGES = [
    (0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),   # spine + head
    (1,4),(4,7),(7,10),                              # left leg
    (2,5),(5,8),(8,11),                              # right leg
    (9,13),(13,16),(16,18),(18,20),(20,22),           # left arm
    (9,14),(14,17),(17,19),(19,21),(21,23),           # right arm
]

def rotmat_to_aa_single(R):
    theta = np.arccos(np.clip((np.trace(R) - 1)/2, -1, 1))
    if abs(np.sin(theta)) < 1e-6: return np.zeros(3, dtype=np.float32)
    axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / (2*np.sin(theta))
    return (axis * theta).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--start_s', type=float, default=20.0)
    ap.add_argument('--dur_s', type=float, default=15.0)
    ap.add_argument('--fps', type=float, default=30.0)
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    hmr = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2.npz', allow_pickle=True)
    jerseys = [str(x) for x in hmr['jerseys']]
    fmin, fmax = hmr['frame_range']
    print(f'jerseys: {jerseys}   frames {fmin}..{fmax}')

    smpl = SMPL(os.path.expanduser('~/.cache/4DHumans/data/smpl'),
                gender='neutral', num_betas=10, create_transl=False)
    smpl.eval()

    video = f'{PROJ}/Video/{M}_deid.mp4'
    if not os.path.exists(video):
        cands = sorted(glob.glob(f'{PROJ}/Video/{M}_deid*.mp4')); video = cands[0]
    cap = cv2.VideoCapture(video)
    W, H = 1920, 1080
    f_start = int(fmin) + int(args.start_s * args.fps)
    f_end   = int(min(int(fmin) + int((args.start_s + args.dur_s) * args.fps), int(fmax)))
    print(f'render frames {f_start}..{f_end}')

    out_mp4 = f'{PROJ}/Reconstruction/qa/{M}_{Q}_pose_preview_{int(args.start_s)}s.mp4'
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (W, H))

    # Colors per jersey
    def clr(j):
        if j.startswith('R'): return (0,0,220)
        if j.startswith('B'): return (220,90,40)
        if j.startswith('Y'): return (60,215,240)
        return (255,255,255)

    for f_abs in range(f_start, f_end+1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
        ok, img = cap.read()
        if not ok: break
        idx = f_abs - int(fmin)

        for j in jerseys:
            present = hmr[f'{j}/present']
            if not bool(present[idx]): continue
            body_R    = hmr[f'{j}/body_pose'][idx]        # (23,3,3)
            betas     = hmr[f'{j}/betas'][idx]            # (10,)
            orient_R  = hmr[f'{j}/global_orient'][idx]    # (1,3,3)
            cam_t     = hmr[f'{j}/pred_cam_t'][idx]       # (3,)
            bbox      = hmr[f'{j}/bbox'][idx]             # (4,)

            body_aa = np.array([rotmat_to_aa_single(R) for R in body_R]).reshape(-1)
            orient_aa = rotmat_to_aa_single(orient_R[0])

            with torch.inference_mode():
                out = smpl(
                    betas=torch.tensor(betas, dtype=torch.float32).unsqueeze(0),
                    body_pose=torch.tensor(body_aa, dtype=torch.float32).unsqueeze(0),
                    global_orient=torch.tensor(orient_aa, dtype=torch.float32).unsqueeze(0),
                    transl=None,
                )
            joints3d = out.joints[0, :24].numpy()   # (24,3) camera-normalized

            # Project 3D joints into the image using HMR2 camera params
            # HMR2 predicts weak-perspective camera: cam=(s, tx, ty) with pred_cam_t=(tx,ty,tz).
            # For rendering back into the crop, we use tz as depth for perspective projection.
            # This is a simplified visualization only.
            focal = 5000.0
            bbox_size = max(bbox[2]-bbox[0], bbox[3]-bbox[1])
            cx_b = (bbox[0]+bbox[2]) / 2.0
            cy_b = (bbox[1]+bbox[3]) / 2.0
            tz = cam_t[2] if cam_t[2] > 0.5 else 1.0
            # Perspective divide
            joints2d = np.zeros((24,2), dtype=np.float32)
            for k in range(24):
                Xc = joints3d[k,0] + cam_t[0]
                Yc = joints3d[k,1] + cam_t[1]
                Zc = joints3d[k,2] + tz
                u = focal * Xc / Zc
                v = focal * Yc / Zc
                # Map from the 256x256 crop coord to fisheye coord
                joints2d[k,0] = cx_b + u * (bbox_size / 256.0)
                joints2d[k,1] = cy_b + v * (bbox_size / 256.0)

            col = clr(j)
            for (a,b) in SMPL_EDGES:
                pa = tuple(joints2d[a].astype(int)); pb = tuple(joints2d[b].astype(int))
                cv2.line(img, pa, pb, col, 2, cv2.LINE_AA)
            for k in range(24):
                cv2.circle(img, tuple(joints2d[k].astype(int)), 3, col, -1)
            # Label jersey near pelvis
            cv2.putText(img, j, tuple(joints2d[0].astype(int)+np.array([6,-6])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        writer.write(img)
    cap.release()
    writer.release()
    print(f'wrote {out_mp4}')

if __name__ == '__main__':
    main()
