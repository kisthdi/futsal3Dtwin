"""
Smoke test: run HMR2 (4D-Humans) on ONE frame of Q01 futsal video, cropped
around a player using our OLD Position data. Print SMPL parameters, save
the crop + a summary.

Usage:
    conda activate hmr2
    python smoke_test.py --frame 22000 --jersey R1
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import argparse, os, sys, json
import numpy as np
import cv2
import torch
import pandas as pd

# 4D-Humans imports
from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import HMR2, download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.utils import recursive_to
from hmr2.datasets.vitdet_dataset import ViTDetDataset

PROJ = PROJECT_ROOT
VIDEO = f'{PROJ}/Video/664481WE_deid.mp4'
CACHE = f'{PROJ}/Reconstruction/cache/664481WE_Q01_old_position'
OUT   = f'{PROJ}/M4/smoke_out'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame', type=int, default=22000)
    ap.add_argument('--jersey', default='R1')
    ap.add_argument('--bbox_size', type=int, default=280,
                    help='half-side of crop bbox in fisheye pixels')
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    # Locate player pixel position for this frame
    csv = f'{CACHE}/position_analysis_result_{args.jersey}.csv'
    df = pd.read_csv(csv)
    row = df[df.framenum == args.frame]
    if row.empty:
        print(f'no row for frame {args.frame}'); sys.exit(1)
    row = row.iloc[0]
    cx, cy = float(row.cx), float(row.cy)
    fx, fy = float(row.foot_x), float(row.foot_y)
    print(f'[smoke] {args.jersey} @ frame {args.frame}: pixel centroid=({cx:.1f}, {cy:.1f}), foot=({fx:.1f}, {fy:.1f})')

    # Grab that frame from the video
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        print('failed to read frame'); sys.exit(1)
    print(f'[smoke] frame shape: {img.shape}')

    # Build a tight bbox around the player using centroid + fixed half-side
    # Use larger vertical extent (player is taller than wide in these views).
    half = args.bbox_size
    x0 = max(0, int(cx - 0.6*half))
    x1 = min(img.shape[1], int(cx + 0.6*half))
    y0 = max(0, int(cy - 1.2*half))
    y1 = min(img.shape[0], int(cy + 1.2*half))
    boxes = np.array([[x0, y0, x1, y1]], dtype=np.float32)
    print(f'[smoke] crop bbox: [{x0}, {y0}, {x1}, {y1}]  size {x1-x0}x{y1-y0}')

    # Save the crop for inspection
    crop = img[y0:y1, x0:x1].copy()
    cv2.imwrite(f'{OUT}/crop_{args.jersey}_f{args.frame}.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Download + load HMR2 model
    print(f'[smoke] downloading models to {CACHE_DIR_4DHUMANS} ...')
    download_models(CACHE_DIR_4DHUMANS)
    print('[smoke] loading HMR2 ...')
    model, model_cfg = load_hmr2(DEFAULT_CHECKPOINT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    print(f'[smoke] device: {device}')

    # Build the dataset (handles crop, normalize, resize)
    dataset = ViTDetDataset(model_cfg, img, boxes)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    with torch.no_grad():
        for batch in dataloader:
            batch = recursive_to(batch, device)
            out = model(batch)
    print('[smoke] HMR2 forward OK.  keys:', list(out.keys()))
    print('    pred_smpl_params keys:', list(out['pred_smpl_params'].keys()))
    theta = out['pred_smpl_params']['body_pose'].cpu().numpy()   # (1, 23, 3, 3) rot matrices
    beta  = out['pred_smpl_params']['betas'].cpu().numpy()
    orient= out['pred_smpl_params']['global_orient'].cpu().numpy()
    cam_t = out['pred_cam_t'].cpu().numpy() if 'pred_cam_t' in out else None
    print(f'    body_pose  shape={theta.shape}')
    print(f'    betas      shape={beta.shape}   values={beta.flatten()[:5]}')
    print(f'    global_orient shape={orient.shape}')
    if cam_t is not None: print(f'    pred_cam_t = {cam_t.flatten()}')

    # Save results
    np.savez(f'{OUT}/hmr2_{args.jersey}_f{args.frame}.npz',
             body_pose=theta, betas=beta, global_orient=orient,
             pred_cam_t=(cam_t if cam_t is not None else np.array([])),
             bbox=boxes[0])
    print(f'[smoke] wrote {OUT}/hmr2_{args.jersey}_f{args.frame}.npz')

if __name__ == '__main__':
    main()
