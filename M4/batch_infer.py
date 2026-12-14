"""
Batch HMR2 (4D-Humans) inference across a full quarter — optimized.

Optimizations vs v1:
  * bfloat16 autocast on GPU
  * manual crop → tensor → normalize (skip ViTDetDataset + DataLoader per frame)
  * batch across FRAMES: read K frames of video, gather all present-players
    crops into ONE forward pass (K * ~10 crops)
  * checkpoint every ckpt_every frames so a crash keeps prior work
  * torch.no_grad + inference_mode
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, glob, argparse, time
import numpy as np
import cv2
import torch
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import HMR2, download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.utils import recursive_to
# Disable gaussian anti-alias (heavy CPU work, minor quality gain for our sizes)
import hmr2.datasets.vitdet_dataset as _vitmod
_vitmod.gaussian = lambda x, **kw: x
from hmr2.datasets.vitdet_dataset import ViTDetDataset

PROJ = PROJECT_ROOT

# ViTDet-like preprocessing (matches hmr2 ViTDetDataset behaviour).
DEFAULT_MEAN = np.array([0.485, 0.456, 0.406]) * 255.0
DEFAULT_STD  = np.array([0.229, 0.224, 0.225]) * 255.0

def make_crop_tensor(img_bgr, box, target=256, model_mean=DEFAULT_MEAN, model_std=DEFAULT_STD):
    """Center-square crop around bbox center, resize to target, RGB, normalized (H,W,C) -> (C,H,W)."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    # HMR2 uses the max side of the bbox and expands
    sz = max(x1 - x0, y1 - y0) * 1.0
    x0i = int(round(cx - sz/2)); y0i = int(round(cy - sz/2))
    x1i = int(round(cx + sz/2)); y1i = int(round(cy + sz/2))
    H, W = img_bgr.shape[:2]
    pad_l = max(0, -x0i); pad_t = max(0, -y0i)
    pad_r = max(0, x1i - W); pad_b = max(0, y1i - H)
    x0c = max(0, x0i); y0c = max(0, y0i)
    x1c = min(W, x1i); y1c = min(H, y1i)
    crop = img_bgr[y0c:y1c, x0c:x1c]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0,0,0))
    if crop.shape[0] == 0 or crop.shape[1] == 0:
        crop = np.zeros((target, target, 3), np.uint8)
    crop = cv2.resize(crop, (target, target), interpolation=cv2.INTER_LINEAR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    crop = (crop - model_mean) / model_std
    crop = np.transpose(crop, (2, 0, 1))  # (C,H,W)
    # box center/size for the model's camera params (in image coords)
    return crop, np.array([cx, cy, sz, sz], dtype=np.float32)

def load_players(cache_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(cache_dir, 'position_analysis_result_*.csv'))):
        base = os.path.basename(f).replace('position_analysis_result_', '').replace('.csv','')
        if base == 'BALL': continue
        df = pd.read_csv(f)[['framenum','cx','cy','foot_x','foot_y']]
        df = df.set_index('framenum')
        out[base] = df
    return out

def bbox_around(cx, cy, half=280, W=1920, H=1080):
    x0 = max(0, int(cx - 0.6*half)); x1 = min(W, int(cx + 0.6*half))
    y0 = max(0, int(cy - 1.2*half)); y1 = min(H, int(cy + 1.2*half))
    return [x0, y0, x1, y1]

def save_ckpt(path, jerseys, per_j, fmin, fmax, n_frames):
    save = {'jerseys': np.array(jerseys), 'frame_range': np.array([fmin, fmax], dtype=np.int32)}
    for j in jerseys:
        for k, v in per_j[j].items():
            save[f'{j}/{k}'] = v
    np.savez_compressed(path, **save)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--video', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--frame_stride', type=int, default=1)
    ap.add_argument('--frames_per_batch', type=int, default=4,
                    help='read K frames and batch their players together')
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--ckpt_every', type=int, default=2000)
    ap.add_argument('--dtype', default='bf16', choices=['fp32','fp16','bf16'])
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    video = args.video or f'{PROJ}/Video/{M}_deid.mp4'
    if not os.path.exists(video):
        cands = sorted(glob.glob(f'{PROJ}/Video/{M}_deid*.mp4'))
        if cands: video = cands[0]
    assert os.path.exists(video)
    print(f'[batch] video: {video}')

    cache = f'{PROJ}/Reconstruction/cache/{M}_{Q}_old_position'
    players = load_players(cache)
    jerseys = sorted(players.keys())
    print(f'[batch] jerseys: {jerseys}')

    fmin = int(min(df.index.min() for df in players.values()))
    fmax = int(max(df.index.max() for df in players.values()))
    n_frames = (fmax - fmin) // args.frame_stride + 1
    print(f'[batch] frames {fmin}..{fmax}  n={n_frames}  stride={args.frame_stride}  fpb={args.frames_per_batch}  dtype={args.dtype}')

    per_j = {j: {
        'frames':        np.zeros(n_frames, dtype=np.int32),
        'present':       np.zeros(n_frames, dtype=bool),
        'body_pose':     np.zeros((n_frames, 23, 3, 3), dtype=np.float32),
        'betas':         np.zeros((n_frames, 10),        dtype=np.float32),
        'global_orient': np.zeros((n_frames, 1, 3, 3),   dtype=np.float32),
        'pred_cam_t':    np.zeros((n_frames, 3),         dtype=np.float32),
        'bbox':          np.zeros((n_frames, 4),         dtype=np.int32),
    } for j in jerseys}

    print('[batch] loading HMR2 ...')
    download_models(CACHE_DIR_4DHUMANS)
    model, model_cfg = load_hmr2(DEFAULT_CHECKPOINT)
    device = torch.device('cuda')
    model = model.to(device).eval()

    # target image size from model config
    tgt = int(model_cfg.MODEL.IMAGE_SIZE) if hasattr(model_cfg, 'MODEL') and hasattr(model_cfg.MODEL, 'IMAGE_SIZE') else 256
    mean = np.array(model_cfg.MODEL.IMAGE_MEAN) * 255.0 if hasattr(model_cfg.MODEL, 'IMAGE_MEAN') else DEFAULT_MEAN
    std  = np.array(model_cfg.MODEL.IMAGE_STD)  * 255.0 if hasattr(model_cfg.MODEL, 'IMAGE_STD')  else DEFAULT_STD
    print(f'[batch] target={tgt}  mean={mean.tolist()}  std={std.tolist()}')

    autocast_dtype = {'fp32': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}[args.dtype]

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fmin)
    t0 = time.time()

    ckpt_path = args.out or f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2.npz'
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    K = args.frames_per_batch
    idx = 0
    with torch.inference_mode():
        while idx < n_frames:
            imgs_l, bc_l, bs_l, sz_l = [], [], [], []
            slot_owners = []  # list of (jersey, idx_in_out_arrays, [box in fisheye])

            for k in range(K):
                if idx >= n_frames: break
                f_abs = fmin + idx * args.frame_stride
                if args.frame_stride != 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
                ok, img = cap.read()
                if not ok:
                    idx = n_frames
                    break
                for j in jerseys:
                    per_j[j]['frames'][idx] = f_abs

                # Gather this frame's boxes
                frame_boxes = []
                frame_slots = []
                for j in jerseys:
                    df = players[j]
                    if f_abs in df.index:
                        row = df.loc[f_abs]
                        bb = bbox_around(float(row.cx), float(row.cy))
                        if bb[2]-bb[0] < 10 or bb[3]-bb[1] < 10: continue
                        frame_boxes.append(bb)
                        frame_slots.append((j, idx, bb))
                if frame_boxes:
                    ds = ViTDetDataset(model_cfg, img, np.array(frame_boxes, dtype=np.float32))
                    for i, item in enumerate(ds):
                        imgs_l.append(torch.from_numpy(item['img']))
                        bc_l.append(torch.from_numpy(item['box_center']))
                        bs_l.append(torch.tensor(float(item['box_size'])))
                        sz_l.append(torch.from_numpy(item['img_size']))
                        slot_owners.append(frame_slots[i])
                idx += 1

            if not imgs_l:
                continue

            batch = {
                'img':        torch.stack(imgs_l, 0).to(device, non_blocking=True),
                'box_center': torch.stack(bc_l, 0).to(device, non_blocking=True).float(),
                'box_size':   torch.stack(bs_l, 0).to(device, non_blocking=True).float(),
                'img_size':   torch.stack(sz_l, 0).to(device, non_blocking=True).float(),
            }

            if autocast_dtype is None:
                out = model(batch)
            else:
                with torch.autocast(device_type='cuda', dtype=autocast_dtype):
                    out = model(batch)

            body_pose = out['pred_smpl_params']['body_pose'].float().cpu().numpy()
            betas     = out['pred_smpl_params']['betas'].float().cpu().numpy()
            orient    = out['pred_smpl_params']['global_orient'].float().cpu().numpy()
            cam_t     = out['pred_cam_t'].float().cpu().numpy()

            for m, (j, i_out, bb) in enumerate(slot_owners):
                per_j[j]['present'][i_out]      = True
                per_j[j]['body_pose'][i_out]    = body_pose[m]
                per_j[j]['betas'][i_out]        = betas[m]
                per_j[j]['global_orient'][i_out]= orient[m]
                per_j[j]['pred_cam_t'][i_out]   = cam_t[m]
                per_j[j]['bbox'][i_out]         = bb

            if idx % args.log_every < K:
                dt = time.time() - t0
                fps = idx / max(dt, 1e-6)
                remaining = (n_frames - idx) / max(fps, 1e-6)
                print(f'[batch] {idx}/{n_frames}   {fps:.1f} f/s   ETA {remaining/60:.1f} min')
            if idx % args.ckpt_every < K:
                save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
                print(f'[batch] checkpoint written at frame {idx}')
    cap.release()

    save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
    dt = time.time() - t0
    print(f'[batch] DONE. wrote {ckpt_path}   n_frames={n_frames}   {dt/60:.1f} min   avg {n_frames/dt:.1f} f/s')

if __name__ == '__main__':
    main()
