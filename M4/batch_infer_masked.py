"""
Batch HMR2 inference with SAM3 masks. Where SAM3 covers the frame, we:
  - spatial-match the target jersey's pixel centroid to a SAM3 obj by nearest
    mask-centroid;
  - build a TIGHT bbox from the mask;
  - zero out non-mask pixels in the crop (isolates the one player).
Where SAM3 doesn't cover the frame (dead-ball, restarts, etc.), fall back to
centroid+fixed-size (same as batch_infer.py).

Optimizations kept from v2:
  * bf16 autocast, K-frames-per-batch, no gaussian anti-alias, checkpoint every N.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, glob, argparse, time, functools, gzip, json
import numpy as np
import cv2
import torch
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import HMR2, download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.utils import recursive_to
import hmr2.datasets.vitdet_dataset as _vitmod
_vitmod.gaussian = lambda x, **kw: x
from hmr2.datasets.vitdet_dataset import ViTDetDataset

from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
SAM3_DIR   = '/tmp/inv/C03_H5_v1.1/data/sam3_vendor_rle'
TRACKLETS  = '/tmp/inv/C03_H5_v1.1/data/vendor_sam3_tracklets.npz'

def load_players(cache_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(cache_dir, 'position_analysis_result_*.csv'))):
        base = os.path.basename(f).replace('position_analysis_result_', '').replace('.csv','')
        if base == 'BALL': continue
        df = pd.read_csv(f)[['framenum','cx','cy','foot_x','foot_y']]
        df = df.set_index('framenum')
        out[base] = df
    return out

def tight_bbox_from_foot_cy(cx, cy, foot_x, foot_y, W=1920, H=1080):
    """Tight bbox derived from OLD Position foot + centroid.
       Body half-height ≈ (foot_y - cy); scale by 2.5 for full height.
       Bbox is anchored on foot_y at the bottom."""
    half_h = max(20.0, foot_y - cy)                # guard against tiny/degenerate
    body_h = 2.5 * half_h
    body_w = 0.55 * body_h
    x0 = max(0, int(cx - body_w * 0.55))
    x1 = min(W, int(cx + body_w * 0.55))
    y0 = max(0, int(foot_y - body_h * 1.10))
    y1 = min(H, int(foot_y + body_h * 0.05))
    return [x0, y0, x1, y1]

def build_frame_to_base(match):
    """For a given match, build dict: frame -> base_of_clip_containing_this_frame."""
    z = np.load(TRACKLETS, allow_pickle=True)
    games = z['games']; bases = z['bases']
    out = {}
    for g, b in zip(games, bases):
        if str(g) != match: continue
        for f in range(int(b), int(b)+100):
            out[f] = int(b)
    return out

@functools.lru_cache(maxsize=6)
def load_clip(match, base):
    """Return dict frame_num -> list of {obj_id, mask (1080x1920 uint8), cx, cy}."""
    p = f'{SAM3_DIR}/{match}__{base}.json.gz'
    with gzip.open(p, 'rt') as f:
        d = json.load(f)
    frames = {}
    for entry in d['frames']:
        objs = []
        for o in entry['objects']:
            m = None
            if 'rle' in o:
                try:
                    m = coco_mask.decode(o['rle'])
                except Exception:
                    m = None
            if m is None and 'rle_352' in o:
                try:
                    lo = coco_mask.decode(o['rle_352'])   # (352, 640)
                    m = cv2.resize(lo, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                except Exception:
                    m = None
            if m is None: continue
            ys, xs = np.where(m > 0)
            if len(xs) < 20:
                continue
            cx = float((xs.min() + xs.max()) / 2)
            cy = float((ys.min() + ys.max()) / 2)
            objs.append({'obj_id': o['obj_id'], 'mask': m,
                         'x0': int(xs.min()), 'y0': int(ys.min()),
                         'x1': int(xs.max())+1, 'y1': int(ys.max())+1,
                         'cx': cx, 'cy': cy})
        frames[entry['framenum']] = objs
    return frames

def bbox_around_centroid(cx, cy, half=280, W=1920, H=1080):
    x0 = max(0, int(cx - 0.6*half)); x1 = min(W, int(cx + 0.6*half))
    y0 = max(0, int(cy - 1.2*half)); y1 = min(H, int(cy + 1.2*half))
    return [x0, y0, x1, y1]

def match_sam3(objs, cx, cy, max_dist=80.0):
    """Nearest SAM3 mask centroid to the OLD-Position centroid."""
    if not objs: return None
    best = None; best_d = 1e9
    for o in objs:
        d = (o['cx'] - cx)**2 + (o['cy'] - cy)**2
        if d < best_d:
            best_d = d; best = o
    if best is None or best_d > max_dist*max_dist:
        return None
    return best

def make_masked_crop(img, m):
    """Given the object's mask + bbox, produce a bbox fed to ViTDet and a masked image variant."""
    # Expand bbox by 10% for context
    x0, y0, x1, y1 = m['x0'], m['y0'], m['x1'], m['y1']
    w = x1 - x0; h = y1 - y0
    pad_x = int(0.10 * w); pad_y = int(0.10 * h)
    x0 = max(0, x0 - pad_x); y0 = max(0, y0 - pad_y)
    x1 = min(1920, x1 + pad_x); y1 = min(1080, y1 + pad_y)
    # Mask: keep only the target player's pixels; rest fades to grey to reduce bias
    mask = m['mask']
    grey = np.full_like(img, 128)
    m3 = np.stack([mask, mask, mask], axis=-1)
    masked = img * m3 + grey * (1 - m3)
    return [x0, y0, x1, y1], masked.astype(np.uint8)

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
    ap.add_argument('--frames_per_batch', type=int, default=8)
    ap.add_argument('--log_every', type=int, default=400)
    ap.add_argument('--ckpt_every', type=int, default=1200)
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

    frame_to_base = build_frame_to_base(M)
    covered = sum(1 for f in range(fmin, fmax+1) if f in frame_to_base)
    print(f'[batch] SAM3 coverage: {covered}/{fmax-fmin+1} frames ({100*covered/(fmax-fmin+1):.1f}%)')

    per_j = {j: {
        'frames':        np.zeros(n_frames, dtype=np.int32),
        'present':       np.zeros(n_frames, dtype=bool),
        'sam3_used':     np.zeros(n_frames, dtype=bool),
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
    autocast_dtype = {'fp32': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}[args.dtype]

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fmin)
    t0 = time.time()

    ckpt_path = args.out or f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2_masked.npz'
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    K = args.frames_per_batch
    idx = 0
    sam3_used_count = 0

    # Resume from prior checkpoint if present
    if os.path.exists(ckpt_path):
        try:
            prev = np.load(ckpt_path)
            for j in jerseys:
                for k in list(per_j[j].keys()):
                    key = f'{j}/{k}'
                    if key in prev:
                        per_j[j][k] = prev[key].copy()
            # Skip frames already marked present for ANY jersey (approximate resume point)
            done_mask = np.zeros(n_frames, dtype=bool)
            for j in jerseys:
                done_mask |= per_j[j]['present']
            first_missing = int(np.argmax(~done_mask)) if (~done_mask).any() else n_frames
            # Rewind a bit to be safe
            idx = max(0, first_missing - 20)
            sam3_used_count = int(sum(per_j[j]['sam3_used'].sum() for j in jerseys))
            print(f'[batch] resume: prior checkpoint had progress -> starting at frame idx {idx}, sam3_used={sam3_used_count}')
            cap.set(cv2.CAP_PROP_POS_FRAMES, fmin + idx * args.frame_stride)
        except Exception as e:
            print(f'[batch] resume failed: {e} - starting from 0')
            idx = 0

    with torch.inference_mode():
        while idx < n_frames:
            imgs_l, bc_l, bs_l, sz_l = [], [], [], []
            slot_owners = []

            for k in range(K):
                if idx >= n_frames: break
                f_abs = fmin + idx * args.frame_stride
                if args.frame_stride != 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
                ok, img = cap.read()
                if not ok:
                    idx = n_frames; break
                for j in jerseys:
                    per_j[j]['frames'][idx] = f_abs

                # SAM3 lookup for this frame
                base = frame_to_base.get(f_abs)
                sam3_frame_objs = None
                if base is not None:
                    clip = load_clip(M, base)
                    sam3_frame_objs = clip.get(f_abs)

                for j in jerseys:
                    df = players[j]
                    if f_abs not in df.index: continue
                    row = df.loc[f_abs]
                    ocx, ocy = float(row.cx), float(row.cy)

                    bb = None; used_sam3 = False; crop_img = img
                    if sam3_frame_objs:
                        m = match_sam3(sam3_frame_objs, ocx, ocy)
                        if m is not None:
                            bb, crop_img = make_masked_crop(img, m)
                            used_sam3 = True
                    if bb is None:
                        bb = tight_bbox_from_foot_cy(ocx, ocy, float(row.foot_x), float(row.foot_y))

                    if bb[2]-bb[0] < 10 or bb[3]-bb[1] < 10: continue
                    ds = ViTDetDataset(model_cfg, crop_img, np.array([bb], dtype=np.float32))
                    for _, item in enumerate(ds):
                        imgs_l.append(torch.from_numpy(item['img']))
                        bc_l.append(torch.from_numpy(item['box_center']))
                        bs_l.append(torch.tensor(float(item['box_size'])))
                        sz_l.append(torch.from_numpy(item['img_size']))
                        slot_owners.append((j, idx, bb, used_sam3))
                    if used_sam3: sam3_used_count += 1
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

            for m, (j, i_out, bb, used_sam3) in enumerate(slot_owners):
                per_j[j]['present'][i_out]      = True
                per_j[j]['sam3_used'][i_out]    = used_sam3
                per_j[j]['body_pose'][i_out]    = body_pose[m]
                per_j[j]['betas'][i_out]        = betas[m]
                per_j[j]['global_orient'][i_out]= orient[m]
                per_j[j]['pred_cam_t'][i_out]   = cam_t[m]
                per_j[j]['bbox'][i_out]         = bb

            if idx % args.log_every < K:
                dt = time.time() - t0
                fps = idx / max(dt, 1e-6)
                remaining = (n_frames - idx) / max(fps, 1e-6)
                print(f'[batch] {idx}/{n_frames}   {fps:.1f} f/s   ETA {remaining/60:.1f} min   sam3_crops={sam3_used_count}')
            if idx % args.ckpt_every < K:
                save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
                print(f'[batch] checkpoint written at frame {idx}')
    cap.release()
    save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
    dt = time.time() - t0
    print(f'[batch] DONE. wrote {ckpt_path}   n_frames={n_frames}   {dt/60:.1f} min   avg {n_frames/dt:.1f} f/s')
    print(f'[batch] SAM3 mask-cropped inferences: {sam3_used_count}')

if __name__ == '__main__':
    main()
