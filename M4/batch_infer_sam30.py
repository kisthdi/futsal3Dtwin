"""
HMR2 batch inference using the NEW SAM3.0 masks (player_masks_sam30).

Advantages over batch_infer_masked.py:
  - 100% frame coverage (vs 26.3% old)
  - Pre-computed jersey mapping (links.json) — no spatial guesswork
  - Tight crops for every frame

Fallback (only when links.json says player=null): tight bbox from OLD Position
foot_x, foot_y + cy (body_h ~ 2.5 * (foot_y - cy)).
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
NEW_MASKS = f'{PROJ}/Reconstruction/cache/sam30_masks/player_masks_sam30'   # persistent extraction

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
    """Tight fallback bbox derived from OLD Position foot + centroid."""
    half_h = max(20.0, foot_y - cy)
    body_h = 2.5 * half_h
    body_w = 0.55 * body_h
    x0 = max(0, int(cx - body_w * 0.55))
    x1 = min(W, int(cx + body_w * 0.55))
    y0 = max(0, int(foot_y - body_h * 1.10))
    y1 = min(H, int(foot_y + body_h * 0.05))
    return [x0, y0, x1, y1]

def load_links(match):
    with open(f'{NEW_MASKS}/{match}/links.json') as f:
        return json.load(f)

@functools.lru_cache(maxsize=6)
def load_clip_raw(match, base):
    """Return {framenum: {obj_id: rle_dict}} — no decoding, just index by obj_id."""
    p = f'{NEW_MASKS}/{match}/masks/{match}__{base}.json.gz'
    with gzip.open(p, 'rt') as fp:
        d = json.load(fp)
    out = {}
    for entry in d['frames']:
        out[entry['framenum']] = {o['obj_id']: o['rle'] for o in entry['objects'] if 'rle' in o}
    return out

def decode_mask_and_bbox(rle):
    m = coco_mask.decode(rle)
    if m.sum() < 20: return None
    ys, xs = np.where(m > 0)
    return {
        'mask': m,
        'x0': int(xs.min()), 'y0': int(ys.min()),
        'x1': int(xs.max())+1, 'y1': int(ys.max())+1,
    }

def make_masked_crop(img, m):
    x0, y0, x1, y1 = m['x0'], m['y0'], m['x1'], m['y1']
    w = x1 - x0; h = y1 - y0
    pad_x = int(0.10 * w); pad_y = int(0.10 * h)
    x0 = max(0, x0 - pad_x); y0 = max(0, y0 - pad_y)
    x1 = min(1920, x1 + pad_x); y1 = min(1080, y1 + pad_y)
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
    # Atomic write: numpy auto-appends .npz, so we handle that.
    tmp_base = path + '.tmp'         # what we pass to numpy
    tmp_actual = tmp_base + '.npz'   # what numpy actually creates
    np.savez_compressed(tmp_base, **save)
    os.replace(tmp_actual, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='664481WE')
    ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--video', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--frame_stride', type=int, default=1)
    ap.add_argument('--frames_per_batch', type=int, default=8)
    ap.add_argument('--log_every', type=int, default=800)
    ap.add_argument('--ckpt_every', type=int, default=2000)
    ap.add_argument('--dtype', default='bf16', choices=['fp32','fp16','bf16'])
    ap.add_argument('--batch_pause_ms', type=int, default=0, help='sleep between batches to lower sustained load')
    args = ap.parse_args()
    M, Q = args.match, args.quarter

    video = args.video or f'{PROJ}/Video/{M}_deid.mp4'
    if not os.path.exists(video):
        cands = sorted(glob.glob(f'{PROJ}/Video/{M}_deid*.mp4'))
        if cands: video = cands[0]
    assert os.path.exists(video)
    print(f'[sam30] video: {video}')

    cache = f'{PROJ}/Reconstruction/cache/{M}_{Q}_old_position'
    players = load_players(cache)
    jerseys = sorted(players.keys())
    print(f'[sam30] jerseys: {jerseys}')

    fmin = int(min(df.index.min() for df in players.values()))
    fmax = int(max(df.index.max() for df in players.values()))
    n_frames = (fmax - fmin) // args.frame_stride + 1
    print(f'[sam30] frames {fmin}..{fmax}  n={n_frames}  stride={args.frame_stride}  fpb={args.frames_per_batch}  dtype={args.dtype}')

    LINKS = load_links(M)
    print(f'[sam30] loaded links.json ({len(LINKS)} sessions for {M})')

    # Prebuild session-base-per-frame index using the fact that base = floor(f/100)*100
    per_j = {j: {
        'frames':        np.zeros(n_frames, dtype=np.int32),
        'present':       np.zeros(n_frames, dtype=bool),
        'mask_source':   np.zeros(n_frames, dtype=np.int8),  # 0=none, 1=sam30, 2=fallback
        'body_pose':     np.zeros((n_frames, 23, 3, 3), dtype=np.float32),
        'betas':         np.zeros((n_frames, 10),        dtype=np.float32),
        'global_orient': np.zeros((n_frames, 1, 3, 3),   dtype=np.float32),
        'pred_cam_t':    np.zeros((n_frames, 3),         dtype=np.float32),
        'bbox':          np.zeros((n_frames, 4),         dtype=np.int32),
    } for j in jerseys}

    print('[sam30] loading HMR2 ...')
    download_models(CACHE_DIR_4DHUMANS)
    model, model_cfg = load_hmr2(DEFAULT_CHECKPOINT)
    device = torch.device('cuda')
    model = model.to(device).eval()
    autocast_dtype = {'fp32': None, 'fp16': torch.float16, 'bf16': torch.bfloat16}[args.dtype]

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fmin)
    t0 = time.time()

    ckpt_path = args.out or f'{PROJ}/Reconstruction/pose/{M}_{Q}_hmr2_sam30.npz'
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    # Resume from prior checkpoint
    K = args.frames_per_batch
    idx = 0
    sam30_count = 0
    fallback_count = 0
    if os.path.exists(ckpt_path):
        try:
            prev = np.load(ckpt_path)
            for j in jerseys:
                for k in list(per_j[j].keys()):
                    key = f'{j}/{k}'
                    if key in prev: per_j[j][k] = prev[key].copy()
            done_mask = np.zeros(n_frames, dtype=bool)
            for j in jerseys: done_mask |= per_j[j]['present']
            first_missing = int(np.argmax(~done_mask)) if (~done_mask).any() else n_frames
            idx = max(0, first_missing - 20)
            sam30_count    = int(sum((per_j[j]['mask_source']==1).sum() for j in jerseys))
            fallback_count = int(sum((per_j[j]['mask_source']==2).sum() for j in jerseys))
            print(f'[sam30] resume from frame_idx {idx}  (sam30={sam30_count}, fallback={fallback_count})')
            cap.set(cv2.CAP_PROP_POS_FRAMES, fmin + idx * args.frame_stride)
        except Exception as e:
            print(f'[sam30] resume failed: {e}'); idx = 0

    with torch.inference_mode():
        while idx < n_frames:
            imgs_l, bc_l, bs_l, sz_l = [], [], [], []
            slots = []

            for k in range(K):
                if idx >= n_frames: break
                f_abs = fmin + idx * args.frame_stride
                if args.frame_stride != 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_abs)
                ok, img = cap.read()
                if not ok:
                    idx = n_frames; break
                for j in jerseys: per_j[j]['frames'][idx] = f_abs

                base = (f_abs // 100) * 100
                sess = LINKS.get(str(base), {})
                clip = None  # lazy-load

                for j in jerseys:
                    df = players[j]
                    if f_abs not in df.index: continue
                    row = df.loc[f_abs]
                    ocx, ocy = float(row.cx), float(row.cy)
                    bb = None; crop_img = img; source = 0

                    # Find obj_id linked to this jersey in the current session
                    target_oid = None
                    for oid_str, info in sess.items():
                        if info.get('player') == j:
                            target_oid = int(oid_str); break
                    if target_oid is not None:
                        if clip is None: clip = load_clip_raw(M, base)
                        rle = clip.get(f_abs, {}).get(target_oid)
                        if rle is not None:
                            m = decode_mask_and_bbox(rle)
                            if m is not None:
                                bb, crop_img = make_masked_crop(img, m)
                                source = 1
                    if bb is None:
                        bb = tight_bbox_from_foot_cy(ocx, ocy, float(row.foot_x), float(row.foot_y))
                        source = 2

                    if bb[2]-bb[0] < 10 or bb[3]-bb[1] < 10: continue
                    ds = ViTDetDataset(model_cfg, crop_img, np.array([bb], dtype=np.float32))
                    for _, item in enumerate(ds):
                        imgs_l.append(torch.from_numpy(item['img']))
                        bc_l.append(torch.from_numpy(item['box_center']))
                        bs_l.append(torch.tensor(float(item['box_size'])))
                        sz_l.append(torch.from_numpy(item['img_size']))
                        slots.append((j, idx, bb, source))
                    if source == 1: sam30_count += 1
                    elif source == 2: fallback_count += 1
                idx += 1

            if not imgs_l: continue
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

            for m_i, (j, i_out, bb, source) in enumerate(slots):
                per_j[j]['present'][i_out]      = True
                per_j[j]['mask_source'][i_out]  = source
                per_j[j]['body_pose'][i_out]    = body_pose[m_i]
                per_j[j]['betas'][i_out]        = betas[m_i]
                per_j[j]['global_orient'][i_out]= orient[m_i]
                per_j[j]['pred_cam_t'][i_out]   = cam_t[m_i]
                per_j[j]['bbox'][i_out]         = bb

            if idx % args.log_every < K:
                dt = time.time() - t0
                fps = idx / max(dt, 1e-6)
                rem = (n_frames - idx) / max(fps, 1e-6)
                print(f'[sam30] {idx}/{n_frames}   {fps:.1f} f/s   ETA {rem/60:.1f} min   sam30={sam30_count} fallback={fallback_count}')
            if idx % args.ckpt_every < K:
                save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
                print(f'[sam30] ckpt at {idx}')
            # Brief pause to reduce sustained GPU+CPU rail draw
            if args.batch_pause_ms > 0:
                time.sleep(args.batch_pause_ms / 1000.0)
    cap.release()
    save_ckpt(ckpt_path, jerseys, per_j, fmin, fmax, n_frames)
    dt = time.time() - t0
    print(f'[sam30] DONE. wrote {ckpt_path}  n={n_frames}  {dt/60:.1f} min  avg {n_frames/dt:.1f} f/s')
    print(f'[sam30]   sam30 crops: {sam30_count}   fallback crops: {fallback_count}')

if __name__ == '__main__':
    main()
