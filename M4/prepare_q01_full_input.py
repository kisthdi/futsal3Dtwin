"""Prepare full Q01 (every frame) SAM 3D Body input.

Output /tmp/sam3db_q01_full_input/:
  q01.mp4            # Q01 segment as h264 mp4 (~1-2 GB, much smaller than PNG dumps)
  bboxes.json        # {frame: {jersey: [x1,y1,x2,y2]}}  for all 22050 frames
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, json, gzip, functools, cv2, numpy as np, subprocess
from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
import sys
M, Q = os.environ.get('MATCH', '664481WE'), (sys.argv[1] if len(sys.argv) > 1 else 'Q01')          # quarter as argv[1]
q = Q.lower()
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
FPS = 30.0

wp = f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz'
if os.path.exists(wp):
    world = np.load(wp); f_start, f_end = int(world['frame_range'][0]), int(world['frame_range'][1])
else:                               # before HMR2: the quarter's tracking range (same range HMR2 uses)
    import pandas as pd
    tr = pd.read_parquet(f'{PROJ}/Reconstruction/tracks/{M}_{Q}_players.parquet')
    fc = 'frame' if 'frame' in tr else 'framenum'; f_start, f_end = int(tr[fc].min()), int(tr[fc].max())
n_frames = f_end - f_start + 1
print(f'{Q} frames {f_start}..{f_end}  ({n_frames} total)')

OUT = f'/tmp/sam3db_{q}_full_input'
os.makedirs(OUT, exist_ok=True)

# 1. Extract Q01 segment as an mp4 (re-encoded, since stream-copy can't seek precisely)
print('extracting q01 mp4 segment...')
start_s = f_start / FPS
dur_s   = n_frames / FPS
src = f'{PROJ}/Video/{M}_deid.mp4'
subprocess.check_call([
    '/usr/bin/ffmpeg', '-y',
    '-ss', f'{start_s:.4f}',
    '-i', src, '-t', f'{dur_s:.4f}',
    '-c:v', 'libx264', '-crf', '20', '-preset', 'fast',
    '-pix_fmt', 'yuv420p', '-an',
    f'{OUT}/{q}.mp4',
], stderr=subprocess.DEVNULL)
mp4_sz = os.path.getsize(f'{OUT}/{q}.mp4') / 1e9
print(f'wrote q01.mp4  {mp4_sz:.2f} GB')

# 2. Bboxes for every frame from SAM3 masks
MASK_DIR = f'{PROJ}/Reconstruction/cache/sam30_masks/player_masks_sam30/{M}'
MASK_LINKS = json.load(open(f'{MASK_DIR}/links.json'))

@functools.lru_cache(maxsize=8)
def load_mask_clip(base):
    with gzip.open(f'{MASK_DIR}/masks/{M}__{base}.json.gz', 'rt') as fp:
        d = json.load(fp)
    return {e['framenum']: e['objects'] for e in d['frames']}

def get_sam3_mask(f_abs, jersey):
    base = int(f_abs // 100 * 100)
    sess = MASK_LINKS.get(str(base), {})
    target_oid = None
    for oid, info in sess.items():
        if info.get('player') == jersey:
            target_oid = int(oid); break
    if target_oid is None: return None
    try:
        objs = load_mask_clip(base).get(f_abs)
    except Exception:
        return None
    if not objs: return None
    for o in objs:
        if o['obj_id'] == target_oid and 'rle' in o:
            return coco_mask.decode(o['rle'])
    return None

def mask_bbox(mk, pad=0.15):
    ys, xs = np.where(mk > 0)
    if xs.size == 0: return None
    x1, x2 = xs.min(), xs.max(); y1, y2 = ys.min(), ys.max()
    w, h = x2 - x1, y2 - y1
    px, py = int(pad * w), int(pad * h)
    x1 = max(0, x1 - px); y1 = max(0, y1 - py)
    x2 = min(mk.shape[1] - 1, x2 + px); y2 = min(mk.shape[0] - 1, y2 + py)
    return [int(x1), int(y1), int(x2), int(y2)]

print('building bboxes for all frames...')
bboxes = {}
n_bbox = 0
for i, f in enumerate(range(f_start, f_end + 1)):
    per_j = {}
    for j in JERSEYS:
        mk = get_sam3_mask(f, j)
        if mk is None: continue
        bb = mask_bbox(mk)
        if bb is None: continue
        per_j[j] = bb
        n_bbox += 1
    if per_j: bboxes[str(f)] = per_j
    if i % 2000 == 0:
        print(f'  [{i:5d}/{n_frames}] frame {f}  bboxes_total={n_bbox}')

with open(f'{OUT}/bboxes.json', 'w') as fp:
    json.dump({'match': M, 'quarter': Q,
               'first_frame': f_start, 'last_frame': f_end,
               'image_size': [1920, 1080], 'jerseys': JERSEYS,
               'bboxes': bboxes}, fp)
bbox_sz = os.path.getsize(f'{OUT}/bboxes.json') / 1e6
print(f'wrote bboxes.json  {bbox_sz:.1f} MB  ({n_bbox} bboxes across {len(bboxes)} frames)')
