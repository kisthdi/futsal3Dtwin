"""Prepare Q01-wide SAM 3D Body input on the DGX.

Output /tmp/sam3db_q01_input/:
  frames/frame_XXXXX.jpg        # every 5th frame of Q01 (~4411 frames)
  bboxes.json                   # {frame: {jersey: [x1,y1,x2,y2]}}
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, json, gzip, functools, cv2, numpy as np, subprocess
from pycocotools import mask as coco_mask

PROJ = PROJECT_ROOT
M, Q = '664481WE', 'Q01'
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
STRIDE = 5

world = np.load(f'{PROJ}/Reconstruction/pose/{M}_{Q}_world_smooth_sam30.npz')
f_start, f_end = int(world['frame_range'][0]), int(world['frame_range'][1])
sample_frames = list(range(f_start, f_end + 1, STRIDE))
print(f'Q01 frames {f_start}..{f_end}   sampling stride={STRIDE}  → {len(sample_frames)} frames')

OUT = '/tmp/sam3db_q01_input'
os.makedirs(f'{OUT}/frames', exist_ok=True)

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

cap = cv2.VideoCapture(f'{PROJ}/Video/{M}_deid.mp4')
bboxes = {}
n_bbox = 0
for i, f in enumerate(sample_frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        print(f'  frame {f}: read failed'); continue
    cv2.imwrite(f'{OUT}/frames/frame_{f:05d}.jpg', img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    per_j = {}
    for j in JERSEYS:
        mk = get_sam3_mask(f, j)
        if mk is None: continue
        bb = mask_bbox(mk)
        if bb is None: continue
        per_j[j] = bb
        n_bbox += 1
    bboxes[str(f)] = per_j
    if i % 500 == 0:
        print(f'  [{i:5d}/{len(sample_frames)}] frame {f}  players={len(per_j)}')

cap.release()
with open(f'{OUT}/bboxes.json', 'w') as fp:
    json.dump({'match': M, 'quarter': Q, 'stride': STRIDE,
               'first_frame': f_start, 'last_frame': f_end,
               'image_size': [1920, 1080], 'jerseys': JERSEYS,
               'sample_frames': sample_frames, 'bboxes': bboxes}, fp)

n_files = len(os.listdir(f'{OUT}/frames'))
sz = sum(os.path.getsize(f'{OUT}/frames/'+f) for f in os.listdir(f'{OUT}/frames'))/1e9
print(f'wrote {n_files} frames ({sz:.2f} GB) + {n_bbox} bboxes to {OUT}')
