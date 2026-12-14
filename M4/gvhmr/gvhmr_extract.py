"""Per-player GVHMR inputs for Q01 from our SAM3 boxes: ViTPose-H 2D keypoints +
HMR2 image features, using GVHMR's own preprocessing. Decodes the video once.
Run from the GVHMR repo root. Resumable (checkpoints every CKPT_EVERY frames)."""
import os, sys, json, time, torch, numpy as np, cv2
sys.path.insert(0, os.getcwd())
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
from hmr4d.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD
from hmr4d.utils.preproc.vitpose import VitPoseExtractor
from hmr4d.utils.preproc.vitfeat_extractor import Extractor
from hmr4d.utils.geo.flip_utils import flip_heatmap_coco17
from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps

QQ = os.environ.get('GV_Q', 'q01')                          # quarter (lower case), default q01
IN = os.path.expanduser(f'~/sam3db/sam3db_{QQ}_full_input'); OUT = os.path.expanduser(f'~/sam3db/gvhmr_{QQ}'); os.makedirs(OUT, exist_ok=True)
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
IMG_DS, CHUNK, BS, CKPT_EVERY = 0.5, 128, 64, 1024
PAD = 0.15                      # our SAM3 boxes were padded by 15% of w/h

meta = json.load(open(f'{IN}/bboxes.json')); f0 = meta['first_frame']; N = meta['last_frame'] - f0 + 1
xys = {}
for j in JERSEYS:
    arr = np.full((N, 4), np.nan)
    for fs, per in meta['bboxes'].items():
        if j in per:
            x1, y1, x2, y2 = per[j]; w, h = x2 - x1, y2 - y1
            w0, h0 = w / (1 + 2 * PAD), h / (1 + 2 * PAD); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            arr[int(fs) - f0] = [cx - w0 / 2, cy - h0 / 2, cx + w0 / 2, cy + h0 / 2]
    ok = ~np.isnan(arr[:, 0]); idx = np.arange(N)
    for c in range(4): arr[:, c] = np.interp(idx, idx[ok], arr[ok, c])
    xys[j] = get_bbx_xys_from_xyxy(torch.from_numpy(arr).float(), base_enlarge=1.2).float()   # (N,3)
    print(j, 'boxes present', int(ok.sum()), '/', N, flush=True)

state_p = f'{OUT}/partial.pt'
if os.path.exists(state_p):
    st = torch.load(state_p); start = st['next']; vit = st['vit']; feat = st['feat']; print('resume at', start, flush=True)
else:
    start = 0; vit = {j: torch.zeros(N, 17, 3) for j in JERSEYS}; feat = {j: torch.zeros(N, 1024) for j in JERSEYS}

vp = VitPoseExtractor(tqdm_leave=False); ex = Extractor(tqdm_leave=False)
mean, std = torch.tensor(IMAGE_MEAN).float(), torch.tensor(IMAGE_STD).float()
cap = cv2.VideoCapture(f'{IN}/{QQ}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
t0 = time.time(); fr = start; last_ck = start
while fr < N:
    frames = []
    for _ in range(min(CHUNK, N - fr)):
        ok, im = cap.read()
        if not ok: break
        frames.append(cv2.resize(im[..., ::-1], (0, 0), fx=IMG_DS, fy=IMG_DS))
    if not frames: break
    L = len(frames); crops, bxs, keys = [], [], []
    for j in JERSEYS:
        b = xys[j][fr:fr + L]
        for i in range(L):
            d = float(b[i, 2] * IMG_DS / 256 / 2.0)
            img = cv2.GaussianBlur(frames[i], (5, 5), (d - 1) / 2) if d > 1.1 else frames[i]
            c, bd = crop_and_resize(img, b[i, :2].numpy() * IMG_DS, float(b[i, 2]) * IMG_DS, 256, enlarge_ratio=1.0)
            crops.append(c); bxs.append(bd); keys.append((j, fr + i))
    imgs = ((torch.from_numpy(np.stack(crops)).float() / 255.0 - mean) / std).permute(0, 3, 1, 2)
    bxs = torch.from_numpy(np.stack(bxs)).float() / IMG_DS
    with torch.no_grad():
        for s in range(0, len(imgs), BS):
            ib = imgs[s:s + BS].cuda()
            fe = ex.extractor({'img': ib}).float().cpu()
            ic = ib[:, :, :, 32:224]
            hm, hmf = vp.pose(torch.cat([ic, ic.flip(3)], 0)).chunk(2)
            hm = ((hm + flip_heatmap_coco17(hmf)) * 0.5).float().cpu().numpy()
            bb = bxs[s:s + BS]
            scale = (torch.cat((bb[:, [2]] * 24 / 32, bb[:, [2]]), 1) / 200).numpy()
            preds, maxv = keypoints_from_heatmaps(heatmaps=hm, center=bb[:, :2].numpy(), scale=scale, use_udp=True)
            kp = torch.from_numpy(np.concatenate((preds, maxv), -1)).float()
            for k in range(len(ib)):
                j, f = keys[s + k]; vit[j][f] = kp[k]; feat[j][f] = fe[k]
    fr += L
    if fr - last_ck >= CKPT_EVERY or fr >= N:
        torch.save({'next': fr, 'vit': vit, 'feat': feat}, state_p); last_ck = fr
        el = time.time() - t0; print(f'[{fr}/{N}] {el:.0f}s  eta {el / max(1, fr - start) * (N - fr):.0f}s', flush=True)
for j in JERSEYS:
    torch.save({'bbx_xys': xys[j], 'vitpose': vit[j], 'features': feat[j], 'first_frame': f0}, f'{OUT}/{j}_inputs.pt')
print('done', flush=True)
