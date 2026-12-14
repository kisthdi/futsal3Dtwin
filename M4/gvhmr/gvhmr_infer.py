"""GVHMR inference on the per-player Q01 inputs from gvhmr_extract.py.
Static camera; K = our fisheye calibration's centre focal (local scale of the
equidistant projection). The sequence is run in overlapping windows (the
relative transformer attends +-60 frames anyway) and stitched at the middle
of each overlap. Saves per player: body_pose (N,63), global_orient (N,3),
transl (N,3), betas (N,10) in GVHMR's gravity-aligned world (y up).
Run from the GVHMR repo root:  python tools/gvhmr_infer.py [--partial]"""
import os, sys, time, torch, numpy as np
sys.path.insert(0, os.getcwd())
import hydra
from hydra import initialize_config_module, compose
from hmr4d.utils.geo_transform import compute_cam_angvel

QQ = os.environ.get('GV_Q', 'q01')
IN = os.path.expanduser(f'~/sam3db/gvhmr_{QQ}')
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
WIN, OVL = 2048, 256
K = torch.tensor([[581.5987, 0, 939.9598], [0, 581.5987, 520.6986], [0, 0, 1]]).float()
PARTIAL = '--partial' in sys.argv

def load(j):
    if not PARTIAL:
        return torch.load(f'{IN}/{j}_inputs.pt')
    st = torch.load(f'{IN}/partial.pt'); n = st['next']
    return {'vitpose': st['vit'][j][:n], 'features': st['feat'][j][:n], 'bbx_xys': None, 'n': n}

with initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
    # inference-only subset of hmr4d/configs/store_gvhmr.py (the rest needs renderers/datasets)
    import hmr4d.model.gvhmr.gvhmr_pl_demo, hmr4d.model.gvhmr.utils.endecoder
    import hmr4d.model.common_utils.optimizer, hmr4d.model.common_utils.scheduler_cfg
    import hmr4d.network.gvhmr.relative_transformer
    cfg = compose(config_name='demo', overrides=[f'video_name={QQ}', 'static_cam=True'])
model = hydra.utils.instantiate(cfg.model, _recursive_=False)
model.load_pretrained_model(cfg.ckpt_path)
model = model.eval().cuda()

if PARTIAL:   # rebuild boxes exactly as the extractor does
    src = open('tools/gvhmr_extract.py').read().split("state_p =")[0]
    ns = {}; exec(src, ns); XYS = ns['xys']

def run(d, a, b):
    L = b - a
    data = {'length': torch.tensor(L), 'bbx_xys': d['bbx_xys'][a:b], 'kp2d': d['vitpose'][a:b],
            'K_fullimg': K.repeat(L, 1, 1), 'cam_angvel': compute_cam_angvel(torch.eye(3).repeat(L, 1, 1)),
            'f_imgseq': d['features'][a:b]}
    with torch.no_grad():
        p = model.predict(data, static_cam=True)
    return {k: v.detach().cpu() for k, v in p['smpl_params_global'].items()}, \
           {k: v.detach().cpu() for k, v in p['smpl_params_incam'].items()}

for j in JERSEYS:
    t0 = time.time(); d = load(j)
    if PARTIAL: d['bbx_xys'] = XYS[j][:d['n']]
    N = len(d['vitpose'])
    starts = list(range(0, max(1, N - OVL), WIN - OVL))
    out = {k: np.zeros((N, s)) for k, s in [('body_pose', 63), ('global_orient', 3), ('transl', 3), ('betas', 10)]}
    inc = {k: np.zeros((N, 3)) for k in ['global_orient', 'transl']}
    for si, a in enumerate(starts):
        b = min(N, a + WIN)
        g, c = run(d, a, b)
        lo = 0 if si == 0 else OVL // 2                        # keep from middle of the left overlap
        hi = (b - a) if b == N else (b - a) - OVL // 2
        for k in out: out[k][a + lo:a + hi] = g[k][lo:hi].numpy()
        for k in inc: inc[k][a + lo:a + hi] = c[k][lo:hi].numpy()
        if b == N: break
    np.savez(f'{IN}/{j}_gvhmr{"_partial" if PARTIAL else ""}.npz', **out,
             incam_global_orient=inc['global_orient'], incam_transl=inc['transl'],
             kp_conf=d['vitpose'][:, :, 2].numpy(), win_starts=np.array(starts), first_frame=int(d.get('first_frame', 11220)))
    print(f'{j}: {N} frames, {len(starts)} windows, {time.time() - t0:.0f}s', flush=True)
print('done')
