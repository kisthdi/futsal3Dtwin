"""Check a test clip (Runner/pipeline.py --make-clip) against the full quarter it was cut from: every stage of the clip
should reproduce the full run on the same frames. Smoothing and refinement look a few frames past each end, so those
are compared away from the clip edges.

  python Runner/compare_clip.py --match 664481WE --clip Q04clip
"""
import os, sys, json, glob, argparse
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import REC, JERSEYS, cfg

EDGE = 90   # frames ignored at each clip end for smoothed / refined outputs (3 s)


def ang(a, b):
    """Angle (deg) between rotation matrices or quaternions (xyzw)."""
    ra = R.from_matrix(a) if a.shape[-1] == 3 else R.from_quat(a)
    rb = R.from_matrix(b) if b.shape[-1] == 3 else R.from_quat(b)
    return np.degrees((ra.inv() * rb).magnitude())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE'); ap.add_argument('--clip', default='Q04clip'); a = ap.parse_args()
    M, C = a.match, a.clip
    info = json.load(open(f'{REC}/cache/{M}_{C}_clip.json')); Q, f0, n = info['source'], info['first_frame'], info['frames']
    rows = []

    def row(stage, what, value, limit, unit):
        ok = value <= limit; rows.append((stage, what, value, limit, unit, ok))

    # player tracks
    tc, tf = pd.read_parquet(f'{REC}/tracks/{M}_{C}_players.parquet'), pd.read_parquet(f'{REC}/tracks/{M}_{Q}_players.parquet')
    m = tc.merge(tf, on=['frame', 'jersey'], suffixes=('_c', '_f'))
    m = m[(m.frame >= f0 + EDGE) & (m.frame < f0 + n - EDGE)]
    row('Player tracks', 'position, max difference', float(np.hypot(m.x_m_c - m.x_m_f, m.y_m_c - m.y_m_f).max()), 0.01, 'm')

    # HMR2.0 per-frame pose: same network, same crops -> the same numbers
    zc, zf = np.load(f'{REC}/pose/{M}_{C}_hmr2_sam30.npz'), np.load(f'{REC}/pose/{M}_{Q}_hmr2_sam30.npz')
    d = []
    for j in JERSEYS:
        fc, ff = zc[f'{j}/frames'], zf[f'{j}/frames']; ic = np.where(zc[f'{j}/present'])[0]
        idx = {f: i for i, f in enumerate(ff)}; pairs = [(i, idx[fc[i]]) for i in ic if fc[i] in idx and zf[f'{j}/present'][idx[fc[i]]]]
        if pairs:
            i, k = map(np.array, zip(*pairs))
            d.append(ang(zc[f'{j}/body_pose'][i].reshape(-1, 3, 3), zf[f'{j}/body_pose'][k].reshape(-1, 3, 3)))
    d = np.concatenate(d)
    row('Body pose (HMR2.0)', 'joint angle, median difference', float(np.median(d)), 1.0, 'deg')
    row('Body pose (HMR2.0)', 'joint angle, 95th percentile', float(np.percentile(d, 95)), 5.0, 'deg')

    # refined character motion (after fusion with GVHMR, smoothing, foot locking)
    tag = cfg()['refine_tag']; dc, df = f'{REC}/export/{M}_{C}/refined_full_gv_{tag}', f'{REC}/export/{M}_{Q}/refined_full_gv_{tag}'
    d, dp = [], []
    for j in JERSEYS:
        mc, mf = json.load(open(f'{dc}/{j}_meta.json')), json.load(open(f'{df}/{j}_meta.json')); B = len(mc['bones'])
        qc = np.fromfile(f'{dc}/{j}_rot.bin', np.float32).reshape(mc['frames'], B, 4)
        qf = np.fromfile(f'{df}/{j}_rot.bin', np.float32).reshape(mf['frames'], B, 4)
        pc = np.fromfile(f'{dc}/{j}_pelvis.bin', np.float32).reshape(mc['frames'], 3)
        pf = np.fromfile(f'{df}/{j}_pelvis.bin', np.float32).reshape(mf['frames'], 3)
        o = mc['first_frame'] - mf['first_frame']; s = slice(EDGE, mc['frames'] - EDGE)
        d.append(ang(qc[s][..., [1, 2, 3, 0]].reshape(-1, 4), qf[o:o + mc['frames']][s][..., [1, 2, 3, 0]].reshape(-1, 4)))
        dp.append(np.linalg.norm(pc[s] - pf[o:o + mc['frames']][s], axis=1))
    d, dp = np.concatenate(d), np.concatenate(dp)
    row('Character motion', 'bone angle, median difference', float(np.median(d)), 2.0, 'deg')
    row('Character motion', 'bone angle, 95th percentile', float(np.percentile(d, 95)), 10.0, 'deg')
    row('Character motion', 'pelvis position, median difference', float(np.median(dp)), 5.0, 'cm')

    # 3D ball
    bc, bf = pd.read_csv(f'{REC}/export/{M}_{C}/ball_hybrid.csv'), pd.read_csv(f'{REC}/export/{M}_{Q}/ball_hybrid.csv')
    m = bc.merge(bf, on='frame', suffixes=('_c', '_f')); m = m[(m.frame >= f0 + EDGE) & (m.frame < f0 + n - EDGE)]
    e = np.sqrt((m.x_m_c - m.x_m_f) ** 2 + (m.y_m_c - m.y_m_f) ** 2 + (m.z_m_c - m.z_m_f) ** 2)
    row('3D ball', 'position, median difference', float(e.median()), 0.05, 'm')

    print(f'{M} {C}: frames {f0}..{f0 + n - 1} vs the full {Q} run (edges of {EDGE} frames skipped for smoothed outputs)\n')
    for st, what, v, lim, u, ok in rows:
        print(f"{'✓' if ok else '✗'} {st:20s} {what:38s} {v:8.3f} {u:3s} (limit {lim} {u})")
    sys.exit(0 if all(r[-1] for r in rows) else 1)


if __name__ == '__main__':
    main()
