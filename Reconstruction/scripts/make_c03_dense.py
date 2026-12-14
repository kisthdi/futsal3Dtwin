"""Per-quarter C03 dense label table (Reconstruction/cache/<M>_<Q>_c03_dense.parquet) for build_unified.py:
a slice of the match-wide per-frame arrays in cache/c03/vendor_labels_poss.npz over the quarter's tracking frames."""
import argparse, numpy as np, pandas as pd
COLS = ['inplay', 'state', 'evt', 'ipoop', 'poss', 'poss4', 'owner', 'touch_start', 'touch_end', 'single_touch', 'shot', 'shot_sub',
        'possactive', 'possgain', 'possrelease', 'possevt']
ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE'); ap.add_argument('--quarter', required=True)
ap.add_argument('--f0', type=int, required=True); ap.add_argument('--n', type=int, required=True); a = ap.parse_args()
z = np.load('Reconstruction/cache/c03/vendor_labels_poss.npz', allow_pickle=True)
fr = np.arange(a.f0, a.f0 + a.n)
d = pd.DataFrame({c: z[f'{c}/{a.match}'][fr] for c in COLS}); d['frame'] = fr
out = f'Reconstruction/cache/{a.match}_{a.quarter}_c03_dense.parquet'; d.to_parquet(out, index=False); print(out, d.shape)
