"""Player-view camera yaw for the Unreal POV cameras (Reconstruction/export/<M>_<Q>/pov_yaw_ue.json, key '_full').

Facing = the Head bone's forward axis (local -Y on the Ch38 skeleton) from the stage-2 motion (refined_full_gv_s3),
projected on the ground, kept within 80 deg of the hips, unwrapped and smoothed. UE yaw in degrees (component space = UE world: cm, Y flipped).
Run: python pov_yaw.py Q04 Q07 [--check]   (--check compares Q01 with its existing pov_yaw_ue.json)
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
PROJ = PROJECT_ROOT
M, JERSEYS, SIG = os.environ.get('MATCH', '664481WE'), ['B1', 'B2', 'B3', 'B4', 'B5', 'R1', 'R2', 'R3', 'R4', 'R5'], 4.0
MAX_DEV = np.radians(80)   # head yaw relative to the hips
CHAIN = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head']


def head_yaw(Q, j):
    d = f'{PROJ}/Reconstruction/export/{M}_{Q}/refined_full_gv_s3'
    meta = json.load(open(f'{d}/{j}_meta.json')); B, N = len(meta['bones']), meta['frames']
    q = np.fromfile(f'{d}/{j}_rot.bin', np.float32).reshape(N, B, 4).astype(float)
    W = R.identity(N); yaws = {}
    for b in CHAIN:
        W = W * R.from_quat(q[:, meta['bones'].index(b), [1, 2, 3, 0]])
        if b in ('Hips', 'Head'): f = W.apply([0.0, -1.0, 0.0]); yaws[b] = np.arctan2(f[:, 1], f[:, 0])
    dev = np.clip((yaws['Head'] - yaws['Hips'] + np.pi) % (2 * np.pi) - np.pi, -MAX_DEV, MAX_DEV)   # no owl turns
    y = np.unwrap(yaws['Hips'] + dev)
    return np.degrees(gaussian_filter1d(y, SIG))


def main():
    qs = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--check' in sys.argv:
        old = json.load(open(f'{PROJ}/Reconstruction/export/{M}_Q01/pov_yaw_ue.json'))['_full']
        for j in JERSEYS:
            a, b = head_yaw('Q01', j), np.array(old[j])
            d = (a - b + 180) % 360 - 180
            print(j, f'median |diff| {np.median(np.abs(d)):.1f} deg, p90 {np.percentile(np.abs(d), 90):.1f}')
    for Q in qs:
        fn = f'{PROJ}/Reconstruction/export/{M}_{Q}/pov_yaw_ue.json'
        try: out = json.load(open(fn))                       # keep other keys (Q01 has '_clip')
        except FileNotFoundError: out = {}
        out['_full'] = {j: [round(float(v), 2) for v in head_yaw(Q, j)] for j in JERSEYS}
        json.dump(out, open(fn, 'w'))
        print(Q, 'written')


if __name__ == '__main__':
    main()
