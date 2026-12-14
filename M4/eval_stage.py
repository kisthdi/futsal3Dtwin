"""Compare refined motion versions on a frame window: raw pose/root consistency,
foot sliding after locking, foot gap (splits), knee bend, jitter.
  python M4/eval_stage.py --ranges _full,_full_gv --n 22050"""
import argparse, sys, numpy as np
sys.path.insert(0, 'M4')
import refine_motion as rm

ap = argparse.ArgumentParser()
ap.add_argument('--ranges', default='_full,_full_gv'); ap.add_argument('--n', type=int, default=22050)
ap.add_argument('--jerseys', default=','.join(rm.JERSEYS))
a = ap.parse_args()
rig = rm.Rig(f'{rm.EXP}/rest_ch38.json')
rows = {}
for rng in a.ranges.split(','):
    acc = []
    for j in a.jerseys.split(','):
        fr, pres, q, pel_m, yaw = rm.load_csv(j, rng)
        q, pel_m, yaw = q[:a.n], pel_m[:a.n], yaw[:a.n]
        c0, p0, k0 = rm.refine(rig, q, pel_m, yaw, raw=True)
        c1, p1, _ = rm.refine(rig, q, pel_m, yaw)
        m0 = rm.metrics(rig, c0, p0, k0); m1 = rm.metrics(rig, c1, p1, k0)
        wp = rm.fk(rig, c1) + p1[:, None, :]
        L, Rt = wp[:, rig.idx['LeftFoot'], :2], wp[:, rig.idx['RightFoot'], :2]
        gap = np.linalg.norm(L - Rt, axis=1)
        spd = np.r_[0, np.linalg.norm(np.diff(p1[:, :2], axis=0), axis=1)]
        slow = rm.gaussian_filter1d(spd, 5) < 3.0                     # < ~0.9 m/s: not striding
        knee = []
        for s in ('Left', 'Right'):
            H, K, A = (wp[:, rig.idx[f'{s}{b}']] for b in ('UpLeg', 'Leg', 'Foot'))
            u, v = H - K, A - K
            knee.append(np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))))
        knee = np.concatenate(knee)
        cf = np.mean([k0['Left'].mean(), k0['Right'].mean()])
        acc.append([(m0['skate_L'] + m0['skate_R']) / 2, (m1['skate_L'] + m1['skate_R']) / 2, cf,
                    np.percentile(gap, 99), np.mean(gap > 80), np.mean(gap[slow] > 70), np.median(knee), np.mean(knee > 175),
                    m1['rot_jitter_deg'], m1['hipz_jitter']])
    rows[rng] = np.array(acc).mean(0)
hdr = ['raw slide cm/f', 'slide after lock', 'contact frac', 'foot gap p99 cm', 'gap>80cm', 'standing gap>70', 'knee med deg', 'knee>175', 'rot jitter', 'hip-z jitter']
print(f'{"":14s}' + ''.join(f'{h:>17s}' for h in hdr))
for k, v in rows.items():
    print(f'{k:14s}' + ''.join(f'{x:17.3f}' for x in v))
