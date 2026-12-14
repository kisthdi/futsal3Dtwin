"""Hybrid ball: tracked (C03 ball3d.csv) + futsal physics + contact with the players' feet.

  possession (human labels, owner + frames): the ball is at the owner's foot: the toe closest to the
      tracked ball, pushed BALL_AHEAD in the direction the player moves, blended with the tracked position
  free flight (release -> next possession): ground passes are fitted as a rolling ball (straight line,
      constant turf deceleration ROLL_DECEL range) and aerial balls keep the ballistic fit from ball3d.py;
      either way the path is bent so it leaves the kicker's toe and arrives at the receiver's toe
  anything else (dead ball, no labels): the tracked ball, lightly smoothed
Spin: the ball rolls without slipping on the ground (omega = v / r about up x v); in the air it keeps its
last spin, slowly decaying.
Writes Reconstruction/export/<M>_<Q>/ball_hybrid.csv and ball_full_ue_hybrid.json (pos cm + rotation quat).
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, glob, json, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

PROJ = PROJECT_ROOT
sys.path.insert(0, f'{PROJ}/M4')
import refine_motion as rm

M, Q = os.environ.get('MATCH', '664481WE'), os.environ.get('QUARTER', 'Q01')          # env QUARTER (as M4/refine_motion.py)
F0 = int(os.environ['QUARTER_F0']) if 'QUARTER_F0' in os.environ else {'Q01': 11220, 'Q04': 78990, 'Q07': 147870}[Q]   # first tracking frame
EXP = f'{PROJ}/Reconstruction/export/{M}_{Q}'
LABELS = f'{PROJ}/Reconstruction/export/{M}_Q01'       # possession / status labels cover the whole match
R_BALL, FPS = 0.105, 30.0                    # futsal ball size 4: ~62-64 cm circumference
BALL_AHEAD = 0.18                            # m in front of the toe while dribbling
TRACK_W = 0.35                               # weight of the tracked position while dribbling
ROLL_DECEL = (0.3, 3.0)                      # m/s^2 on artificial turf
BLEND = 6                                    # frames: cross-fade between tracked / dribble / pass modes
MAX_BALL = 30.0                              # m/s, above a hard futsal shot


def feet(rig):
    """per player: (N, 2, 2) court-metre xy of the left / right toe, and pelvis xy velocity."""
    out = {}
    for j in rm.JERSEYS:
        fr, pres, q, pel, yaw = rm.load_csv(j, '_full_gv')
        comp, p, _ = rm.refine(rig, q, pel, yaw)
        wp = rm.fk(rig, comp) + p[:, None, :]                              # UE cm
        toes = np.stack([wp[:, rig.idx['LeftToeBase'], :2], wp[:, rig.idx['RightToeBase'], :2]], 1)
        toes = np.stack([toes[..., 0] / 100, -toes[..., 1] / 100], -1)     # -> court metres
        pv = np.gradient(np.c_[p[:, 0] / 100, -p[:, 1] / 100], axis=0) * FPS
        out[j] = (toes, gaussian_filter1d(pv, 3, axis=0))
        print(j, 'feet', flush=True)
    return out


def toe_near(F, j, i, ref):
    toes, _ = F[j]; d = np.linalg.norm(toes[i] - ref, axis=1); return toes[i, int(np.argmin(d))]


def fit_roll(track, p0, p1):
    """straight-ish rolling path from p0 to p1 with constant deceleration, fitted to the tracked samples."""
    n = len(track); tt = np.arange(n) / FPS; T = tt[-1] if n > 1 else 1 / FPS
    L = np.linalg.norm(p1 - p0)
    if L < 0.05: return np.repeat(p0[None], n, 0)
    u = (p1 - p0) / L
    def dist_along(a):                                         # decel a; initial speed so it reaches L at T
        v0 = L / T + 0.5 * a * T
        s = v0 * tt - 0.5 * a * tt ** 2
        return np.minimum(s, L)
    def res(x):
        return np.linalg.norm(p0 + dist_along(x[0])[:, None] * u - track, axis=1)
    ok = ~np.isnan(track[:, 0])
    if ok.sum() < 3: a = 1.0
    else:
        s = least_squares(lambda x: res(x)[ok], [1.0], bounds=([ROLL_DECEL[0]], [min(ROLL_DECEL[1], 2 * L / T ** 2 - 1e-3 + 10)]))
        a = s.x[0]
    return p0 + dist_along(a)[:, None] * u


def main():
    rig = rm.Rig(f'{EXP}/rest_ch38.json')
    B = pd.read_csv(f'{EXP}/ball3d.csv'); N = len(B)
    raw = B[['x_m', 'y_m']].to_numpy(); z = B.z_m.to_numpy(); air = B.airborne.to_numpy()
    for c in range(2):
        s = pd.Series(raw[:, c]).interpolate(limit_direction='both').to_numpy(); raw[:, c] = gaussian_filter1d(s, 1.0)
    F = feet(rig)
    lab = LABELS if glob.glob(f'{LABELS}/{M}_*_possession.csv') else f'{PROJ}/Reconstruction/cache/{M}_{Q}_old_labels'
    P = pd.read_csv(glob.glob(f'{lab}/{M}_*_possession.csv')[0]); S = pd.read_csv(glob.glob(f'{lab}/{M}_*_status.csv')[0])
    P = P[(P.start_frame >= F0) & (P.end_frame < F0 + N) & P.owner_player.isin(rm.JERSEYS)].sort_values('start_frame').reset_index(drop=True)
    out = raw.copy(); zo = np.where(air, z, R_BALL); src = np.zeros(N, int)       # 0 track, 1 dribble, 2 pass
    # possession: ball at the owner's foot
    for _, r in P.iterrows():
        a, b = int(r.start_frame) - F0, int(r.end_frame) - F0
        for i in range(a, b + 1):
            toe = toe_near(F, r.owner_player, i, raw[i]); v = F[r.owner_player][1][i]
            ahead = v / (np.linalg.norm(v) + 1e-6) * BALL_AHEAD * min(1.0, np.linalg.norm(v) / 1.5)
            out[i] = (1 - TRACK_W) * (toe + ahead) + TRACK_W * raw[i]; zo[i] = R_BALL; src[i] = 1
    # free flights between consecutive possessions: kicker's toe -> receiver's toe
    for k in range(len(P) - 1):
        r, n = P.iloc[k], P.iloc[k + 1]
        a, b = int(r.end_frame) - F0, int(n.start_frame) - F0
        if b - a < 2 or b - a > 120: continue
        if ((S.start_frame <= n.start_frame) & (S.end_frame >= r.end_frame)).any(): continue       # dead ball
        p0 = toe_near(F, r.owner_player, a, raw[a]); p1 = toe_near(F, n.owner_player, b, raw[b])
        seg = slice(a, b + 1); t = np.linspace(0, 1, b - a + 1)[:, None]
        if air[seg].any():                                     # aerial: keep the fitted flight, bend the ends onto the toes
            path = raw[seg] + (1 - t) * (p0 - raw[a]) + t * (p1 - raw[b])
        else:
            path = fit_roll(raw[seg], p0, p1)
        out[seg] = path; src[seg] = 2
        if not air[seg].any(): zo[seg] = R_BALL
    # cross-fade the mode switches: weight of the modelled position ramps in/out over BLEND frames
    wgt = np.zeros(N)
    for a_, b_ in zip(*[np.where(np.diff(np.r_[0, (src > 0).astype(int), 0]) == v)[0] for v in (1, -1)]):
        L = b_ - a_; ramp = np.minimum(np.minimum(np.arange(L) + 1, L - np.arange(L)) / BLEND, 1.0)
        wgt[a_:b_] = ramp
    out = raw + wgt[:, None] * (out - raw)
    for c in range(2): out[:, c] = gaussian_filter1d(out[:, c], 0.8)
    for _ in range(50):                                         # spread any superhuman jump over its neighbours
        step = np.linalg.norm(np.diff(out, axis=0), axis=1) * FPS
        bad = np.where(step > MAX_BALL)[0]
        if not len(bad): break
        for i in bad:
            lo, hi = max(0, i - 3), min(N - 1, i + 4)
            out[lo:hi + 1] = np.linspace(out[lo], out[hi], hi - lo + 1)
    # spin: roll without slipping on the ground; keep (decaying) spin in the air
    q = R.identity(); rots = []; w_air = np.zeros(3)
    vel = np.gradient(out, axis=0) * FPS
    for i in range(N):
        v = np.r_[vel[i], 0.0]
        if zo[i] <= R_BALL + 0.02:
            w = np.cross([0, 0, 1.0], v) / R_BALL; w_air = w
        else:
            w_air = w_air * 0.995; w = w_air
        q = R.from_rotvec(w / FPS) * q; rots.append(q.as_quat())
    rots = np.array(rots)
    df = pd.DataFrame(dict(frame=B.frame, x_m=out[:, 0], y_m=out[:, 1], z_m=zo, source=src,
                           qx=rots[:, 0], qy=rots[:, 1], qz=rots[:, 2], qw=rots[:, 3]))
    df.to_csv(f'{EXP}/ball_hybrid.csv', index=False, float_format='%.5f')
    # UE: cm, Y flipped; rotation as a UE rotator (court -> UE is a mirror in y: flip the quaternion accordingly)
    ue = {}
    eul = R.from_quat(np.c_[-rots[:, 0], rots[:, 1], -rots[:, 2], rots[:, 3]]).as_euler('xyz', degrees=True)
    eul = np.degrees(np.unwrap(np.radians(eul), axis=0))                       # no wrap jumps between keys
    for i, fr in enumerate(B.frame):
        ue[str(int(fr) - F0)] = [out[i, 0] * 100, -out[i, 1] * 100, zo[i] * 100, *eul[i].round(2).tolist()]
    json.dump(ue, open(f'{EXP}/ball_full_ue_hybrid.json', 'w'))
    step = np.linalg.norm(np.diff(out, axis=0), axis=1) * FPS
    print(f'frames {N}: dribble {np.mean(src == 1):.0%}, pass flights {np.mean(src == 2):.0%}, tracked {np.mean(src == 0):.0%} | '
          f'speed p99 {np.percentile(step, 99):.1f} m/s, max {step.max():.1f}')


if __name__ == '__main__':
    main()
