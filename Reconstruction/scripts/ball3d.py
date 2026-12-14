"""3D ball from the C03 ball tracker (image xy, corrected v2.1) + touch labels + fisheye calibration.

Between consecutive touches (C03 touch_start / touch_end / single_touch) the ball moves freely. Each
segment is explained either as
  ground  : ball centre on the plane z = R_BALL (each detection lifted through the calibration), or
  flight  : ballistic p(t) = p0 + v0 t - g/2 t^2 z  (6 unknowns, fitted to the image track),
and the flight model wins only if it reprojects clearly better and actually leaves the ground.
Writes Reconstruction/export/<M>_<Q>/ball3d.csv: frame, x_m, y_m, z_m, airborne, conf, segment.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import os, sys, json, argparse, numpy as np, pandas as pd, cv2
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

PROJ = PROJECT_ROOT
sys.path.insert(0, f'{PROJ}/M5')
import head_direction as hd

G, R_BALL, FPS = 9.81, 0.11, 30.0
MAX_FLIGHT_S = 2.5         # longer free segments are rolling / dribbling
MIN_GAIN_PX = 3.0          # flight must beat ground by this much median reprojection error
MIN_APEX = 0.35            # m above rolling height to call it airborne
MAX_APEX = 6.0             # m, roof


def load(M, f0, f1):
    b = np.load(f'{PROJ}/Reconstruction/cache/c03/vendor_ball_v21.npz')
    L = np.load(f'{PROJ}/Reconstruction/cache/c03/vendor_labels_poss.npz')
    fr, xy, cf = b[f'frame/{M}'], b[f'xy/{M}'], b[f'conf/{M}']
    N = f1 - f0 + 1
    uv = np.full((N, 2), np.nan); conf = np.zeros(N)
    m = (fr >= f0) & (fr <= f1)
    uv[fr[m] - f0] = xy[m] * [1920, 1080]; conf[fr[m] - f0] = cf[m]
    for c in range(2):                                             # fill gaps up to 6 frames
        uv[:, c] = pd.Series(uv[:, c]).interpolate(limit=6, limit_area='inside').to_numpy()
    touches = set()
    for k in ('touch_start', 'touch_end', 'single_touch'):
        a = L[f'{k}/{M}'][f0:f1 + 1]; touches |= set(np.where(a > 0)[0])
    return uv, conf, sorted(touches)


def project(C, P):
    K, D, R, t = C
    return cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t, K, D)[0][:, 0]


def fit_flight(C, uv, w, ground):
    n = len(uv); tt = np.arange(n) / FPS
    v_xy = (ground[-1] - ground[0]) / max(tt[-1], 1e-3)
    best = None
    for vz0 in (0.5, 3.0, 6.0, 9.0):                               # several launch angles
        p0 = np.r_[ground[0], R_BALL, v_xy, vz0]
        def res(p):
            P = np.c_[p[0] + p[3] * tt, p[1] + p[4] * tt, p[2] + p[5] * tt - 0.5 * G * tt ** 2]
            r = (project(C, P) - uv) * w[:, None]
            below = np.minimum(P[:, 2] - R_BALL, 0) * 400            # stay above the ground
            above = np.maximum(P[:, 2] - MAX_APEX, 0) * 400          # under the roof
            return np.r_[r.ravel(), below, above]
        lo = [-16, -9, R_BALL, -30, -30, -5]; hi = [16, 9, 2.5, 30, 30, 14]    # launch inside the venue, <= 30 m/s
        p0 = np.clip(p0, np.array(lo) + 1e-3, np.array(hi) - 1e-3)
        s = least_squares(res, p0, loss='soft_l1', f_scale=6.0, max_nfev=400, bounds=(lo, hi))
        if best is None or s.cost < best.cost: best = s
    p = best.x
    P = np.c_[p[0] + p[3] * tt, p[1] + p[4] * tt, p[2] + p[5] * tt - 0.5 * G * tt ** 2]
    return P, np.median(np.linalg.norm(project(C, P) - uv, axis=1))


def fit_roll(C, uv, w, ground):
    """rolling: straight line at constant deceleration on z = R_BALL (p0, v0, decel)."""
    n = len(uv); tt = np.arange(n) / FPS
    v0 = (ground[-1] - ground[0]) / max(tt[-1], 1e-3)
    def path(p):
        d = p[2:4]; sp = np.linalg.norm(d) + 1e-9
        s_ = np.maximum(sp * tt - 0.5 * p[4] * tt ** 2, 0)          # distance along the line
        s_ = np.maximum.accumulate(s_)
        return np.c_[p[0] + d[0] / sp * s_, p[1] + d[1] / sp * s_, np.full(n, R_BALL)]
    def res(p):
        return np.r_[((project(C, path(p)) - uv) * w[:, None]).ravel(), [max(p[4] - 4.0, 0) * 50, max(-p[4], 0) * 50]]
    s = least_squares(res, np.r_[ground[0], v0, 0.5], loss='soft_l1', f_scale=6.0, max_nfev=300)
    P = path(s.x)
    return P, np.median(np.linalg.norm(project(C, P) - uv, axis=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--match', default='664481WE'); ap.add_argument('--quarter', default='Q01')
    ap.add_argument('--f0', type=int, default=11220); ap.add_argument('--f1', type=int, default=33449)
    a = ap.parse_args(); M = a.match
    C = hd.calib(M)
    uv, conf, touches = load(M, a.f0, a.f1)
    N = len(uv)
    ok = ~np.isnan(uv[:, 0])
    ground = np.full((N, 2), np.nan); ground[ok] = hd.lift(C, uv[ok], R_BALL)
    for c in range(2):                                             # light smoothing of the rolling path
        g = ground[:, c]; m = ~np.isnan(g); g[m] = gaussian_filter1d(g[m], 1.0); ground[:, c] = g
    out = np.c_[ground, np.full(N, R_BALL)]; air = np.zeros(N, bool); seg = np.full(N, -1)
    bounds = [0] + [t for t in touches if 0 < t < N - 1] + [N - 1]
    n_air = 0
    for si, (s0, s1) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg[s0:s1 + 1] = si
        idx = np.arange(s0, s1 + 1); good = idx[ok[idx]]
        if len(good) < 6 or (s1 - s0) / FPS > MAX_FLIGHT_S: continue
        uvs = uv[good]; w = np.clip(conf[good], 0.2, 1.0)
        _, e_ground = fit_roll(C, uvs, w, ground[good])             # physically rolling, not per-frame lifted
        P, e_fly = fit_flight(C, uvs, w, ground[good])
        if e_fly + MIN_GAIN_PX < e_ground and P[:, 2].max() > R_BALL + MIN_APEX:
            out[good] = P; air[good] = True; n_air += 1
            miss = idx[~ok[idx]]                                   # fill undetected frames of the flight
            for c in range(3): out[miss, c] = np.interp(miss, good, P[:, c])
            air[miss] = True
    df = pd.DataFrame(dict(frame=np.arange(a.f0, a.f1 + 1), x_m=out[:, 0], y_m=out[:, 1], z_m=out[:, 2],
                           airborne=air, conf=conf, segment=seg))
    od = f'{PROJ}/Reconstruction/export/{M}_{a.quarter}'; df.to_csv(f'{od}/ball3d.csv', index=False, float_format='%.4f')
    z = df.z_m[df.airborne]
    print(f'{M} {a.quarter}: {len(bounds) - 1} free segments, {n_air} airborne | airborne {df.airborne.mean():.1%} of frames '
          f'| apex p50 {z.max() if len(z) == 0 else df[df.airborne].groupby("segment").z_m.max().median():.2f} m, '
          f'max {z.max() if len(z) else 0:.2f} m | detections {ok.mean():.1%}')


if __name__ == '__main__':
    main()
