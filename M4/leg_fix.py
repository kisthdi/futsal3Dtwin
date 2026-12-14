"""Running legs where the pose estimate froze them (players gliding with locked knees).

GVHMR sometimes returns near-static legs for a player who is clearly running (occlusion, blur at the far
touchline): the pelvis travels at 3-4 m/s while the knees swing only ~10 deg (a real stride here: median ~38 deg).
Detection: a 0.5 s window with pelvis speed > RUN_SPEED and knee range (max of both knees) < STUCK_KNEE.
Fix (motion matching, lower body only): the leg joints (hips, knees, ankles, feet: SMPL local rotations) in the
stuck stretch are replaced by a well-tracked running stretch from the same quarter (any player), chosen by speed,
time-warped so the stride rate follows the player's speed, started at the library pose closest to the pose
entering the stretch, and cross-faded in / out over BLEND frames. Pelvis position, facing and upper body stay
as tracked.
"""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

FPS = 30.0
LEG = [1, 2, 4, 5, 7, 8, 10, 11]      # SMPL: L/R hip, knee, ankle, foot
KNEES = (4, 5)
WIN = 15                              # frames (0.5 s)
RUN_SPEED, STUCK_KNEE, GOOD_KNEE = 2.0, 15.0, 30.0
BLEND = 6
_LIB = {}


def _knee_deg(q):                     # q (N, 24, 4) wxyz -> (N, 2) knee flexion magnitude, deg
    return np.stack([np.degrees(R.from_quat(q[:, k][:, [1, 2, 3, 0]]).magnitude()) for k in KNEES], 1)


def _speed(P):                        # P (N, 2) metres
    return np.linalg.norm(np.gradient(gaussian_filter1d(P, 3, axis=0), axis=0), axis=1) * FPS


def _range(x, w=WIN):                 # rolling max-min, centred
    s = pd.Series(x); return (s.rolling(w, center=True, min_periods=1).max() - s.rolling(w, center=True, min_periods=1).min()).to_numpy()


def _runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def stuck_mask(q, P, present):
    k = _knee_deg(q); kr = np.maximum(_range(k[:, 0]), _range(k[:, 1]))
    return (_speed(P) > RUN_SPEED) & (kr < STUCK_KNEE) & present


def library(key, loader):
    """well-tracked running stretches of every player: list of (leg quats (L, 8, 4) wxyz, speed (L,))."""
    if key in _LIB: return _LIB[key]
    lib = []
    for q, P, pres in loader():
        k = _knee_deg(q); kr = np.minimum(_range(k[:, 0], 21), _range(k[:, 1], 21))
        sp = _speed(P)
        ok = (sp > RUN_SPEED) & (kr > GOOD_KNEE) & pres
        for a, b in _runs(ok):
            if b - a >= 30: lib.append((q[a:b][:, LEG].copy(), sp[a:b].copy()))
    _LIB[key] = lib
    print(f'  leg library: {len(lib)} running stretches, {sum(len(s) for _, s in lib)} frames', flush=True)
    return lib


def _sample(clip, t):                 # clip (L, 8, 4) wxyz, t fractional frame times -> (len(t), 8, 4)
    L = len(clip); t = np.clip(t, 0, L - 1); out = np.empty((len(t), clip.shape[1], 4))
    for j in range(clip.shape[1]):
        s = Slerp(np.arange(L), R.from_quat(clip[:, j][:, [1, 2, 3, 0]]))
        out[:, j] = s(t).as_quat()[:, [3, 0, 1, 2]]
    return out


def _blend(a, b, w):                  # per-frame slerp between (N, J, 4) wxyz arrays, weight w (N,)
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        qa, qb = a[:, j][:, [1, 2, 3, 0]], b[:, j][:, [1, 2, 3, 0]]
        qb = qb * np.sign((qa * qb).sum(1, keepdims=True) + 1e-12)
        rel = (R.from_quat(qa).inv() * R.from_quat(qb)).as_rotvec() * w[:, None]
        out[:, j] = (R.from_quat(qa) * R.from_rotvec(rel)).as_quat()[:, [3, 0, 1, 2]]
    return out


def fix_legs(q, P, present, lib):
    """q (N, 24, 4) wxyz, P (N, 2) cleaned pelvis metres -> q with running legs in stuck stretches, n frames fixed."""
    if not lib: return q, 0
    m = stuck_mask(q, P, present); sp = _speed(P); q = q.copy(); n = 0
    for a, b in _runs(m):
        a, b = max(0, a - WIN // 2), min(len(q), b + WIN // 2)
        a0, b0 = max(0, a - BLEND), min(len(q), b + BLEND)                   # stretch incl. the cross-fades
        seg_sp = sp[a0:b0]; need = seg_sp.sum() + 1                          # distance to cover, in "speed-frames"
        best = None
        for clip, csp in lib:
            ratio = seg_sp / max(np.median(csp), 0.5)                         # stride-rate time warp
            span = ratio.sum()
            if span >= len(clip) - 1: continue
            # start at the library pose closest to the pose entering the stretch (legs)
            d = np.array([np.abs((clip[s, :, None] * q[a0, LEG][:, None]).sum(-1)).mean() for s in range(0, int(len(clip) - 1 - span))])
            if not len(d): continue
            s0 = int(np.argmax(d)); score = abs(np.median(csp) - np.median(seg_sp)) - d[s0]
            if best is None or score < best[0]: best = (score, clip, s0, ratio)
        if best is None: continue
        _, clip, s0, ratio = best
        t = s0 + np.r_[0, np.cumsum(ratio[:-1])]
        legs = _sample(clip, t)
        L = b0 - a0; w = np.ones(L)
        ramp = np.linspace(0, 1, BLEND + 2)[1:-1]
        w[:min(BLEND, L)] = ramp[:min(BLEND, L)]; w[-min(BLEND, L):] = np.minimum(w[-min(BLEND, L):], ramp[::-1][-min(BLEND, L):])
        q[a0:b0, LEG] = _blend(q[a0:b0, LEG], legs, w); n += b - a
    return q, n
