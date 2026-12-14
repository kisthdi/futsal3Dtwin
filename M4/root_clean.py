"""Make the root motion humanly plausible before refinement (M4/refine_motion.py).

Positions (tracked pelvis, metres): tracking gaps and impossible samples are removed and re-bridged.
  - missing frames (CSV 'present' = 0) are gaps, not held positions (holding made players freeze, then snap)
  - spikes: a sample more than SPIKE_M from the median of its neighbours
  - teleports: a step faster than MAX_SPEED; the frames around it are treated as a gap
  - gaps are bridged with cubic Hermite curves matching position and velocity on both sides
Pose over gaps: joint rotations are slerped between the last and the next observed pose (not held).
Facing (yaw, degrees): MHR yaw is sampled every 5 frames and can swap front / back, which reads as a spin.
  - two states per frame (yaw, yaw + 180); a Viterbi pass picks the sequence that turns least, with a
    prior toward the running direction when the player moves faster than RUN_SPEED
  - the result is unwrapped (always the short way), its turn rate capped at MAX_TURN, then smoothed
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation as R, Slerp

FPS = 30.0
MAX_SPEED = 9.0          # m/s, faster steps are tracking errors
SPIKE_M = 0.6            # m from the local median
MAX_TURN = 450.0         # deg/s
RUN_SPEED = 3.0          # m/s: above this, facing leans toward the running direction
RUN_PRIOR = 25.0         # Viterbi cost (deg-equivalent) for facing > 100 deg away from the run
BALL_PRIOR = 15.0        # when slow: cost for facing > 120 deg away from the ball (players keep it in view)
BRIDGE_SPEED = 7.5       # m/s: a gap is widened until its bridge needs no more than this


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def clean_position(pel, present):
    """pel (N, 2) metres, present (N,) bool -> cleaned (N, 2), bad mask."""
    P = pel.astype(float).copy(); bad = ~present.copy()
    med = np.c_[median_filter(P[:, 0], 9, mode='nearest'), median_filter(P[:, 1], 9, mode='nearest')]
    bad |= np.linalg.norm(P - med, axis=1) > SPIKE_M
    step = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)] * FPS
    for i in np.where(step > MAX_SPEED)[0]: bad[max(0, i - 3):i + 3] = True
    good = np.where(~bad)[0]
    if len(good) < 2: return P, bad
    V = np.zeros_like(P)
    for c in range(2): V[:, c] = np.gradient(gaussian_filter1d(np.interp(np.arange(len(P)), good, P[good, c]), 2)) * FPS
    runs = []
    for a, b in _runs(bad):                                     # widen gaps whose bridge would be superhuman
        for _ in range(15):
            if a - 1 < 0 or b >= len(P): break
            if np.linalg.norm(P[b] - P[a - 1]) / ((b - a + 1) / FPS) <= BRIDGE_SPEED: break
            a, b = max(0, a - 3), min(len(P) - 1, b + 3)
        runs.append((a, b)); bad[a:b] = True
    for a, b in runs:
        i0, i1 = a - 1, b                                       # last good before, first good after
        if i0 < 0 or i1 >= len(P):                              # gap at an end: hold the nearest good sample
            P[a:b] = P[i1] if i0 < 0 else P[i0]; continue
        T = (i1 - i0) / FPS; t = (np.arange(a, b) - i0) / (i1 - i0)
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        v0 = np.clip(V[i0], -MAX_SPEED, MAX_SPEED); v1 = np.clip(V[i1], -MAX_SPEED, MAX_SPEED)
        P[a:b] = h00[:, None] * P[i0] + h10[:, None] * T * v0 + h01[:, None] * P[i1] + h11[:, None] * T * v1
    return P, bad


def bridge_pose(q, present):
    """q (N, J, 4) wxyz, holds over gaps -> slerp between the observed poses on both sides."""
    q = q.copy(); N, J, _ = q.shape
    for a, b in _runs(~present):
        i0, i1 = a - 1, b
        if i0 < 0 or i1 >= N: continue
        t = (np.arange(a, b) - i0) / (i1 - i0)
        for j in range(J):
            rots = R.from_quat(np.stack([q[i0, j], q[i1, j]])[:, [1, 2, 3, 0]])
            q[a:b, j] = Slerp([0, 1], rots)(t).as_quat()[:, [3, 0, 1, 2]]
    return q


def clean_yaw(yaw, pel, ball=None):
    """yaw (N,) deg (0 = +x court), pel (N, 2) cleaned positions, ball (N, 2) or None -> facing (deg, unwrapped)."""
    N = len(yaw); y = -np.radians(yaw)                         # root_yaw is mirrored w.r.t. court angles (atan2(dy, dx))
    vel = np.gradient(gaussian_filter1d(pel, 3, axis=0), axis=0) * FPS
    spd = np.linalg.norm(vel, axis=1); run = np.arctan2(vel[:, 1], vel[:, 0])
    cand = np.stack([y, y + np.pi], 1)                         # state 0: as measured, 1: flipped
    def ang(a, b): return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    unary = np.zeros((N, 2)); unary[:, 1] += np.radians(8)     # small bias to trust the measurement
    m = spd > RUN_SPEED
    for s in (0, 1): unary[m, s] += np.where(ang(cand[m, s], run[m]) > np.radians(100), np.radians(RUN_PRIOR), 0)
    if ball is not None:
        toball = np.arctan2(ball[:, 1] - pel[:, 1], ball[:, 0] - pel[:, 0]); mb = (~m) & ~np.isnan(toball)
        for s in (0, 1): unary[mb, s] += np.where(ang(cand[mb, s], toball[mb]) > np.radians(120), np.radians(BALL_PRIOR), 0)
    cost = unary[0].copy(); back = np.zeros((N, 2), int)
    for t in range(1, N):
        trans = ang(cand[t][None, :], cand[t - 1][:, None])     # (prev state, state)
        tot = cost[:, None] + trans
        back[t] = np.argmin(tot, 0); cost = tot[back[t], [0, 1]] + unary[t]
    s = np.zeros(N, int); s[-1] = int(np.argmin(cost))
    for t in range(N - 1, 0, -1): s[t - 1] = back[t, s[t]]
    tgt = cand[np.arange(N), s]
    c, sn = gaussian_filter1d(np.cos(tgt), 3), gaussian_filter1d(np.sin(tgt), 3)   # smooth as a vector (no unwrap issues)
    tgt = np.arctan2(sn, c)
    lim = np.radians(MAX_TURN) / FPS
    def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
    f = np.zeros(N); f[0] = tgt[0]
    for t in range(1, N): f[t] = f[t - 1] + np.clip(wrap(tgt[t] - f[t - 1]), -lim, lim)       # chase the target the short way
    b = f.copy()
    for t in range(N - 2, -1, -1): b[t] = b[t + 1] + np.clip(wrap(f[t] - b[t + 1]), -lim, lim)  # and symmetrically backwards
    return -np.degrees(gaussian_filter1d(b, 1.5)), s
