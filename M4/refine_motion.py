"""Offline Ch38 retarget + stage-1 motion refinement.

Reproduces the UE bake (ue_clip_pipeline.py) in numpy:
  C_ue = M C_smpl M^T, comp = Yaw @ C_ue @ restT, local = parent^T comp,
  hips height = feet grounding.
Then (optional) refinements:
  1. temporal smoothing of joint rotations and root trajectory
  2. foot-contact detection (near ground + nearly still, hysteresis-cleaned)
  3. foot locking with two-bone leg IK (planted ankle held at the segment's
     median position, blended in/out); foot keeps its world orientation
  4. smoothed pelvis height
Writes per-player binary keys for the UE writer (ue_write_refined.py) and
prints before/after motion-quality metrics.

usage: python3 M4/refine_motion.py [--range _full|_clip] [--raw] [--jerseys B1,R1]
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import argparse, json, os, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

PROJ = PROJECT_ROOT
EXP = f"{PROJ}/Reconstruction/export/{os.environ.get('MATCH', '664481WE')}_{os.environ.get('QUARTER', 'Q01')}"   # env QUARTER selects the quarter
JERSEYS = ['B1', 'B2', 'B3', 'B4', 'B5', 'R1', 'R2', 'R3', 'R4', 'R5']

# refinement parameters
SIG_ROT = 1.5          # frames, rotation smoothing
SIG_ROOT = 2.0         # frames, root xy smoothing
SIG_HIPZ = 3.0         # frames, pelvis height smoothing
SIG_YAW = 4.0          # frames, extra facing-yaw smoothing (body turns slower than the face)
SIG_LEG = 1.0          # frames, post-IK leg rotation smoothing
CONTACT_H = 3.0        # cm above the foot's rest height
CONTACT_V = 4.0        # cm/frame (~1.2 m/s) horizontal ankle speed
MIN_CONTACT = 3        # frames
MAX_GAP = 2            # frames, contact gaps to fill
BLEND = 3              # frames, IK blend in/out
MAX_PULL = 10.0        # cm, most the lock may pull a foot from where the pose puts it (beyond: foot slips, no splits)
MAX_REACH = 0.985      # IK never straightens the leg beyond this (keeps ~20 deg knee bend; foot slips instead)
# Skin-friendly pass: Ch38's linear-blend skin dents at the shoulder/neck when the clavicle, upper
# arm twist or neck carry SMPL's full rotation. Keep this fraction of each and hand the rest to the
# child (whose world rotation is kept), so limb and head directions do not change.
SHOULDER_KEEP = float(os.environ.get('SHOULDER_KEEP', 0.3))    # clavicle deviation kept (SMPL drops it ~15-20 deg whenever arms hang)
SHOULDER_RAISE = float(os.environ.get('SHOULDER_RAISE', 0.0))  # deg, lift the clavicle against the T-pose skin's deltoid sag
REST_FIX = os.environ.get('REST_FIX', '1') != '0'
CLEAN_ROOT = os.environ.get('CLEAN_ROOT', '1') != '0'   # M4/root_clean.py
FIX_LEGS = os.environ.get('FIX_LEGS', '1') != '0'       # M4/leg_fix.py
REST_FIX_BONES = ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'RightShoulder')
ARM_TWIST_KEEP = 0.3   # upper-arm twist about its own axis (the forearm absorbs the rest)
NECK_KEEP = float(os.environ.get('NECK_KEEP', 0.5))     # neck deviation (the head takes the rest)
SPINE_KEEP = float(os.environ.get('SPINE_KEEP', 1.0))   # upper-spine (Spine1, Spine2) deviation; the top-down camera makes
                                                        # HMR2/GVHMR curl the thorax ~35 deg, sinking the head between the shoulders


def rot_about(axis, ang):
    return R.from_rotvec(np.asarray(axis)[None, :] * ang[:, None]).as_matrix()


def smooth_quats(q, sigma):
    """q: (N, J, 4) wxyz -> hemisphere-continuous Gaussian smoothing."""
    q = q.copy()
    d = np.sum(q[1:] * q[:-1], axis=-1)                    # (N-1, J)
    flip = np.concatenate([np.ones((1, q.shape[1])), np.cumprod(np.where(d < 0, -1.0, 1.0), axis=0)])
    q *= flip[..., None]
    q = gaussian_filter1d(q, sigma, axis=0, mode='nearest')
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def clean_mask(m, min_len, max_gap):
    m = m.copy(); n = len(m)
    # fill short gaps
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]: j += 1
            if 0 < i and j < n and (j - i) <= max_gap: m[i:j] = True
            i = j
        else: i += 1
    # drop short contacts
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]: j += 1
            if (j - i) < min_len: m[i:j] = False
            i = j
        else: i += 1
    return m


def segments(m):
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]: j += 1
            out.append((i, j)); i = j
        else: i += 1
    return out


class Rig:
    def __init__(self, path):
        d = json.load(open(path))
        self.M = np.array(d['M']); self.root_m = np.array(d['root_m'])
        self.up = np.array(d['up']); self.fwd = np.array(d['fwd'])
        self.bones = [b['name'] for b in d['bones']]
        self.smpl = [b['smpl'] for b in d['bones']]
        self.parent = [b['parent'] for b in d['bones']]
        self.idx = {b: i for i, b in enumerate(self.bones)}
        self.restT = np.array([b['restT'] for b in d['bones']])      # (B,3,3)
        self.local_t = np.array([b['local_t'] for b in d['bones']])  # (B,3)
        self.pos = np.array([b['pos'] for b in d['bones']])          # rest component positions
        if REST_FIX: self.fix_rest()

    def fix_rest(self):
        """restT only aligned bone directions to the SMPL T-pose, which leaves Ch38's torso curled
        (upper spine 32 deg, neck->head 22 deg, clavicle 36 deg off its rest). Rotate each listed bone's
        rest frame so a zero SMPL pose gives Ch38's own rest structure (Kabsch over the child offsets)."""
        rest = self.pos - self.pos[self.idx['Hips']]
        for n in REST_FIX_BONES:
            b = self.idx[n]
            kids = [c for c, p in enumerate(self.parent) if p == n]
            src = np.array([self.restT[b] @ self.local_t[k] for k in kids])
            dst = np.array([rest[k] - rest[b] for k in kids])
            if len(kids) == 1:
                A = align(src, dst)[0]
            else:
                U, _, Vt = np.linalg.svd(dst.T @ src)
                A = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            self.restT[b] = A @ self.restT[b]


def load_csv(j, rng, _no_legfix=False):
    df = pd.read_csv(f'{EXP}/pose_bones{rng}/{j}.csv')
    pres = df['present'].to_numpy().astype(bool)
    q = np.stack([df[[f'j{k:02d}_q{c}' for c in 'wxyz']].to_numpy() for k in range(24)], axis=1)
    pel = df[['pelvis_x', 'pelvis_y', 'pelvis_z']].to_numpy().astype(float)
    yaw = df['root_yaw'].to_numpy().astype(float)
    # hold the nearest valid frame across gaps (same as the UE bake)
    idx = np.where(pres)[0]
    src = np.clip(np.searchsorted(idx, np.arange(len(df)), side='right') - 1, 0, len(idx) - 1)
    src = idx[src]
    q, pel, yaw = q[src], pel[src], yaw[src]
    if CLEAN_ROOT:     # humanly plausible root: bridge gaps, drop teleports, fix facing flips / spins
        import root_clean as rc
        q = rc.bridge_pose(q, pres)
        P, _ = rc.clean_position(pel[:, :2], pres); pel = pel.copy(); pel[:, :2] = P
        ball = None
        bf = f'{EXP}/ball3d.csv'
        if os.path.exists(bf):
            b = pd.read_csv(bf).set_index('frame')[['x_m', 'y_m']].reindex(df['frame'].to_numpy())
            ball = b.to_numpy()
        yaw, _ = rc.clean_yaw(yaw, P, ball)
        if FIX_LEGS and not _no_legfix:      # running legs where the pose estimate froze them (M4/leg_fix.py)
            import leg_fix as lf
            def loader():
                for jj in JERSEYS:
                    _, pr, qq, pp, _ = load_csv(jj, rng, _no_legfix=True); yield qq, pp[:, :2], pr
            q, n = lf.fix_legs(q, P, pres, lf.library(rng, loader))
            if n: print(f'  {j}: running legs restored on {n} frames', flush=True)
    return df['frame'].to_numpy(), pres, q, pel, yaw


def comp_rotations(rig, q, yaw):
    """-> comp (N,B,3,3) exactly as the UE bake."""
    N = len(q)
    C = R.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(N, 24, 3, 3)
    Cue = rig.M[None, None] @ C @ rig.M.T[None, None]
    th = np.radians(yaw)
    tgt = np.stack([np.cos(th), np.sin(th), np.zeros(N)], 1)
    tgt -= np.outer(tgt @ rig.up, rig.up); tgt /= np.linalg.norm(tgt, axis=1, keepdims=True)
    a = np.arctan2(np.cross(rig.fwd[None], tgt) @ rig.up, tgt @ rig.fwd)
    Y = rot_about(rig.up, a)
    comp = np.stack([Y @ Cue[:, k] @ rig.restT[b] for b, k in enumerate(rig.smpl)], axis=1)
    return comp


def fk(rig, comp):
    """relative-to-hips component positions (N,B,3)."""
    N = comp.shape[0]; wp = np.zeros((N, len(rig.bones), 3))
    for b, p in enumerate(rig.parent):
        if p is None: continue
        pi = rig.idx[p]
        wp[:, b] = wp[:, pi] + np.einsum('nij,j->ni', comp[:, pi], rig.local_t[b])
    return wp


def ground_height(rig, wp):
    feet = [rig.idx[n] for n in ('LeftFoot', 'RightFoot', 'LeftToeBase', 'RightToeBase')]
    return min(rig.pos[f][2] for f in feet) - np.min(wp[:, feet, 2], axis=1)


def align(a, b):
    """batched minimal rotations taking a -> b (N,3)."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
    v = np.cross(a, b); s = np.linalg.norm(v, axis=1); c = np.sum(a * b, axis=1)
    ang = np.arctan2(s, c)
    axis = np.where(s[:, None] > 1e-9, v / np.maximum(s, 1e-12)[:, None], np.array([1.0, 0, 0]))
    return R.from_rotvec(axis * ang[:, None]).as_matrix()


def two_bone_ik(H, K, A, T):
    """Move ankle A to target T keeping thigh/calf lengths and the knee's bend plane.
    Returns (R_thigh, R_calf) world-space delta rotations (N,3,3)."""
    l1 = np.linalg.norm(K - H, axis=1); l2 = np.linalg.norm(A - K, axis=1)
    HT = T - H; d = np.clip(np.linalg.norm(HT, axis=1), 1e-3, (l1 + l2) * MAX_REACH)
    u = HT / np.linalg.norm(HT, axis=1, keepdims=True)
    pole = (K - H) - np.sum((K - H) * u, axis=1, keepdims=True) * u          # knee direction ⟂ HT
    pn = np.linalg.norm(pole, axis=1, keepdims=True)
    pole = np.where(pn > 1e-6, pole / np.maximum(pn, 1e-9), np.cross(u, np.array([0, 0, 1.0])))
    cosA = np.clip((l1**2 + d**2 - l2**2) / (2 * l1 * d), -1, 1)
    Kn = H + u * (l1 * cosA)[:, None] + pole * (l1 * np.sqrt(1 - cosA**2))[:, None]
    R1 = align(K - H, Kn - H)
    A1 = Kn + np.einsum('nij,nj->ni', R1, A - K)                               # calf after thigh rotation
    R2 = align(A1 - Kn, (H + u * d[:, None]) - Kn)
    return R1, R2


def metrics(rig, comp, pel, contact):
    wp = fk(rig, comp) + pel[:, None, :]
    out = {}
    for side in ('Left', 'Right'):
        a = wp[:, rig.idx[f'{side}Foot'], :2]
        v = np.linalg.norm(np.diff(a, axis=0), axis=1)
        c = contact[side][1:] & contact[side][:-1]
        out[f'skate_{side[0]}'] = float(v[c].mean()) if c.any() else 0.0
    out['hipz_jitter'] = float(np.std(np.diff(pel[:, 2], 2)))
    q = R.from_matrix(comp.reshape(-1, 3, 3)).as_quat().reshape(comp.shape[0], -1, 4)
    ang = 2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], -1)), 0, 1))     # rotation per frame
    out['rot_jitter_deg'] = float(np.degrees(np.mean(np.abs(np.diff(ang, axis=0)))))   # change in angular speed
    return out


def detect_contacts(rig, wp_world):
    contact = {}
    for side in ('Left', 'Right'):
        ai, ti = rig.idx[f'{side}Foot'], rig.idx[f'{side}ToeBase']
        h = np.minimum(wp_world[:, ai, 2] - rig.pos[ai][2], wp_world[:, ti, 2] - rig.pos[ti][2])
        v = np.r_[0.0, np.linalg.norm(np.diff(wp_world[:, ai, :2], axis=0), axis=1)]
        v = gaussian_filter1d(v, 1.0)
        contact[side] = clean_mask((h < CONTACT_H) & (v < CONTACT_V), MIN_CONTACT, MAX_GAP)
    return contact


def lock_feet(rig, comp, pel, contact):
    N = comp.shape[0]
    for side in ('Left', 'Right'):
        hi, ki, ai = rig.idx[f'{side}UpLeg'], rig.idx[f'{side}Leg'], rig.idx[f'{side}Foot']
        wpw = fk(rig, comp) + pel[:, None, :]
        A = wpw[:, ai]; T = A.copy(); w = np.zeros(N)
        for s, e in segments(contact[side]):
            lock = np.median(A[s:e, :2], axis=0)
            lo, hi_ = max(0, s - BLEND), min(N, e + BLEND)
            for t in range(lo, hi_):
                wt = 1.0 if s <= t < e else (1.0 - (s - t) / (BLEND + 1) if t < s else 1.0 - (t - e + 1) / (BLEND + 1))
                disp = np.linalg.norm(lock - A[t, :2])
                wt *= min(1.0, MAX_PULL / max(disp, 1e-6))              # soft cap on how far the lock drags the foot
                if wt > w[t]: w[t] = wt; T[t, :2] = A[t, :2] + wt * (lock - A[t, :2])
        sel = np.where(w > 0)[0]
        if len(sel) == 0: continue
        R1, R2 = two_bone_ik(wpw[sel, hi], wpw[sel, ki], A[sel], T[sel])
        foot = comp[sel, ai].copy()
        comp[sel, hi] = R1 @ comp[sel, hi]
        comp[sel, ki] = R2 @ R1 @ comp[sel, ki]
        comp[sel, ai] = foot                                # foot keeps its world orientation
    return comp


def refine(rig, q, pel_m, yaw, raw=False):
    N = len(q)
    pel = np.stack([pel_m[:, 0] * 100.0, -pel_m[:, 1] * 100.0, np.zeros(N)], 1)
    if not raw:
        q = smooth_quats(q, SIG_ROT)
        yaw = np.degrees(gaussian_filter1d(np.unwrap(np.radians(yaw)), SIG_YAW, mode='nearest'))
        pel[:, 0] = gaussian_filter1d(pel[:, 0], SIG_ROOT, mode='nearest')
        pel[:, 1] = gaussian_filter1d(pel[:, 1], SIG_ROOT, mode='nearest')
    comp = comp_rotations(rig, q, yaw)
    wp = fk(rig, comp)
    hz = ground_height(rig, wp)
    pel[:, 2] = hz if raw else gaussian_filter1d(hz, SIG_HIPZ, mode='nearest')
    contact = detect_contacts(rig, wp + pel[:, None, :])
    if raw:
        return comp, pel, contact
    comp = lock_feet(rig, comp, pel, contact)
    if SIG_LEG > 0:   # light temporal smoothing of the IK'd legs (removes wobble the IK copies from hip/knee noise)
        for n in ('LeftUpLeg', 'LeftLeg', 'LeftFoot', 'RightUpLeg', 'RightLeg', 'RightFoot'):
            b = rig.idx[n]
            qq = R.from_matrix(comp[:, b]).as_quat()[:, [3, 0, 1, 2]][:, None, :]
            comp[:, b] = R.from_quat(smooth_quats(qq, SIG_LEG)[:, 0][:, [1, 2, 3, 0]]).as_matrix()
        comp = lock_feet(rig, comp, pel, contact)          # re-lock after smoothing (tiny corrections)
    if os.environ.get("SKIN_FRIENDLY", "1") != "0":
        comp = skin_friendly(rig, comp)                    # upper body only: legs/feet untouched
    return comp, pel, contact


def _rest_local(rig, b):
    p = rig.parent[b]
    pm = rig.root_m if p is None else rig.restT[rig.idx[p]]
    return pm.T @ rig.restT[b]


def _damp_bone(rig, comp, b, keep=1.0, twist_keep=1.0):
    """Scale bone b's local deviation from rest (whole rotation by keep, twist about its own axis by
    twist_keep) and leave every other component rotation as is (children keep their world rotation)."""
    p = rig.parent[b]
    P = np.broadcast_to(rig.root_m, comp[:, b].shape) if p is None else comp[:, rig.idx[p]]
    RL = _rest_local(rig, b)
    D = R.from_matrix(np.einsum('ij,njk->nik', RL.T, np.einsum('nji,njk->nik', P, comp[:, b])))
    if twist_keep != 1.0:
        kids = [c for c, pp in enumerate(rig.parent) if pp == rig.bones[b]]
        a = rig.local_t[kids[0]] / np.linalg.norm(rig.local_t[kids[0]])
        q = D.as_quat(); q *= np.sign(q[:, 3:4] + 1e-12)
        tw = np.c_[(q[:, :3] @ a)[:, None] * a, q[:, 3]]; tw /= np.linalg.norm(tw, axis=1, keepdims=True)
        T = R.from_quat(tw)
        D = (D * T.inv()) * R.from_rotvec(T.as_rotvec() * twist_keep)       # swing * scaled twist
    if keep != 1.0:
        D = R.from_rotvec(D.as_rotvec() * keep)
    comp[:, b] = np.einsum('nij,jk,nkl->nil', P, RL, D.as_matrix())
    return comp


def skin_friendly(rig, comp):
    comp = comp.copy()
    for side in ('Left', 'Right'):
        b = rig.idx[f'{side}Shoulder']
        comp = _damp_bone(rig, comp, b, keep=SHOULDER_KEEP)
        if SHOULDER_RAISE:   # rotate the clavicle tip toward up about its root; the arm keeps its world rotation
            kid = [c for c, pp in enumerate(rig.parent) if pp == rig.bones[b]][0]
            d = np.einsum('nij,j->ni', comp[:, b], rig.local_t[kid]); d /= np.linalg.norm(d, axis=1, keepdims=True)
            n = np.cross(d, rig.up); n /= np.linalg.norm(n, axis=1, keepdims=True)
            comp[:, b] = np.einsum('nij,njk->nik', R.from_rotvec(n * np.radians(SHOULDER_RAISE)).as_matrix(), comp[:, b])
        comp = _damp_bone(rig, comp, rig.idx[f'{side}Arm'], twist_keep=ARM_TWIST_KEEP)
    if SPINE_KEEP != 1.0:     # straighten the upper back; the neck/shoulders keep their world rotation, then get damped below
        for n in ('Spine1', 'Spine2'):
            comp = _damp_bone(rig, comp, rig.idx[n], keep=SPINE_KEEP)
    comp = _damp_bone(rig, comp, rig.idx['Neck'], keep=NECK_KEEP)
    return comp


def locals_from_comp(rig, comp):
    N = comp.shape[0]; loc = np.zeros_like(comp)
    for b, p in enumerate(rig.parent):
        pm = rig.root_m[None] if p is None else comp[:, rig.idx[p]]
        loc[:, b] = np.swapaxes(pm, 1, 2) @ comp[:, b]
    qq = R.from_matrix(loc.reshape(-1, 3, 3)).as_quat().reshape(N, -1, 4)   # xyzw
    return qq[..., [3, 0, 1, 2]]                                              # wxyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--range', default='_full'); ap.add_argument('--raw', action='store_true')
    ap.add_argument('--jerseys', default=','.join(JERSEYS)); ap.add_argument('--tag', default='s1')
    a = ap.parse_args()
    rig = Rig(f'{EXP}/rest_ch38.json')
    outdir = f'{EXP}/refined{a.range}_{"raw" if a.raw else a.tag}'; os.makedirs(outdir, exist_ok=True)
    for j in a.jerseys.split(','):
        frames, pres, q, pel_m, yaw = load_csv(j, a.range)
        comp0, pel0, cont0 = refine(rig, q, pel_m, yaw, raw=True)
        m0 = metrics(rig, comp0, pel0, cont0)
        comp, pel, cont = (comp0, pel0, cont0) if a.raw else refine(rig, q, pel_m, yaw)
        m1 = metrics(rig, comp, pel, cont0)                      # measure on the same contact frames
        loc = locals_from_comp(rig, comp).astype(np.float32)
        loc.tofile(f'{outdir}/{j}_rot.bin'); pel.astype(np.float32).tofile(f'{outdir}/{j}_pelvis.bin')
        json.dump({'frames': int(len(frames)), 'first_frame': int(frames[0]), 'bones': rig.bones,
                   'local_t': rig.local_t.tolist()}, open(f'{outdir}/{j}_meta.json', 'w'))
        cf = {s: float(cont[s].mean()) for s in cont}
        print(f'{j}: contact L={cf["Left"]:.0%} R={cf["Right"]:.0%} | foot skate L {m0["skate_L"]:.2f}->{m1["skate_L"]:.2f} '
              f'R {m0["skate_R"]:.2f}->{m1["skate_R"]:.2f} cm/frame | hip-z jitter {m0["hipz_jitter"]:.2f}->{m1["hipz_jitter"]:.2f} cm '
              f'| rot jitter {m0["rot_jitter_deg"]:.2f}->{m1["rot_jitter_deg"]:.2f} deg')
    print('wrote', outdir)


if __name__ == '__main__':
    main()
