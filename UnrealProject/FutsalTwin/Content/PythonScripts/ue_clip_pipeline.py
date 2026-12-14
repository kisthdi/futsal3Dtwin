"""One-shot UE pipeline for the 6-second clip:
  1. bake /Game/SMPL/Anim/<J>_Q01_clip for all 10 jerseys
  2. respawn the 10 Meshcapade players in L_Match
  3. dump baked bone positions to /tmp/ue_verify.json for offline checking

SMPL -> UE mapping (replaces the empirical conjugate):
  * Basis change  C_ue = M C_smpl M^T,  M = [left_ue | up_ue | fwd_ue] measured
    from the Meshcapade reference pose (SMPL is +X left, +Y up, +Z forward).
  * Per-bone rest correction: SMPL deltas are relative to a T-pose; each bone's
    rest frame is first rotated so its direction matches the SMPL T-pose.
  * Yaw (MHR facing, root_yaw column) applied as a rotation about UE up.
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, csv, os, math, json, traceback

PROJ          = PROJECT_ROOT
RANGE         = os.environ.get('UE_RANGE', '_clip')          # '_clip' (6 s) or '_full' (whole quarter)
CSV_DIR       = f'{PROJ}/Reconstruction/export/664481WE_Q01/pose_bones{RANGE}'
TARGET = os.environ.get('UE_TARGET', 'ch38')
TARGETS = {
    'meshcapade': dict(skeleton='/Meshcapade/Meshes/SK_Meshcapade_glb', mesh='/Meshcapade/Meshes/SKM_meshcapade_glb',
                       suffix='', ground=False),
    'ch38':       dict(skeleton='/Game/Characters/Ch38/Ch38_nonPBR_Skeleton', mesh='/Game/Characters/Ch38/Ch38_nonPBR',
                       suffix='_ch38', ground=True),
}
CFG = TARGETS[TARGET]
SKELETON_PATH = CFG['skeleton']
OUT_DIR       = '/Game/SMPL/Anim'
ANIM_SUFFIX   = RANGE + CFG['suffix']
FPS           = 30
JERSEYS       = [j for j in os.environ.get('UE_JERSEYS', 'B1,B2,B3,B4,B5,R1,R2,R3,R4,R5').split(',') if j]
APPLY_YAW     = True
VERIFY_JERSEY = 'B1'
VERIFY_FRAMES = [int(x) for x in os.environ.get('UE_VERIFY_FRAMES', '0,60,120,180').split(',')]

SMPL_REST_J = [[-0.0017999999690800905, -0.2232999950647354, 0.028200000524520874], [0.06769999861717224, -0.31470000743865967, 0.021400000900030136], [-0.06949999928474426, -0.3138999938964844, 0.023900000378489494], [-0.00430000014603138, -0.1143999993801117, 0.001500000013038516], [0.10199999809265137, -0.6898999810218811, 0.016899999231100082], [-0.10779999941587448, -0.696399986743927, 0.014999999664723873], [0.0012000000569969416, 0.020800000056624413, 0.0026000000070780516], [0.08839999884366989, -1.0879000425338745, -0.026799999177455902], [-0.09200000017881393, -1.0947999954223633, -0.027300000190734863], [0.0026000000070780516, 0.07370000332593918, 0.02800000086426735], [0.11479999870061874, -1.1437000036239624, 0.0925000011920929], [-0.11739999800920486, -1.1430000066757202, 0.09610000252723694], [-0.00019999999494757503, 0.28760001063346863, -0.014800000004470348], [0.08150000125169754, 0.19550000131130219, -0.006000000052154064], [-0.07909999787807465, 0.19259999692440033, -0.010599999688565731], [0.004999999888241291, 0.35260000824928284, 0.0364999994635582], [0.17239999771118164, 0.22599999606609344, -0.01489999983459711], [-0.17520000040531158, 0.22509999573230743, -0.019700000062584877], [0.4320000112056732, 0.21320000290870667, -0.042399998754262924], [-0.42890000343322754, 0.2117999941110611, -0.041099999099969864], [0.6812999844551086, 0.22220000624656677, -0.04349999874830246], [-0.6841999888420105, 0.21960000693798065, -0.04670000076293945], [0.7652999758720398, 0.21400000154972076, -0.05849999934434891], [-0.7688000202178955, 0.2134000062942505, -0.05700000002980232]]

SMPL_NAMES = ['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2',
    'left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar',
    'right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow',
    'left_wrist','right_wrist','left_hand','right_hand']
SMPL_PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
SMPL_CHILD   = {0:3,1:4,2:5,3:6,4:7,5:8,6:9,7:10,8:11,9:12,12:15,13:16,14:17,
                16:18,17:19,18:20,19:21,20:22,21:23}
BONE_MAPS = {
  'meshcapade': {'pelvis':'pelvis','left_hip':'thigh_l','right_hip':'thigh_r','spine1':'spine_01',
    'left_knee':'calf_l','right_knee':'calf_r','spine2':'spine_02','left_ankle':'foot_l',
    'right_ankle':'foot_r','spine3':'spine_03','left_foot':'ball_l','right_foot':'ball_r',
    'neck':'neck_01','left_collar':'clavicle_l','right_collar':'clavicle_r','head':'head',
    'left_shoulder':'upperarm_l','right_shoulder':'upperarm_r','left_elbow':'lowerarm_l',
    'right_elbow':'lowerarm_r','left_wrist':'hand_l','right_wrist':'hand_r'},
  'ch38': {'pelvis':'Hips','left_hip':'LeftUpLeg','right_hip':'RightUpLeg','spine1':'Spine',
    'left_knee':'LeftLeg','right_knee':'RightLeg','spine2':'Spine1','left_ankle':'LeftFoot',
    'right_ankle':'RightFoot','spine3':'Spine2','left_foot':'LeftToeBase','right_foot':'RightToeBase',
    'neck':'Neck','left_collar':'LeftShoulder','right_collar':'RightShoulder','head':'Head',
    'left_shoulder':'LeftArm','right_shoulder':'RightArm','left_elbow':'LeftForeArm',
    'right_elbow':'RightForeArm','left_wrist':'LeftHand','right_wrist':'RightHand'},
}
BONE = BONE_MAPS[TARGET]

# ---------- tiny linear algebra (column vectors, Hamilton quats w,x,y,z) ----------
def v_sub(a,b): return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]
def v_dot(a,b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def v_cross(a,b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def v_norm(a):
    n = math.sqrt(v_dot(a,a)); return [a[0]/n,a[1]/n,a[2]/n] if n > 1e-9 else [0,0,0]
def v_scale(a,s): return [a[0]*s,a[1]*s,a[2]*s]
def m_mul(A,B): return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def m_T(A): return [[A[j][i] for j in range(3)] for i in range(3)]
def m_vec(A,v): return [v_dot(A[i],v) for i in range(3)]
def m_cols(c0,c1,c2): return [[c0[i],c1[i],c2[i]] for i in range(3)]
def q_to_m(q):
    w,x,y,z = q
    return [[1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
            [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]]
def m_to_q(m):
    t = m[0][0]+m[1][1]+m[2][2]
    if t > 0:
        s = math.sqrt(t+1.0)*2; return [0.25*s,(m[2][1]-m[1][2])/s,(m[0][2]-m[2][0])/s,(m[1][0]-m[0][1])/s]
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0+m[0][0]-m[1][1]-m[2][2])*2
        return [(m[2][1]-m[1][2])/s,0.25*s,(m[0][1]+m[1][0])/s,(m[0][2]+m[2][0])/s]
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0+m[1][1]-m[0][0]-m[2][2])*2
        return [(m[0][2]-m[2][0])/s,(m[0][1]+m[1][0])/s,0.25*s,(m[1][2]+m[2][1])/s]
    s = math.sqrt(1.0+m[2][2]-m[0][0]-m[1][1])*2
    return [(m[1][0]-m[0][1])/s,(m[0][2]+m[2][0])/s,(m[1][2]+m[2][1])/s,0.25*s]
def axis_angle_m(axis, ang):
    x,y,z = v_norm(axis); c,s = math.cos(ang), math.sin(ang); C = 1-c
    return [[c+x*x*C, x*y*C-z*s, x*z*C+y*s],[y*x*C+z*s, c+y*y*C, y*z*C-x*s],[z*x*C-y*s, z*y*C+x*s, c+z*z*C]]
def align_m(a, b):
    a, b = v_norm(a), v_norm(b); ax = v_cross(a, b); s = math.sqrt(v_dot(ax,ax)); c = v_dot(a,b)
    if s < 1e-8: return [[1,0,0],[0,1,0],[0,0,1]]
    return axis_angle_m(ax, math.atan2(s, c))
def uq(q):  return [q.w, q.x, q.y, q.z]
def to_uq(q): return unreal.Quat(q[1], q[2], q[3], q[0])
def uv(v):  return [v.x, v.y, v.z]

# ---------- rest pose analysis ----------
def rest_tables(skel):
    pose = skel.get_reference_pose()
    P, Rm, Tl = {}, {}, {}
    for b in list(BONE.values()) + ['root']:
        try:
            wor = pose.get_bone_pose(b, unreal.AnimPoseSpaces.WORLD)
            loc = pose.get_bone_pose(b, unreal.AnimPoseSpaces.LOCAL)
        except Exception:
            continue
        P[b], Rm[b], Tl[b] = uv(wor.translation), q_to_m(uq(wor.rotation)), loc.translation
    up   = v_norm(v_sub(P[BONE['head']], P[BONE['pelvis']]))
    left = v_sub(P[BONE['left_hip']], P[BONE['right_hip']]); left = v_norm(v_sub(left, v_scale(up, v_dot(left, up))))
    fwd  = v_sub(P[BONE['left_foot']], P[BONE['left_ankle']]);   fwd  = v_norm(v_sub(fwd,  v_scale(up, v_dot(fwd, up))))
    fwd  = v_norm(v_sub(fwd, v_scale(left, v_dot(fwd, left))))
    M = m_cols(left, up, fwd)
    # per-bone correction so each rest bone points like the SMPL T-pose
    corr = {}
    for k, name in enumerate(SMPL_NAMES):
        b = BONE.get(name)
        if b is None: continue
        c = SMPL_CHILD.get(k); cb = BONE.get(SMPL_NAMES[c]) if c is not None else None
        if cb is not None and cb in P:
            d_rest = v_sub(P[cb], P[b])
            d_T    = m_vec(M, v_sub(SMPL_REST_J[c], SMPL_REST_J[k]))
            corr[b] = align_m(d_rest, d_T)
        else:
            p = SMPL_PARENTS[k]
            corr[b] = corr.get(BONE.get(SMPL_NAMES[p]), [[1,0,0],[0,1,0],[0,0,1]])
    restT = {b: m_mul(corr[b], Rm[b]) for b in corr}
    root_m = Rm.get('root', [[1,0,0],[0,1,0],[0,0,1]])
    info = {'up': up, 'left': left, 'fwd': fwd,
            'corr_deg': {b: round(math.degrees(math.acos(max(-1,min(1,(corr[b][0][0]+corr[b][1][1]+corr[b][2][2]-1)/2)))),1) for b in corr}}
    return M, restT, root_m, Tl, up, fwd, info, P

SPAN = {}
def load_rows(path):
    rows = []; allf = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            allf.append(int(r['frame']))
            if int(r['present']) == 0: continue
            q = [[float(r[f'j{k:02d}_q{c}']) for c in 'wxyz'] for k in range(24)]
            rows.append((int(r['frame']), [float(r['pelvis_x']), float(r['pelvis_y']), float(r['pelvis_z'])],
                         float(r['root_yaw']), q))
    SPAN[path] = (min(allf), max(allf))   # anim covers the whole range, gaps held
    return rows

def bake(skel, jersey, rows, tables):
    M, restT, root_m, Tl, up, fwd, _, P = tables
    MT = m_T(M)
    name = f'{jersey}_Q01{ANIM_SUFFIX}'
    # Reuse the asset if it exists (deleting an anim that a sequence/actor still
    # references crashed UE's Python); otherwise create it.
    if unreal.EditorAssetLibrary.does_asset_exist(f'{OUT_DIR}/{name}'):
        anim = unreal.load_asset(f'{OUT_DIR}/{name}')
        ctl = anim.controller; ctl.open_bracket(unreal.Text('bake'))
        ctl.remove_all_bone_tracks()
    else:
        fac = unreal.AnimSequenceFactory(); fac.set_editor_property('target_skeleton', skel)
        anim = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, OUT_DIR, unreal.AnimSequence, fac)
        ctl = anim.controller; ctl.open_bracket(unreal.Text('bake'))
    f0, f1 = CUR_SPAN; n = f1 - f0 + 1
    ctl.set_frame_rate(unreal.FrameRate(FPS, 1)); ctl.set_number_of_frames(unreal.FrameNumber(n))
    driven = [(k, BONE[nm]) for k, nm in enumerate(SMPL_NAMES) if nm in BONE]
    parent = {b: (BONE[SMPL_NAMES[SMPL_PARENTS[k]]] if SMPL_PARENTS[k] >= 0 else None) for k, b in driven}
    rot = {b: [unreal.Quat(0,0,0,1)] * n for _, b in driven}
    pos = {b: [Tl[b]] * n for _, b in driven}
    scl = {b: [unreal.Vector(1,1,1)] * n for _, b in driven}
    for _, b in driven: ctl.add_bone_curve(b)
    yaws = []
    for fr, pel, yaw_deg, q in rows:
        i = fr - f0
        Y = [[1,0,0],[0,1,0],[0,0,1]]
        if APPLY_YAW:
            th = math.radians(yaw_deg); tgt = [math.cos(th), -0.0 + math.sin(th), 0.0]
            tgt = v_norm(v_sub(tgt, v_scale(up, v_dot(tgt, up))))
            a = math.atan2(v_dot(up, v_cross(fwd, tgt)), v_dot(fwd, tgt))
            Y = axis_angle_m(up, a); yaws.append(round(math.degrees(a), 2))
        comp = {}
        for k, b in driven:
            C_ue = m_mul(m_mul(M, q_to_m(q[k])), MT)
            comp[b] = m_mul(m_mul(Y, C_ue), restT[b])
        for k, b in driven:
            pm = root_m if parent[b] is None else comp[parent[b]]
            rot[b][i] = to_uq(m_to_q(m_mul(m_T(pm), comp[b])))
        hz = pel[2] * 100.0
        if CFG['ground']:
            # FK the leg chains with hips at z=0; drop hips so the lowest foot/toe
            # sits at its rest height (feet planted instead of floating/sinking).
            wp = {BONE['pelvis']: [0.0, 0.0, 0.0]}
            for k, b in driven:
                if parent[b] is None: continue
                t = Tl[b]; wp[b] = [a + c for a, c in zip(wp[parent[b]], m_vec(comp[parent[b]], [t.x, t.y, t.z]))]
            feet = [BONE[n] for n in ('left_ankle', 'right_ankle', 'left_foot', 'right_foot')]
            hz = min(P[f][2] for f in feet) - min(wp[f][2] for f in feet)
        pos[BONE['pelvis']][i] = unreal.Vector(pel[0]*100.0, -pel[1]*100.0, hz)
    # Hold the nearest valid pose across frames where the player wasn't detected
    # (otherwise those keys stay at rest and the player flashes to the origin).
    valid = sorted(fr - f0 for fr, *_ in rows)
    vset = set(valid); last = valid[0]
    for i in range(n):
        if i in vset: last = i; continue
        for _, b in driven:
            rot[b][i] = rot[b][last]; pos[b][i] = pos[b][last]
    for _, b in driven: ctl.set_bone_track_keys(b, pos[b], rot[b], scl[b])
    ctl.close_bracket()
    unreal.EditorAssetLibrary.save_asset(anim.get_path_name(), only_if_is_dirty=False)
    return anim, yaws

def sample_positions(anim, frames):
    out = {}
    opts = unreal.AnimPoseEvaluationOptions()
    for fr in frames:
        try:
            pose = unreal.AnimPoseExtensions.get_anim_pose_at_frame(anim, fr, opts)
        except Exception:
            pose = unreal.AnimPoseExtensions.get_anim_pose_at_time(anim, fr / float(FPS), opts)
        out[str(fr)] = {sn: uv(pose.get_bone_pose(b, unreal.AnimPoseSpaces.WORLD).translation)
                        for sn, b in BONE.items()}
    return out

def main():
    log, verify = [], {}
    skel = unreal.load_asset(SKELETON_PATH)
    tables = rest_tables(skel)
    if os.environ.get('UE_DUMP_REST') == '1':
        # Export the exact rest data the bake uses, for the offline refiner (M4/refine_motion.py).
        M, restT, root_m, Tl, up, fwd, info, P = tables
        driven = [(k, BONE[nm]) for k, nm in enumerate(SMPL_NAMES) if nm in BONE]
        out = {'target': TARGET, 'M': M, 'root_m': root_m, 'up': up, 'fwd': fwd,
               'bones': [{'smpl': k, 'name': b,
                          'parent': (BONE[SMPL_NAMES[SMPL_PARENTS[k]]] if SMPL_PARENTS[k] >= 0 else None),
                          'restT': restT[b], 'local_t': [Tl[b].x, Tl[b].y, Tl[b].z], 'pos': P[b]} for k, b in driven]}
        path = f'{PROJ}/Reconstruction/export/664481WE_Q01/rest_{TARGET}.json'
        json.dump(out, open(path, 'w')); print('rest dumped to', path); return
    info = tables[6]
    log.append(f'rest up={[round(x,3) for x in info["up"]]} left={[round(x,3) for x in info["left"]]} fwd={[round(x,3) for x in info["fwd"]]}')
    log.append(f'rest->Tpose correction deg: {info["corr_deg"]}')
    verify['rest'] = info; verify['target'] = TARGET
    for j in JERSEYS:
        try:
            path = os.path.join(CSV_DIR, f'{j}.csv'); rows = load_rows(path)
            global CUR_SPAN; CUR_SPAN = SPAN[path]
            anim, yaws = bake(skel, j, rows, tables)
            print(f'{j}: baked {CUR_SPAN[1]-CUR_SPAN[0]+1} frames'); log.append(f'{j}: OK {len(rows)} rows  yaw applied range [{min(yaws) if yaws else 0}, {max(yaws) if yaws else 0}]')
            if j == VERIFY_JERSEY:
                verify['frames'] = sample_positions(anim, VERIFY_FRAMES)
                verify['first_frame'] = CUR_SPAN[0]
        except Exception as e:
            log.append(f'{j}: FAILED {type(e).__name__}: {e}\n{traceback.format_exc()}')
    if os.environ.get('UE_SKIP_SPAWN') == '1': log.append('spawn: skipped')
    else:
     try:
        exec(open(f'{PROJ}/UnrealProject/FutsalTwin/Content/PythonScripts/spawn_players_in_match.py').read(), {'__name__': 'spawn', 'MESH_OVERRIDE': CFG['mesh'], 'SUFFIX_OVERRIDE': ANIM_SUFFIX})
        log.append('spawn: OK')
     except Exception as e:
        log.append(f'spawn: FAILED {e}\n{traceback.format_exc()}')
    open('/tmp/ue_bake_log.txt', 'w').write('\n'.join(log) + '\n')
    json.dump(verify, open('/tmp/ue_verify.json', 'w'))
    unreal.log('ue_clip_pipeline done — see /tmp/ue_bake_log.txt')

main()
