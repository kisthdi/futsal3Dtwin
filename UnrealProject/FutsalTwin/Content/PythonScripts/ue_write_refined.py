"""Write offline-refined Ch38 motion (M4/refine_motion.py output) into AnimSequences.
Env: UE_QUARTER (default Q01), UE_REFINED_DIR (default refined_full_s1), UE_OUT_SUFFIX (default _full_ch38_s1),
     UE_SLICE="start,count" (optional, e.g. the clip: 13900,181), UE_JERSEYS."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os, json, array
PROJ = PROJECT_ROOT
Q = os.environ.get('UE_QUARTER', 'Q01')
SRC = f"{PROJ}/Reconstruction/export/{os.environ.get('UE_MATCH', '664481WE')}_{Q}/{os.environ.get('UE_REFINED_DIR', 'refined_full_s1')}"
SUFFIX = os.environ.get('UE_OUT_SUFFIX', '_full_ch38_s1')
SLICE = os.environ.get('UE_SLICE', '')
JERSEYS = [j for j in os.environ.get('UE_JERSEYS', 'B1,B2,B3,B4,B5,R1,R2,R3,R4,R5').split(',') if j]
skel = unreal.load_asset('/Game/Characters/Ch38/Ch38_nonPBR_Skeleton')
tools = unreal.AssetToolsHelpers.get_asset_tools()
for j in JERSEYS:
    meta = json.load(open(f'{SRC}/{j}_meta.json')); bones = meta['bones']; B = len(bones); N = meta['frames']
    rot = array.array('f'); rot.frombytes(open(f'{SRC}/{j}_rot.bin', 'rb').read())
    pel = array.array('f'); pel.frombytes(open(f'{SRC}/{j}_pelvis.bin', 'rb').read())
    s0, n = (0, N) if not SLICE else tuple(int(v) for v in SLICE.split(','))
    name = f'{j}_{Q}{SUFFIX}'; path = f'/Game/SMPL/Anim/{name}'
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        anim = unreal.load_asset(path); ctl = anim.controller; ctl.open_bracket(unreal.Text('write')); ctl.remove_all_bone_tracks()
    else:
        fac = unreal.AnimSequenceFactory(); fac.set_editor_property('target_skeleton', skel)
        anim = tools.create_asset(name, '/Game/SMPL/Anim', unreal.AnimSequence, fac); ctl = anim.controller; ctl.open_bracket(unreal.Text('write'))
    ctl.set_frame_rate(unreal.FrameRate(30, 1)); ctl.set_number_of_frames(unreal.FrameNumber(n))
    one = unreal.Vector(1, 1, 1)
    for b, bn in enumerate(bones):
        ctl.add_bone_curve(bn)
        rk = []; pk = []
        lt = unreal.Vector(*meta['local_t'][b])
        for f in range(s0, s0 + n):
            o = (f * B + b) * 4
            rk.append(unreal.Quat(rot[o + 1], rot[o + 2], rot[o + 3], rot[o]))
            pk.append(unreal.Vector(pel[f * 3], pel[f * 3 + 1], pel[f * 3 + 2]) if b == 0 else lt)
        ctl.set_bone_track_keys(bn, pk, rk, [one] * n)
    ctl.close_bracket()
    unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
    print(f'{name}: {n} frames')
