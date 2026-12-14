"""LS_<Q>_full for the other reconstructed quarters, copied from LS_Q01_full (same bindings to the L_Match actors):
players -> /Game/SMPL/Anim/<J>_<Q>_full_ch38_s2 (ue_write_refined.py, UE_QUARTER=<Q>), ball keys from ball_full_ue_hybrid.json
(Reconstruction/scripts/ball_hybrid.py), POV camera yaw from pov_yaw_ue.json (Reconstruction/scripts/pov_yaw.py).
Q01 itself (in UE_QUARTERS) is only re-keyed in place: POV camera yaw (after the motion is rewritten).
Env UE_QUARTERS (default Q04,Q07), UE_BALL_SCALE (0.21)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os, json
PROJ = PROJECT_ROOT
PITCH = -8.0                                        # as key_pov_cameras.py
EAL = unreal.EditorAssetLibrary
for Q in os.environ.get('UE_QUARTERS', 'Q04,Q07').split(','):
    E = f'{PROJ}/Reconstruction/export/664481WE_{Q}'
    N = json.load(open(f'{E}/refined_full_gv_s2/B1_meta.json'))['frames']
    sp = f'/Game/Sequences/LS_{Q}_full'
    if Q == 'Q01': seq = unreal.load_asset(sp)
    else:
        if EAL.does_asset_exist(sp): EAL.delete_asset(sp)
        seq = EAL.duplicate_asset('/Game/Sequences/LS_Q01_full', sp)
    seq.set_playback_start(0); seq.set_playback_end(N)
    for t in seq.get_tracks():
        for s in t.get_sections(): s.set_range(0, N)
    ball = json.load(open(f'{E}/ball_full_ue_hybrid.json'))
    yaw = json.load(open(f'{E}/pov_yaw_ue.json'))['_full']
    for b in seq.get_bindings():
        name = str(b.get_display_name())
        if Q == 'Q01' and not name.startswith('POV_'): continue
        if name.startswith('SMPL_Player_'):
            anim = unreal.load_asset(f'/Game/SMPL/Anim/{name.split("_")[-1]}_{Q}_full_ch38_s2')
            for t in b.get_tracks():
                for s in t.get_sections():
                    p = s.get_editor_property('params'); p.set_editor_property('animation', anim); s.set_editor_property('params', p); s.set_range(0, N)
        elif name == 'Ball_Clip' or name.startswith('POV_'):
            for t in b.get_tracks(): b.remove_track(t)
            sec = b.add_track(unreal.MovieScene3DTransformTrack).add_section(); sec.set_range(0, N); ch = sec.get_all_channels()
            if name == 'Ball_Clip':
                for fs, v in ball.items():
                    f = unreal.FrameNumber(int(fs))
                    if int(fs) >= N: continue
                    ch[0].add_key(f, v[0]); ch[1].add_key(f, v[1]); ch[2].add_key(f, max(v[2], 10.5))
                    ch[3].add_key(f, v[3]); ch[4].add_key(f, v[4]); ch[5].add_key(f, v[5])
                for i in range(6, 9): ch[i].add_key(unreal.FrameNumber(0), float(os.environ.get('UE_BALL_SCALE', '0.21')))
            else:
                ch[4].add_key(unreal.FrameNumber(0), PITCH)
                for i in range(6, 9): ch[i].add_key(unreal.FrameNumber(0), 1.0)
                for i, yv in enumerate(yaw[name[4:]][:N]): ch[5].add_key(unreal.FrameNumber(i), yv)
    EAL.save_asset(sp, only_if_is_dirty=False)
    print(f'{sp}: {N} frames')
