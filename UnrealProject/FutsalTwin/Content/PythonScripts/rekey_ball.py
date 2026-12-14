"""Replace only the ball's transform keys in LS_Q01_full / LS_Q01_clip (other tracks untouched).
Env UE_BALL3D (ball_full_ue_hybrid.json: Reconstruction/scripts/ball_hybrid.py, with spin; or ball_full_ue_3d.json),
UE_BALL_SCALE (0.21 = 21 cm futsal ball on the 100 cm engine sphere)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os, json
PROJ = PROJECT_ROOT
data = json.load(open(f"{PROJ}/Reconstruction/export/664481WE_Q01/{os.environ.get('UE_BALL3D', 'ball_full_ue_hybrid.json')}"))
for sp, off, n in [('/Game/Sequences/LS_Q01_full', 0, None), ('/Game/Sequences/LS_Q01_clip', 25120 - 11220, 181)]:
    seq = unreal.load_asset(sp)
    b = [x for x in seq.get_bindings() if str(x.get_display_name()) == 'Ball_Clip']
    if not b: print(sp, 'no ball binding'); continue
    for tr in b[0].get_tracks():
        if isinstance(tr, unreal.MovieScene3DTransformTrack): b[0].remove_track(tr)
    tr = b[0].add_track(unreal.MovieScene3DTransformTrack); sec = tr.add_section()
    end = seq.get_playback_end(); sec.set_range(0, end)
    ch = sec.get_all_channels(); k = 0
    for fs, v in data.items():
        f = int(fs) - off
        if f < 0 or (n is not None and f >= n): continue
        t = unreal.FrameNumber(f); ch[0].add_key(t, v[0]); ch[1].add_key(t, v[1]); ch[2].add_key(t, max(v[2], 10.5)); k += 1
        if len(v) >= 6:                                                          # spin: roll / pitch / yaw (unwrapped)
            ch[3].add_key(t, v[3]); ch[4].add_key(t, v[4]); ch[5].add_key(t, v[5])
    for i in range(6, 9): ch[i].add_key(unreal.FrameNumber(0), float(os.environ.get('UE_BALL_SCALE', '0.21')))
    unreal.EditorAssetLibrary.save_asset(sp, only_if_is_dirty=False)
    print(sp, 'ball keys', k)
