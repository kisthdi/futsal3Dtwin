"""Point LS_Q01_full / LS_Q01_clip at an animation version.
Env UE_ANIM_VERSION: '' (original bake) or '_s1' (stage-1 refined: foot locking, smoothing)."""
import unreal, os
V = os.environ.get('UE_ANIM_VERSION', '_s1')
for sp, rng in [('/Game/Sequences/LS_Q01_full', '_full'), ('/Game/Sequences/LS_Q01_clip', '_clip')]:
    seq = unreal.load_asset(sp); n = 0
    for b in seq.get_bindings():
        name = str(b.get_display_name())
        if not name.startswith('SMPL_Player_'): continue
        j = name.split('_')[-1]
        anim = unreal.load_asset(f'/Game/SMPL/Anim/{j}_Q01{rng}_ch38{V}')
        for t in b.get_tracks():
            if isinstance(t, unreal.MovieSceneSkeletalAnimationTrack):
                for s in t.get_sections():
                    p = s.get_editor_property('params'); p.set_editor_property('animation', anim); s.set_editor_property('params', p); n += 1
    unreal.EditorAssetLibrary.save_asset(sp, only_if_is_dirty=False)
    print(f'{sp}: {n} sections -> {rng}_ch38{V}')
