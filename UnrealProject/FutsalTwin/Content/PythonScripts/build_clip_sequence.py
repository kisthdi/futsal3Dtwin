"""Build /Game/Sequences/LS_Q01_clip: 10 players (baked clip anims) + ball,
time-synced over the 6-second clip (181 frames @ 30 fps). Open it in
Sequencer and press Play to watch the whole scene reconstruction."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, json, os
ANIM_SUFFIX = os.environ.get('UE_ANIM_SUFFIX', '_clip_ch38')
PROJ = PROJECT_ROOT
SEQ_DIR = '/Game/Sequences'
SEQ_NAME = os.environ.get('UE_SEQ', 'LS_Q01_clip')
N = int(os.environ.get('UE_N', '181'))
BALL_JSON = os.environ.get('UE_BALL', 'ball_clip_ue.json')
JERSEYS = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
actors = {a.get_actor_label(): a for a in eas.get_all_level_actors()}

# Ball actor (22 cm sphere)
ball = actors.get('Ball_Clip')
if ball is None:
    ball = eas.spawn_actor_from_object(unreal.load_asset('/Engine/BasicShapes/Sphere'), unreal.Vector(0, 0, 11))
    ball.set_actor_label('Ball_Clip')
ball.set_actor_scale3d(unreal.Vector(0.22, 0.22, 0.22))
ball.static_mesh_component.set_material(0, unreal.load_asset('/Game/Materials/MI_BallYellow') or unreal.load_asset('/Engine/BasicShapes/BasicShapeMaterial'))
ball.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)

# Reuse the sequence asset (the auto-play LevelSequenceActor points at it);
# just drop old bindings and rebuild them.
path = f'{SEQ_DIR}/{SEQ_NAME}'
if unreal.EditorAssetLibrary.does_asset_exist(path):
    seq = unreal.load_asset(path)
    for b in list(seq.get_bindings()): b.remove()
    for tr in list(seq.get_tracks()):
        if isinstance(tr, unreal.MovieSceneCameraCutTrack): seq.remove_track(tr)
else:
    seq = unreal.AssetToolsHelpers.get_asset_tools().create_asset(SEQ_NAME, SEQ_DIR, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
seq.set_display_rate(unreal.FrameRate(30, 1))
seq.set_playback_start(0); seq.set_playback_end(N)

# Players: skeletal animation track per jersey
n_players = 0
for j in JERSEYS:
    a = actors.get(f'SMPL_Player_{j}')
    anim = unreal.load_asset(f'/Game/SMPL/Anim/{j}_Q01{ANIM_SUFFIX}')
    if a is None or anim is None: continue
    bind = seq.add_possessable(a)
    tr = bind.add_track(unreal.MovieSceneSkeletalAnimationTrack)
    sec = tr.add_section(); sec.set_range(0, N)
    p = sec.get_editor_property('params'); p.set_editor_property('animation', anim)
    sec.set_editor_property('params', p)
    n_players += 1

# Ball: transform keys every frame
bdata = json.load(open(f'{PROJ}/Reconstruction/export/664481WE_Q01/{BALL_JSON}'))
bind = seq.add_possessable(ball)
tr = bind.add_track(unreal.MovieScene3DTransformTrack)
sec = tr.add_section(); sec.set_range(0, N)
ch = sec.get_all_channels()   # loc x,y,z, rot x,y,z, scale x,y,z
for fr_s, (x, y, z) in bdata.items():
    t = unreal.FrameNumber(int(fr_s))
    ch[0].add_key(t, x); ch[1].add_key(t, y); ch[2].add_key(t, max(z, 11.0))
for i in range(6, 9): ch[i].add_key(unreal.FrameNumber(0), 0.22)

# camera cut: the video-matched camera
cam = actors.get('VideoCam')
if cam is not None:
    cb = seq.add_possessable(cam)
    cut = seq.add_track(unreal.MovieSceneCameraCutTrack); cs = cut.add_section(); cs.set_range(0, N)
    cs.set_camera_binding_id(unreal.MovieSceneSequenceExtensions.get_portable_binding_id(seq, seq, cb))
unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print(f'sequence {path}: {n_players} players + ball ({len(bdata)} ball keys), {N} frames @30fps')
