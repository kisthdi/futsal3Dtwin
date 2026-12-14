"""Stabilised player POV cameras: position follows the Head bone (attachment),
rotation is absolute and keyed per frame from the player's facing yaw
(SAM 3D Body nose/ear/shoulder yaw, smoothed) with a fixed slight down-tilt."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, json
PROJ = PROJECT_ROOT
PITCH = -8.0
Y = json.load(open(f'{PROJ}/Reconstruction/export/664481WE_Q01/pov_yaw_ue.json'))
A = {a.get_actor_label(): a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()}
cams = {l[4:]: a for l, a in A.items() if l.startswith('POV_')}
for j, cam in cams.items():
    rc = cam.root_component
    rc.set_absolute(False, True, False)                  # absolute rotation, relative location
    rc.set_relative_location(unreal.Vector(0, 0, 0), False, False)
for sp, rng in [('/Game/Sequences/LS_Q01_clip', '_clip'), ('/Game/Sequences/LS_Q01_full', '_full')]:
    seq = unreal.load_asset(sp)
    for b in list(seq.get_bindings()):
        if str(b.get_display_name()).startswith('POV_'): b.remove()
    for j, cam in sorted(cams.items()):
        yaws = Y[rng][j]
        b = seq.add_possessable(cam)
        tr = b.add_track(unreal.MovieScene3DTransformTrack); sec = tr.add_section(); sec.set_range(0, len(yaws))
        ch = sec.get_all_channels()          # loc xyz, rot x(roll) y(pitch) z(yaw), scale xyz
        ch[4].add_key(unreal.FrameNumber(0), PITCH)
        for i in range(6, 9): ch[i].add_key(unreal.FrameNumber(0), 1.0)
        for i, yv in enumerate(yaws):
            ch[5].add_key(unreal.FrameNumber(i), yv)
    unreal.EditorAssetLibrary.save_asset(sp, only_if_is_dirty=False)
    print(f'{sp}: keyed {len(cams)} POV cameras x {len(Y[rng]["B1"])} frames')
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
