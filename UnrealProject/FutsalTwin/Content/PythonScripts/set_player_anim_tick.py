"""Players move through the Hips translation inside their animation, while each actor stays at its spawn point.
With the default VisibilityBasedAnimTickOption the pose only updates while the actor's bounds (around the spawn
point) are on screen, so a player whose spawn point is off camera freezes mid-play. Always tick the pose, and
widen the bounds so the moving mesh is never culled. Run in the editor with L_Match open:
  UnrealEditor <uproject> /Game/Maps/L_Match -ExecutePythonScript=<this> -unattended   (PLAYER_TICK_QUIT=1 closes it)"""
import unreal, os
S = os.environ.get('PLAYER_TICK_LOG')
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
out = []
for a in eas.get_all_level_actors():
    if not a.get_actor_label().startswith('SMPL_Player_'): continue
    for c in a.get_components_by_class(unreal.SkeletalMeshComponent):
        before = c.get_editor_property('visibility_based_anim_tick_option')
        c.set_editor_property('visibility_based_anim_tick_option', unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        c.set_editor_property('bounds_scale', 30.0)
        out.append(f'{a.get_actor_label()} loc {a.get_actor_location()} tick {before} -> ALWAYS')
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
if S: open(S, 'w').write('\n'.join(out))
if os.environ.get('PLAYER_TICK_QUIT') == '1': unreal.SystemLibrary.quit_editor()
