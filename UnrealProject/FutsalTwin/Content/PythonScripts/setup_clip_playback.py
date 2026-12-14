"""Make L_Match's Play (PIE) run the clip reconstruction:
  - disable the old ReplayController (Manny) by clearing ExportDir (original
    path kept in a tag so it can be restored)
  - add a LevelSequenceActor that auto-plays /Game/Sequences/LS_Q01_clip, looped."""
import unreal
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
A = {a.get_actor_label(): a for a in eas.get_all_level_actors()}

rc = A.get('ReplayController') or A.get('ReplayController_DISABLED')
if rc is not None:
    old = rc.get_editor_property('ExportDir')
    if old:
        rc.tags = list(rc.tags) + [unreal.Name('orig_export:' + old)]
    rc.set_editor_property('ExportDir', '')
    rc.set_editor_property('bAutoPlay', False)
    rc.set_actor_label('ReplayController_DISABLED')

seq = unreal.load_asset('/Game/Sequences/LS_Q01_clip')
lsa = A.get('LSA_Q01_clip')
if lsa is None:
    lsa = eas.spawn_actor_from_class(unreal.LevelSequenceActor, unreal.Vector(0, 0, 0))
    lsa.set_actor_label('LSA_Q01_clip')
lsa.set_sequence(seq)
ps = lsa.get_editor_property('playback_settings')
ps.set_editor_property('auto_play', True)
lc = ps.get_editor_property('loop_count'); lc.set_editor_property('value', -1)
ps.set_editor_property('loop_count', lc)
lsa.set_editor_property('playback_settings', ps)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print('ReplayController disabled; LSA_Q01_clip auto-play loop set')
