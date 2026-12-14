"""Put one KillerPassDirector into L_Match (overlays + highlight menu + recorder)."""
import unreal
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
if not w.get_path_name().startswith('/Game/Maps/L_Match'): les.load_level('/Game/Maps/L_Match')
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
cls = unreal.load_class(None, '/Script/FutsalTwin.KillerPassDirector')
have = [a for a in eas.get_all_level_actors() if a.get_class() == cls]
a = have[0] if have else eas.spawn_actor_from_class(cls, unreal.Vector(0, 0, 0))
a.set_actor_label('KillerPassDirector')
a.set_editor_property('overlay_material', unreal.load_asset('/Game/KillerPass/M_KP_Overlay'))
les.save_current_level()
print('director', a.get_name(), 'existing' if have else 'spawned')
