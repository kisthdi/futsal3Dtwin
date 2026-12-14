import unreal, os
EV = float(os.environ['EV']); GG = float(os.environ['GG']); WG = float(os.environ['WG'])
A = {a.get_actor_label(): a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()}
pp = A['PP_Volume']; s = pp.get_editor_property('settings')
s.set_editor_property('override_auto_exposure_bias', True); s.set_editor_property('auto_exposure_bias', EV)
pp.set_editor_property('settings', s)
MEL = unreal.MaterialEditingLibrary
MEL.set_material_instance_scalar_parameter_value(unreal.load_asset('/Game/Venue/664481WE/MI_ground'), 'Gain', GG)
for k in ('far', 'left', 'right', 'near'):
    mi = unreal.load_asset(f'/Game/Venue/664481WE/MI_wall_{k}')
    if mi: MEL.set_material_instance_scalar_parameter_value(mi, 'Gain', WG)
print('tone', EV, GG, WG)
SAT = float(os.environ.get('SAT', '1'))
s = pp.get_editor_property('settings')
s.set_editor_property('override_color_saturation', True); s.set_editor_property('color_saturation', unreal.Vector4(SAT, SAT, SAT, 1))
pp.set_editor_property('settings', s)
