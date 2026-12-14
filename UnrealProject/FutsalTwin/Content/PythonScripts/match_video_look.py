"""Match L_Match's look to the source video (rooftop futsal court at night):
turf colour, exposure, yellow ball, black perimeter boards at the court edge,
dark net fence. Parameters in LOOK so they can be tuned against captures."""
import unreal, json, os
LOOK = json.loads(os.environ.get('UE_LOOK', '{}')) or {}
TURF   = LOOK.get('turf',   [0.09, 0.20, 0.025])
EXPO   = LOOK.get('expo',   -2.0)
BOARD  = LOOK.get('board',  [0.012, 0.012, 0.014])
FENCE  = LOOK.get('fence',  [0.02, 0.022, 0.025])
BALL   = LOOK.get('ball',   [1.0, 0.62, 0.02])
ML = unreal.MaterialEditingLibrary
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
A = {a.get_actor_label(): a for a in eas.get_all_level_actors()}

def mi(name, rgb):
    p = f'/Game/Materials/{name}'
    m = unreal.load_asset(p) if unreal.EditorAssetLibrary.does_asset_exist(p) else \
        unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, '/Game/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    ML.set_material_instance_parent(m, unreal.load_asset('/Engine/BasicShapes/BasicShapeMaterial'))
    ML.set_material_instance_vector_parameter_value(m, 'Color', unreal.LinearColor(*rgb, 1.0))
    unreal.EditorAssetLibrary.save_asset(p, only_if_is_dirty=False); return m

# turf: court floor material parameter
court = A['Court_Floor'].static_mesh_component.get_material(0)
if isinstance(court, unreal.MaterialInstanceConstant):
    ML.set_material_instance_vector_parameter_value(court, 'TurfColor', unreal.LinearColor(*TURF, 1.0))
else:
    for e in [e for e in unreal.MaterialEditingLibrary.get_material_expressions(court) if isinstance(e, unreal.MaterialExpressionVectorParameter)] \
            if hasattr(unreal.MaterialEditingLibrary, 'get_material_expressions') else []:
        if str(e.get_editor_property('parameter_name')) == 'TurfColor': e.set_editor_property('default_value', unreal.LinearColor(*TURF, 1.0))
    mic = unreal.load_asset('/Game/Materials/MI_Court_Video') if unreal.EditorAssetLibrary.does_asset_exist('/Game/Materials/MI_Court_Video') else \
          unreal.AssetToolsHelpers.get_asset_tools().create_asset('MI_Court_Video', '/Game/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    ML.set_material_instance_parent(mic, court)
    ML.set_material_instance_vector_parameter_value(mic, 'TurfColor', unreal.LinearColor(*TURF, 1.0))
    unreal.EditorAssetLibrary.save_asset('/Game/Materials/MI_Court_Video', only_if_is_dirty=False)
    A['Court_Floor'].static_mesh_component.set_material(0, mic)

# exposure via the level's post-process volume
pp = A['PP_Volume']; s = pp.get_editor_property('settings')
s.set_editor_property('override_auto_exposure_method', True); s.set_editor_property('auto_exposure_method', unreal.AutoExposureMethod.AEM_MANUAL)
s.set_editor_property('override_auto_exposure_apply_physical_camera_exposure', True); s.set_editor_property('auto_exposure_apply_physical_camera_exposure', False)
s.set_editor_property('override_auto_exposure_bias', True); s.set_editor_property('auto_exposure_bias', EXPO)
pp.set_editor_property('settings', s); pp.set_editor_property('unbound', True)

# yellow ball
if 'Ball_Clip' in A: A['Ball_Clip'].static_mesh_component.set_material(0, mi('MI_BallYellow', BALL))

# black perimeter boards at the court edge (1 m tall), like the video
board_m = mi('MI_BoardBlack', BOARD)
for a in list(eas.get_all_level_actors()):
    if unreal.Name('video_boards') in a.tags: eas.destroy_actor(a)
cube = unreal.load_asset('/Engine/BasicShapes/Cube')
L, Wc, gap, h, th = 26.7, 13.1, 0.35, 1.0, 0.06
for label, (x, y, sx, sy) in {'Board_Near': (0, Wc/2 + gap, L + 2*gap, th), 'Board_Far': (0, -(Wc/2 + gap), L + 2*gap, th),
                              'Board_Left': (-(L/2 + gap), 0, th, Wc + 2*gap), 'Board_Right': (L/2 + gap, 0, th, Wc + 2*gap)}.items():
    b = eas.spawn_actor_from_object(cube, unreal.Vector(x*100, y*100, h*50)); b.set_actor_label(label)
    b.set_actor_scale3d(unreal.Vector(sx, sy, h)); b.static_mesh_component.set_material(0, board_m)
    b.tags = [unreal.Name('video_boards')]
# old coloured ad boards + fence panels -> dark
for lab, a in A.items():
    if lab.startswith('Ad'): a.static_mesh_component.set_material(0, board_m)
fence_m = mi('MI_FenceDark', FENCE)
for lab, a in A.items():
    if lab.startswith('FencePanel'): a.static_mesh_component.set_material(0, fence_m)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print(f'look applied: turf={TURF} expo={EXPO}')
