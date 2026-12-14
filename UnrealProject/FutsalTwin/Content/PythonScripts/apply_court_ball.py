"""UE (assets only, runs headless): clean court texture on the ground material, futsal ball material.
Court: Reconstruction/venue/<M>/court_ue.png -> MI_ground (Gain = COURT_GAIN).
Ball: Reconstruction/venue/futsal_ball.png -> M_FutsalBall; the ball's MI_BallYellow is re-parented to it."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os
M = os.environ.get('VENUE_MATCH', '664481WE')
PROJ = PROJECT_ROOT
EAL, MEL = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary; tools = unreal.AssetToolsHelpers.get_asset_tools()
def imp(src, dst, name):
    t = unreal.AssetImportTask(); t.filename = src; t.destination_path = dst; t.destination_name = name
    t.replace_existing = True; t.automated = True; t.save = True; tools.import_asset_tasks([t]); return unreal.load_asset(f'{dst}/{name}')
court = imp(f'{PROJ}/Reconstruction/venue/{M}/court_ue.png', f'/Game/Venue/{M}', 'T_court_ue')
mi = unreal.load_asset(f'/Game/Venue/{M}/MI_ground')
MEL.set_material_instance_texture_parameter_value(mi, 'Tex', court)
MEL.set_material_instance_scalar_parameter_value(mi, 'Gain', float(os.environ.get('COURT_GAIN', '1.0')))
EAL.save_asset(f'/Game/Venue/{M}/MI_ground', only_if_is_dirty=False)
bt = imp(f'{PROJ}/Reconstruction/venue/futsal_ball.png', '/Game/Venue', 'T_FutsalBall')
path = '/Game/Venue/M_FutsalBall'
m = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools.create_asset('M_FutsalBall', '/Game/Venue', unreal.Material, unreal.MaterialFactoryNew())
MEL.delete_all_material_expressions(m)
t = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSample, -400, 0); t.set_editor_property('texture', bt)
MEL.connect_material_property(t, 'RGB', unreal.MaterialProperty.MP_BASE_COLOR)
r = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -400, 200); r.set_editor_property('r', 0.42)
MEL.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)
MEL.recompile_material(m); EAL.save_asset(path, only_if_is_dirty=False)
ball_mi = unreal.load_asset('/Game/Materials/MI_BallYellow')
ball_mi.set_editor_property('parent', m); EAL.save_asset('/Game/Materials/MI_BallYellow', only_if_is_dirty=False)
print('court + ball applied')
