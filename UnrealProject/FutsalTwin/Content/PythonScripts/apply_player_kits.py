"""Per-player Ch38 kits (Reconstruction/scripts/make_player_kits.py): import T_<J>, make MI_Player_<J>
from M_Ch38_Team (UseAlphaMask=1, texture alpha 0 -> shown as painted) and assign it to SMPL_Player_<J>.
Env: KIT_MATCH (default 664481WE)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os
M = os.environ.get('KIT_MATCH', '664481WE')
SRC = f'{PROJECT_ROOT}/Reconstruction/venue/{M}/players'
DST = f'/Game/Characters/Ch38/Players/{M}'
EAL, MEL = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
J = ['B1', 'B2', 'B3', 'B4', 'B5', 'R1', 'R2', 'R3', 'R4', 'R5']
tasks = []
for j in J:
    t = unreal.AssetImportTask(); t.filename = f'{SRC}/T_{j}.png'; t.destination_path = DST
    t.destination_name = f'T_{j}'; t.replace_existing = True; t.automated = True; t.save = True; tasks.append(t)
tools.import_asset_tasks(tasks)
parent = unreal.load_asset('/Game/Characters/Ch38/M_Ch38_Team')
A = {a.get_actor_label(): a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()}
for j in J:
    p = f'{DST}/MI_Player_{j}'
    mi = unreal.load_asset(p) if EAL.does_asset_exist(p) else tools.create_asset(f'MI_Player_{j}', DST, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mi.set_editor_property('parent', parent)
    MEL.set_material_instance_texture_parameter_value(mi, 'Diffuse', unreal.load_asset(f'{DST}/T_{j}'))
    MEL.set_material_instance_scalar_parameter_value(mi, 'UseAlphaMask', 1.0)
    EAL.save_asset(p, only_if_is_dirty=False)
    a = A.get(f'SMPL_Player_{j}')
    if a: a.skeletal_mesh_component.set_material(0, mi)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print('kits applied', M)
