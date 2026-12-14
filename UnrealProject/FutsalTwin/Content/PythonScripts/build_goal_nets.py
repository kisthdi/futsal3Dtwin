"""Goal nets: back, side and top panels on both goals with a masked, two-sided, tiled net material.
Net depth runs from the goal line to just in front of the boards (Reconstruction/venue/<M>/venue.json).
The small back-post cubes are moved to the net's back corners."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, json, os
M = os.environ.get('VENUE_MATCH', '664481WE')
PROJ = PROJECT_ROOT
EAL, MEL = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
GOAL_X, HALF_W, H, CELL = 13.35, 1.5, 2.0, 0.12

t = unreal.AssetImportTask(); t.filename = f'{PROJ}/Reconstruction/venue/net_tile.png'; t.destination_path = '/Game/Venue'
t.destination_name = 'T_NetTile'; t.replace_existing = True; t.automated = True; t.save = True
tools.import_asset_tasks([t])
path = '/Game/Venue/M_Net'
m = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools.create_asset('M_Net', '/Game/Venue', unreal.Material, unreal.MaterialFactoryNew())
MEL.delete_all_material_expressions(m)
m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); m.set_editor_property('two_sided', True)
uv = MEL.create_material_expression(m, unreal.MaterialExpressionTextureCoordinate, -900, 0)
tile = MEL.create_material_expression(m, unreal.MaterialExpressionVectorParameter, -900, 150)
tile.set_editor_property('parameter_name', 'Tile'); tile.set_editor_property('default_value', unreal.LinearColor(10, 10, 0, 0))
tm = MEL.create_material_expression(m, unreal.MaterialExpressionComponentMask, -750, 150)
tm.set_editor_property('r', True); tm.set_editor_property('g', True); tm.set_editor_property('b', False); tm.set_editor_property('a', False)
MEL.connect_material_expressions(tile, '', tm, '')
mul = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -600, 0)
MEL.connect_material_expressions(uv, '', mul, 'A'); MEL.connect_material_expressions(tm, '', mul, 'B')
tex = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSample, -400, 0)
tex.set_editor_property('texture', unreal.load_asset('/Game/Venue/T_NetTile'))
MEL.connect_material_expressions(mul, '', tex, 'UVs')
col = MEL.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -400, -200)
col.set_editor_property('constant', unreal.LinearColor(0.85, 0.85, 0.85, 1))
MEL.connect_material_property(col, '', unreal.MaterialProperty.MP_BASE_COLOR)
MEL.connect_material_property(tex, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)
MEL.recompile_material(m); EAL.save_asset(path, only_if_is_dirty=False)

def mi(name, tu, tv):
    p = f'/Game/Venue/MI_Net_{name}'
    inst = unreal.load_asset(p) if EAL.does_asset_exist(p) else tools.create_asset(f'MI_Net_{name}', '/Game/Venue', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    inst.set_editor_property('parent', m)
    MEL.set_material_instance_vector_parameter_value(inst, 'Tile', unreal.LinearColor(tu, tv, 0, 0))
    EAL.save_asset(p, only_if_is_dirty=False); return inst

board = json.load(open(f'{PROJ}/Reconstruction/venue/{M}/venue.json'))['board']
A = {a.get_actor_label(): a for a in eas.get_all_level_actors()}
for lab, a in A.items():
    if lab.startswith('Net_'): eas.destroy_actor(a)
plane = unreal.load_asset('/Engine/BasicShapes/Plane')
def panel(label, mat, loc, rot, sx, sy):
    act = eas.spawn_actor_from_object(plane, loc, rot); act.set_actor_label(label)
    act.set_actor_scale3d(unreal.Vector(sx, sy, 1)); act.static_mesh_component.set_material(0, mat)
    act.static_mesh_component.set_cast_shadow(True); act.tags = ['Venue', 'Net']
for side, s, back in (('L', -1, board['x0'] + 0.06), ('R', 1, board['x1'] - 0.06)):
    gx = s * GOAL_X; d = abs(back - gx); mx = (gx + back) / 2
    panel(f'Net_{side}_Back', mi('Back', 2 * HALF_W / CELL, H / CELL), unreal.Vector(back * 100, 0, H * 50), unreal.Rotator(roll=-90, pitch=0, yaw=90), 2 * HALF_W, H)
    for yy, nm in ((HALF_W, 'SideA'), (-HALF_W, 'SideB')):
        panel(f'Net_{side}_{nm}', mi('Side', d / CELL, H / CELL), unreal.Vector(mx * 100, -yy * 100, H * 50), unreal.Rotator(roll=-90, pitch=0, yaw=0), d, H)
    panel(f'Net_{side}_Top', mi('Top', d / CELL, 2 * HALF_W / CELL), unreal.Vector(mx * 100, 0, H * 100), unreal.Rotator(0, 0, 0), d, 2 * HALF_W)
    for yy, nm in ((HALF_W, 'BackL'), (-HALF_W, 'BackR')):     # back ground bars at the net's back corners
        a = A.get(f'Goal_{side}_{nm}')
        if a: a.set_actor_location(unreal.Vector(back * 100, (yy if nm == 'BackL' else -abs(yy)) * 100, 4), False, False)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print('nets built')
