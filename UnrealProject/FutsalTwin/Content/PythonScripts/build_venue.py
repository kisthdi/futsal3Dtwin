"""Replace the hand-built venue in L_Match with the venue rebuilt from the match camera
(Reconstruction/scripts/venue_projection.py): a lit ground plane carrying the real turf and lines,
and four unlit walls carrying the boards, stands, banners and fences exactly as the camera saw them.
Old venue actors (floor, apron, fences, boards, ads) are hidden, not deleted.
Env: VENUE_MATCH (default 664481WE), VENUE_FLIP_U / VENUE_FLIP_V (texture orientation fixes)."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os, json, math

M = os.environ.get('VENUE_MATCH', '664481WE')
PROJ = PROJECT_ROOT
SRC = f'{PROJ}/Reconstruction/venue/{M}'
DST = f'/Game/Venue/{M}'
FU = float(os.environ.get('VENUE_FLIP_U', '1')); FV = float(os.environ.get('VENUE_FLIP_V', '1'))
WFU = float(os.environ.get('VENUE_WALL_FLIP_U', '1')); WFV = float(os.environ.get('VENUE_WALL_FLIP_V', '1'))
GROUND_GAIN = float(os.environ.get('VENUE_GROUND_GAIN', '0.26'))   # matched to the video turf with PP exposure -1 EV, saturation 0.7
WALL_GAIN = float(os.environ.get('VENUE_WALL_GAIN', '2.0'))       # unlit walls: undo the -1 EV exposure   # lit turf: scale the photo albedo to the scene lights
meta = json.load(open(f'{SRC}/venue.json'))
EAL, MEL = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

# ---------------------------------------------------------------- textures
names = ['ground'] + [f'wall_{k}' for k in meta['walls']]
tasks = []
for n in names:
    t = unreal.AssetImportTask(); t.filename = f'{SRC}/{n}.png'; t.destination_path = DST
    t.destination_name = f'T_{n}'; t.replace_existing = True; t.automated = True; t.save = True
    tasks.append(t)
unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
for n in names:
    tex = unreal.load_asset(f'{DST}/T_{n}')
    tex.set_editor_property('address_x', unreal.TextureAddress.TA_CLAMP)
    tex.set_editor_property('address_y', unreal.TextureAddress.TA_CLAMP)
    tex.set_editor_property('lod_group', unreal.TextureGroup.TEXTUREGROUP_WORLD)
    EAL.save_asset(f'{DST}/T_{n}', only_if_is_dirty=False)

# ---------------------------------------------------------------- materials
def master(name, lit):
    path = f'/Game/Venue/{name}'
    m = unreal.load_asset(path) if EAL.does_asset_exist(path) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, '/Game/Venue', unreal.Material, unreal.MaterialFactoryNew())
    MEL.delete_all_material_expressions(m)
    m.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_DEFAULT_LIT if lit else unreal.MaterialShadingModel.MSM_UNLIT)
    m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    m.set_editor_property('two_sided', lit)            # walls one-sided: seen from inside only, vanish when a camera orbits outside
    tex = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSampleParameter2D, -500, 0)
    tex.set_editor_property('parameter_name', 'Tex')
    tex.set_editor_property('texture', unreal.load_asset(f'{DST}/T_ground'))
    gain = MEL.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -500, -200)
    gain.set_editor_property('parameter_name', 'Gain'); gain.set_editor_property('default_value', 1.0)
    mul = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -250, 0)
    MEL.connect_material_expressions(tex, 'RGB', mul, 'A'); MEL.connect_material_expressions(gain, '', mul, 'B')
    MEL.connect_material_property(mul, '', unreal.MaterialProperty.MP_BASE_COLOR if lit else unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    MEL.connect_material_property(tex, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)
    if lit:
        r = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -500, 300); r.set_editor_property('r', 0.9)
        MEL.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)
        s = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -500, 400); s.set_editor_property('r', 0.15)
        MEL.connect_material_property(s, '', unreal.MaterialProperty.MP_SPECULAR)
    MEL.recompile_material(m); EAL.save_asset(path, only_if_is_dirty=False)
    return m

M_ground, M_wall = master('M_VenueGround', True), master('M_VenueWall', False)

def mi(n, parent):
    path = f'{DST}/MI_{n}'
    inst = unreal.load_asset(path) if EAL.does_asset_exist(path) else unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        f'MI_{n}', DST, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    inst.set_editor_property('parent', parent)
    MEL.set_material_instance_texture_parameter_value(inst, 'Tex', unreal.load_asset(f'{DST}/T_{n}'))
    MEL.set_material_instance_scalar_parameter_value(inst, 'Gain', GROUND_GAIN if n == 'ground' else WALL_GAIN)
    EAL.save_asset(path, only_if_is_dirty=False)
    return inst

# ---------------------------------------------------------------- actors
OLD = ('Court_Floor', 'Apron', 'FencePanel', 'FencePost', 'Board_', 'AdBlue', 'AdDark', 'AdRed', 'AdYellow')
A = {a.get_actor_label(): a for a in eas.get_all_level_actors()}
for lab, a in A.items():
    if lab.startswith(OLD):
        a.set_actor_hidden_in_game(True); a.set_is_temporarily_hidden_in_editor(True)
        a.set_editor_property('hidden', True)
        a.tags = list(set(list(a.tags) + ['VenueOld']))
for lab, a in A.items():
    if lab.startswith('Venue_'): eas.destroy_actor(a)

plane = unreal.load_asset('/Engine/BasicShapes/Plane')
def place(label, mat, loc, rot, scale):
    act = eas.spawn_actor_from_object(plane, loc, rot)
    act.set_actor_label(label); act.set_actor_scale3d(scale)
    c = act.static_mesh_component; c.set_material(0, mat)
    c.set_cast_shadow(False)
    act.tags = ['Venue']
    return act

b = meta['board']
cx, cy = (b['x0'] + b['x1']) / 2, (b['y0'] + b['y1']) / 2
# ground: texture column -> +x (court), row -> -y (court) == +Y in UE
place('Venue_Ground', mi('ground', M_ground), unreal.Vector(cx * 100, -cy * 100, 0.3), unreal.Rotator(0, 0, 0),
      unreal.Vector(FU * (b['x1'] - b['x0']), FV * (b['y1'] - b['y0']), 1))

H = meta['wall_h']
for k, w in meta['walls'].items():
    if k == 'near': continue                               # behind the camera: hardly seen, blocks outside views
    (ax, ay), (bx, by) = w['a'], w['b']
    ux, uy = (bx - ax) * 100, -(by - ay) * 100            # wall direction in UE
    yaw = math.degrees(math.atan2(uy, ux))
    mid = unreal.Vector((ax + bx) / 2 * 100, -(ay + by) / 2 * 100, H * 50)
    # plane local X -> along the wall, local Y -> up, front face toward the court (roll 90 stands it up)
    place(f'Venue_Wall_{k}', mi(f'wall_{k}', M_wall), mid, unreal.Rotator(roll=90, pitch=0, yaw=yaw),
          unreal.Vector(WFU * w['length'], WFV * H, 1))
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print('venue built', M)
