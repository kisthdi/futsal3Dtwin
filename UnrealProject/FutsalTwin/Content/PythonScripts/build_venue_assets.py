"""Spawn the asset-based venue (Reconstruction/scripts/venue_assets.py -> assets/assets.json) in L_Match.
quad -> textured plane (projected footage, unlit, two-sided); box / cyl -> lit colour (optionally glowing);
net -> see-through tiled net. Previous 'VenueAsset' actors are replaced. Env VENUE_MATCH."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, os, json
M = os.environ.get('VENUE_MATCH', '664481WE')
PROJ = PROJECT_ROOT
SRC = f'{PROJ}/Reconstruction/venue/{M}/assets'; DST = f'/Game/Venue/{M}/Assets'
EAL, MEL = unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools(); eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
data = json.load(open(f'{SRC}/assets.json'))
# The commandlet (UnrealEditor-Cmd -run=pythonscript) has no level loaded, so actors would go into a transient world
# (and loading the map there crashes). Run it in the editor with the level open instead:
#   UnrealEditor <uproject> /Game/Maps/L_Match -ExecutePythonScript=<this> -unattended   (VENUE_QUIT=1 closes it after)
_world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
assert _world and _world.get_name() == 'L_Match', f'open L_Match first (world: {_world.get_name() if _world else None})'
WALL_GAIN = 2.0     # matches the -1 EV scene exposure (see set_scene_tone.py)


def material(name, build):
    path = f'/Game/Venue/{name}'
    m = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools.create_asset(name, '/Game/Venue', unreal.Material, unreal.MaterialFactoryNew())
    MEL.delete_all_material_expressions(m); build(m); MEL.recompile_material(m); EAL.save_asset(path, only_if_is_dirty=False); return m


def b_tex(m):   # unlit projected texture, two-sided, masked
    m.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT); m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    m.set_editor_property('two_sided', True)
    t = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSampleParameter2D, -500, 0); t.set_editor_property('parameter_name', 'Tex')
    g = MEL.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -500, -200); g.set_editor_property('parameter_name', 'Gain'); g.set_editor_property('default_value', WALL_GAIN)
    mul = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -250, 0)
    MEL.connect_material_expressions(t, 'RGB', mul, 'A'); MEL.connect_material_expressions(g, '', mul, 'B')
    MEL.connect_material_property(mul, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR); MEL.connect_material_property(t, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)


def b_col(m):   # lit colour + optional glow
    c = MEL.create_material_expression(m, unreal.MaterialExpressionVectorParameter, -500, 0); c.set_editor_property('parameter_name', 'Color')
    e = MEL.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -500, 200); e.set_editor_property('parameter_name', 'Emissive')
    mul = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -250, 200)
    MEL.connect_material_expressions(c, '', mul, 'A'); MEL.connect_material_expressions(e, '', mul, 'B')
    MEL.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR); MEL.connect_material_property(mul, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    r = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -500, 400); r.set_editor_property('r', 0.7)
    MEL.connect_material_property(r, '', unreal.MaterialProperty.MP_ROUGHNESS)


def b_net(m):   # see-through net: tiled cord texture, colour parameter
    m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); m.set_editor_property('two_sided', True)
    uv = MEL.create_material_expression(m, unreal.MaterialExpressionTextureCoordinate, -900, 0)
    tile = MEL.create_material_expression(m, unreal.MaterialExpressionVectorParameter, -900, 150); tile.set_editor_property('parameter_name', 'Tile')
    tm = MEL.create_material_expression(m, unreal.MaterialExpressionComponentMask, -750, 150)
    for ch, on in zip('rgba', (True, True, False, False)): tm.set_editor_property(ch, on)
    MEL.connect_material_expressions(tile, '', tm, '')
    mul = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -600, 0)
    MEL.connect_material_expressions(uv, '', mul, 'A'); MEL.connect_material_expressions(tm, '', mul, 'B')
    t = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSample, -400, 0); t.set_editor_property('texture', unreal.load_asset('/Game/Venue/T_NetTile'))
    MEL.connect_material_expressions(mul, '', t, 'UVs')
    c = MEL.create_material_expression(m, unreal.MaterialExpressionVectorParameter, -400, -200); c.set_editor_property('parameter_name', 'Color')
    MEL.connect_material_property(c, '', unreal.MaterialProperty.MP_BASE_COLOR); MEL.connect_material_property(t, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)


M_TEX, M_COL, M_NET = material('M_VenueAsset', b_tex), material('M_VenueColor', b_col), material('M_VenueNet', b_net)


def mi(name, parent, tex=None, vec=None, sc=None):
    p = f'{DST}/MI_{name}'
    inst = unreal.load_asset(p) if EAL.does_asset_exist(p) else tools.create_asset(f'MI_{name}', DST, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    inst.set_editor_property('parent', parent)
    if tex: MEL.set_material_instance_texture_parameter_value(inst, 'Tex', tex)
    for k, v in (vec or {}).items(): MEL.set_material_instance_vector_parameter_value(inst, k, unreal.LinearColor(*v, 1) if len(v) == 3 else unreal.LinearColor(*v))
    for k, v in (sc or {}).items(): MEL.set_material_instance_scalar_parameter_value(inst, k, v)
    EAL.save_asset(p, only_if_is_dirty=False); return inst


# textures
tasks = []
for a in data['assets']:
    if a['shape'] == 'quad':
        t = unreal.AssetImportTask(); t.filename = f"{SRC}/{a['tex']}"; t.destination_path = DST; t.destination_name = f"T_{a['name']}"
        t.replace_existing = True; t.automated = True; t.save = True; tasks.append(t)
tools.import_asset_tasks(tasks)

for act in eas.get_all_level_actors():
    if 'VenueAsset' in [str(x) for x in act.tags]: eas.destroy_actor(act)
UE = lambda p: unreal.Vector(p[0] * 100, -p[1] * 100, p[2] * 100)
mesh = {k: unreal.load_asset(f'/Engine/BasicShapes/{k}') for k in ('Plane', 'Cube', 'Cylinder')}


def spawn(label, m, loc, rot, scale, material_, shadow=True):
    act = eas.spawn_actor_from_object(mesh[m], loc, rot); act.set_actor_label(label); act.set_actor_scale3d(scale)
    c = act.static_mesh_component; c.set_material(0, material_); c.set_cast_shadow(shadow); act.tags = ['Venue', 'VenueAsset']
    return act


def plane_rot(u, v):   # plane local X along u, local Y down the texture (= -v), in UE axes
    X = unreal.Vector(u[0], -u[1], u[2]); Y = unreal.Vector(-v[0], v[1], -v[2])
    return unreal.MathLibrary.make_rot_from_xy(X, Y)


n = 0
for a in data['assets']:
    s = a['shape']
    if s in ('quad', 'net'):
        p0, u, v = a['p0'], a['u'], a['v']; c = [p0[i] + u[i] / 2 + v[i] / 2 for i in range(3)]
        L = sum(x * x for x in u) ** 0.5; H = sum(x * x for x in v) ** 0.5
        mat = mi(a['name'], M_TEX, tex=unreal.load_asset(f"{DST}/T_{a['name']}")) if s == 'quad' else \
              mi(a['name'], M_NET, vec={'Tile': (L / a['cell'], H / a['cell'], 0, 0), 'Color': a['color']})
        spawn(f"VA_{a['name']}", 'Plane', UE(c), plane_rot(u, v), unreal.Vector(L, H, 1), mat, shadow=(s == 'net'))
    elif s == 'box':
        lo, hi = a['lo'], a['hi']; c = [(lo[i] + hi[i]) / 2 for i in range(3)]
        spawn(f"VA_{a['name']}", 'Cube', UE(c), unreal.Rotator(0, 0, 0), unreal.Vector(*[abs(hi[i] - lo[i]) for i in range(3)]),
              mi(a['name'], M_COL, vec={'Color': a['color']}, sc={'Emissive': a.get('emissive', 0.0)}))
    elif s == 'cyl':
        spawn(f"VA_{a['name']}", 'Cylinder', UE((a['x'], a['y'], (a['z0'] + a['z1']) / 2)), unreal.Rotator(0, 0, 0),
              unreal.Vector(a['r'] * 2, a['r'] * 2, a['z1'] - a['z0']), mi(a['name'], M_COL, vec={'Color': a['color']}, sc={'Emissive': 0.0}))
    n += 1

# dark floor beyond the boards (the old apron is hidden)
fl = spawn('VA_floor_outside', 'Plane', unreal.Vector(0, 0, -1), unreal.Rotator(0, 0, 0), unreal.Vector(70, 45, 1),
           mi('floor_outside', M_COL, vec={'Color': (0.012, 0.013, 0.015)}, sc={'Emissive': 0.0}))
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print('venue assets', n)
if os.environ.get('VENUE_QUIT') == '1': unreal.SystemLibrary.quit_editor()
