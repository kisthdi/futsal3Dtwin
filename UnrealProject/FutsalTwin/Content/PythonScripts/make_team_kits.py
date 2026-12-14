"""M_Ch38_Team: Ch38 body material that recolours only the white/grey kit
(low saturation, bright pixels) with a TeamColor parameter; skin, hair and
dark boots keep their texture colour. Plus MI_Ch38_Red / MI_Ch38_Blue."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal
D = '/Game/Characters/Ch38'
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
path = f'{D}/M_Ch38_Team'
if unreal.EditorAssetLibrary.does_asset_exist(path):
    m = unreal.load_asset(path); mel.delete_all_material_expressions(m)
else:
    m = tools.create_asset('M_Ch38_Team', D, unreal.Material, unreal.MaterialFactoryNew())
E = lambda cls, x, y: mel.create_material_expression(m, cls, x, y)
C = mel.connect_material_expressions

tex = E(unreal.MaterialExpressionTextureSampleParameter2D, -1200, 0)
tex.set_editor_property('parameter_name', 'Diffuse')
tex.set_editor_property('texture', unreal.load_asset(f'{D}/Ch38_1001_Diffuse'))
nrm = E(unreal.MaterialExpressionTextureSample, -400, 400)
nrm.set_editor_property('texture', unreal.load_asset(f'{D}/Ch38_1001_Normal'))
nrm.set_editor_property('sampler_type', unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
team = E(unreal.MaterialExpressionVectorParameter, -600, -300)
team.set_editor_property('parameter_name', 'TeamColor')
team.set_editor_property('default_value', unreal.LinearColor(1, 1, 1, 1))

def mask(ch, x, y):
    e = E(unreal.MaterialExpressionComponentMask, x, y)
    for c in 'rgba': e.set_editor_property(c, c == ch)
    C(tex, 'RGB', e, ''); return e
r, g, b = mask('r', -1000, -100), mask('g', -1000, 0), mask('b', -1000, 100)
mx1 = E(unreal.MaterialExpressionMax, -850, -60); C(r, '', mx1, 'A'); C(g, '', mx1, 'B')
mx  = E(unreal.MaterialExpressionMax, -700, -60); C(mx1, '', mx, 'A'); C(b, '', mx, 'B')
mn1 = E(unreal.MaterialExpressionMin, -850, 80);  C(r, '', mn1, 'A'); C(g, '', mn1, 'B')
mn  = E(unreal.MaterialExpressionMin, -700, 80);  C(mn1, '', mn, 'A'); C(b, '', mn, 'B')
def const(v, x, y):
    e = E(unreal.MaterialExpressionConstant, x, y); e.set_editor_property('r', v); return e
# brightness term: saturate((min - 0.20) * 4)
sub = E(unreal.MaterialExpressionSubtract, -550, 80); C(mn, '', sub, 'A'); C(const(0.20, -700, 180), '', sub, 'B')
mb  = E(unreal.MaterialExpressionMultiply, -420, 80); C(sub, '', mb, 'A'); C(const(4.0, -550, 180), '', mb, 'B')
sb  = E(unreal.MaterialExpressionSaturate, -300, 80); C(mb, '', sb, '')
# low-saturation term: saturate(1 - (max - min) * 5)
sat = E(unreal.MaterialExpressionSubtract, -550, -60); C(mx, '', sat, 'A'); C(mn, '', sat, 'B')
ms  = E(unreal.MaterialExpressionMultiply, -420, -60); C(sat, '', ms, 'A'); C(const(5.0, -550, -160), '', ms, 'B')
om  = E(unreal.MaterialExpressionOneMinus, -300, -60); C(ms, '', om, '')
ss  = E(unreal.MaterialExpressionSaturate, -200, -60); C(om, '', ss, '')
kit0 = E(unreal.MaterialExpressionMultiply, -150, 0); C(ss, '', kit0, 'A'); C(sb, '', kit0, 'B')
# texture alpha = 'tintable' (0 on painted numbers so they stay white)
kit = E(unreal.MaterialExpressionMultiply, -50, 0); C(kit0, '', kit, 'A'); C(tex, 'A', kit, 'B')
lw = E(unreal.MaterialExpressionConstant3Vector, -900, -350)
lw.set_editor_property('constant', unreal.LinearColor(0.2126, 0.7152, 0.0722, 1))
lum = E(unreal.MaterialExpressionDotProduct, -700, -300); C(tex, 'RGB', lum, 'A'); C(lw, '', lum, 'B')
lum2 = E(unreal.MaterialExpressionMultiply, -550, -300); C(lum, '', lum2, 'A'); C(const(1.3, -700, -420), '', lum2, 'B')
tint = E(unreal.MaterialExpressionMultiply, -300, -250); C(lum2, '', tint, 'A'); C(team, '', tint, 'B')
# UseAlphaMask=1: texture alpha is an exact painted shirt mask (numbered bib kits)
use_a = E(unreal.MaterialExpressionScalarParameter, -200, 200)
use_a.set_editor_property('parameter_name', 'UseAlphaMask'); use_a.set_editor_property('default_value', 0.0)
ksel = E(unreal.MaterialExpressionLinearInterpolate, 0, 100); C(kit, '', ksel, 'A'); C(tex, 'A', ksel, 'B'); C(use_a, '', ksel, 'Alpha')
lerp = E(unreal.MaterialExpressionLinearInterpolate, 50, -100)
C(tex, 'RGB', lerp, 'A'); C(tint, '', lerp, 'B'); C(ksel, '', lerp, 'Alpha')
mel.connect_material_property(lerp, '', unreal.MaterialProperty.MP_BASE_COLOR)
mel.connect_material_property(nrm, 'RGB', unreal.MaterialProperty.MP_NORMAL)
mel.connect_material_property(const(0.75, -100, 300), '', unreal.MaterialProperty.MP_ROUGHNESS)
mel.recompile_material(m); unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)

# number textures (numbers painted on the shirt surface, see M4/paint_jersey_numbers.py)
KITS = f'{PROJECT_ROOT}/Reconstruction/export/kits'
tasks = []
for n in range(1, 6):
    t = unreal.AssetImportTask(); t.filename = f'{KITS}/Ch38_Diffuse_N{n}.png'
    t.destination_path = f'{D}/Numbers'; t.destination_name = f'T_Ch38_Diffuse_N{n}'
    t.automated = True; t.save = True; t.replace_existing = True; tasks.append(t)
tools.import_asset_tasks(tasks)
TEAM = {'Red': (0.34, 0.06, 0.06), 'Blue': (0.002, 0.13, 0.27)}   # bib colours matched to the video under scene lighting
for team, col in TEAM.items():
    for n in range(1, 6):
        name = f'MI_Ch38_{team}_{n}'; p = f'{D}/Numbers/{name}'
        mi = unreal.load_asset(p) if unreal.EditorAssetLibrary.does_asset_exist(p) else \
             tools.create_asset(name, f'{D}/Numbers', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        mel.set_material_instance_parent(mi, m)
        mel.set_material_instance_vector_parameter_value(mi, 'TeamColor', unreal.LinearColor(*col, 1.0))
        mel.set_material_instance_scalar_parameter_value(mi, 'UseAlphaMask', 1.0)
        mel.set_material_instance_texture_parameter_value(mi, 'Diffuse', unreal.load_asset(f'{D}/Numbers/T_Ch38_Diffuse_N{n}'))
        unreal.EditorAssetLibrary.save_asset(p, only_if_is_dirty=False)
print('team kit materials ready')
