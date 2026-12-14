"""M_KP_Overlay: unlit translucent material driven by vertex colour (rgb glow, a = opacity)
for the killer-pass overlays drawn by AKillerPassDirector's procedural mesh."""
import unreal
PATH, NAME = '/Game/KillerPass', 'M_KP_Overlay'
L = unreal.MaterialEditingLibrary
full = f'{PATH}/{NAME}'
if unreal.EditorAssetLibrary.does_asset_exist(full):
    m = unreal.load_asset(full)
else:
    m = unreal.AssetToolsHelpers.get_asset_tools().create_asset(NAME, PATH, unreal.Material, unreal.MaterialFactoryNew())
m.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT)
m.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
m.set_editor_property('two_sided', True)
L.delete_all_material_expressions(m)
vc = L.create_material_expression(m, unreal.MaterialExpressionVertexColor, -600, 0)
mul = L.create_material_expression(m, unreal.MaterialExpressionMultiply, -300, 0); mul.set_editor_property('const_b', 3.5)  # glow
L.connect_material_expressions(vc, '', mul, 'A')   # first output = RGB
L.connect_material_property(mul, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
L.connect_material_property(vc, 'A', unreal.MaterialProperty.MP_OPACITY)
L.recompile_material(m)
unreal.EditorAssetLibrary.save_asset(full, only_if_is_dirty=False)
print('ok', full)
