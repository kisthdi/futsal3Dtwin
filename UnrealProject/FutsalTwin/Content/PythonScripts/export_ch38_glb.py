"""Export the Ch38 skeletal mesh (bind pose + skeleton) to glTF binary for the web app (App/assets/ch38.glb).
Run: UnrealEditor-Cmd <uproject> -run=pythonscript -script=<this> -EnablePlugins=GLTFExporter -unattended"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal
OUT = f'{PROJECT_ROOT}/App/assets/ch38.glb'
mesh = unreal.load_asset('/Game/Characters/Ch38/Ch38_nonPBR')
opt = unreal.GLTFExportOptions()
for k, v in (('export_uniform_scale', 0.01), ('export_vertex_skin_weights', True), ('export_lights', False), ('export_cameras', False),
             ('export_animation_sequences', False), ('export_level_sequences', False), ('bake_material_inputs', unreal.GLTFMaterialBakeMode.DISABLED)):
    try: opt.set_editor_property(k, v)
    except Exception as e: unreal.log_warning(f'opt {k}: {e}')
res = unreal.GLTFExporter.export_to_gltf(mesh, OUT, opt, set())
open(OUT + '.log', 'w').write(repr(res))
unreal.SystemLibrary.quit_editor()
