"""Export the Ch38 skeletal mesh to FBX (App/assets/ch38.fbx); Blender turns it into ch38.glb for the web app."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal
OUT = f'{PROJECT_ROOT}/App/assets/ch38.fbx'
t = unreal.AssetExportTask()
t.object = unreal.load_asset('/Game/Characters/Ch38/Ch38_nonPBR'); t.filename = OUT
t.automated = True; t.prompt = False; t.replace_identical = True
o = unreal.FbxExportOption(); o.set_editor_property('ascii', False); o.set_editor_property('export_morph_targets', False)
t.options = o
ok = unreal.Exporter.run_asset_export_task(t)
open(OUT + '.log', 'w').write(f'ok={ok}')
