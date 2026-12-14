import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=f'{PROJECT_ROOT}/Ch38_nonPBR.fbx')
dg = bpy.context.evaluated_depsgraph_get()
print('objects:', [(o.name, o.type) for o in bpy.data.objects])
out = {}
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    ev = o.evaluated_get(dg); me = ev.to_mesh(); me.calc_loop_triangles()
    uv = me.uv_layers.active.data; M = o.matrix_world
    V = [M @ v.co for v in me.vertices]
    out[o.name] = {'uv': [[list(uv[l].uv) for l in t.loops] for t in me.loop_triangles],
                   'xyz': [[list(V[i]) for i in t.vertices] for t in me.loop_triangles]}
    print(o.name, len(me.loop_triangles), 'tris')
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
out['bones'] = {b.name.split(':')[-1]: list(arm.matrix_world @ b.head_local) for b in arm.data.bones}
json.dump(out, open(f'{PROJECT_ROOT}/Reconstruction/cache/kit/ch38_geom.json', 'w'))
