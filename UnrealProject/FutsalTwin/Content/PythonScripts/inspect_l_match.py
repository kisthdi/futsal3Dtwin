"""Dump L_Match state: all actors, their labels, transforms, skeletal mesh
and animation setup, and world extents. Writes to /tmp/ue_l_match_state.txt
so we can read it back outside the editor and diagnose.
"""
import unreal, os

OUT = '/tmp/ue_l_match_state.txt'
lines = []
def w(s=''): lines.append(str(s))

editor = unreal.EditorLevelLibrary
world = editor.get_editor_world()
w(f'current world: {world.get_path_name()}')
w(f'expected:      /Game/Maps/L_Match.L_Match')
w('')

# List every actor in the level
actors = editor.get_all_level_actors()
w(f'total actors: {len(actors)}')
w('-' * 60)
for a in sorted(actors, key=lambda x: x.get_actor_label()):
    label = a.get_actor_label()
    cls = a.get_class().get_name()
    loc = a.get_actor_location()
    rot = a.get_actor_rotation()
    w(f'{label:40s}  class={cls:35s}  loc=({loc.x:8.1f},{loc.y:8.1f},{loc.z:8.1f})  yaw={rot.yaw:6.1f}')

# For every SkeletalMeshActor, dump anim setup
w('')
w('SKELETAL MESH ACTORS — anim setup')
w('-' * 60)
for a in actors:
    if not isinstance(a, unreal.SkeletalMeshActor):
        continue
    label = a.get_actor_label()
    comp = a.skeletal_mesh_component
    mesh = comp.get_skeletal_mesh_asset() if hasattr(comp, 'get_skeletal_mesh_asset') else comp.skeletal_mesh
    mesh_path = mesh.get_path_name() if mesh else '(none)'
    anim_mode = comp.get_editor_property('animation_mode') if hasattr(comp, 'get_editor_property') else 'n/a'
    anim_asset = None
    try:
        anim_asset = comp.get_anim_instance().get_class().get_name() if comp.get_anim_instance() else None
    except Exception:
        pass
    single = None
    try:
        single = comp.animation_data.anim_to_play if hasattr(comp, 'animation_data') else None
    except Exception:
        pass
    single_path = single.get_path_name() if single else '(none)'
    w(f'{label}')
    w(f'   mesh: {mesh_path}')
    w(f'   anim_mode: {anim_mode}')
    w(f'   single_anim: {single_path}')
    w(f'   anim_instance: {anim_asset}')

# Also check: do our expected clip anims exist?
w('')
w('CLIP ANIM ASSETS in /Game/SMPL/Anim/')
w('-' * 60)
lib = unreal.EditorAssetLibrary
for j in ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']:
    for name in [f'{j}_Q01', f'{j}_Q01_clip']:
        p = f'/Game/SMPL/Anim/{name}'
        exists = lib.does_asset_exist(p)
        n_frames = ''
        if exists:
            a = unreal.load_asset(p)
            try:
                nf = a.get_editor_property('number_of_sampled_frames')
                n_frames = f'  frames={nf}'
            except Exception:
                pass
        w(f'  {p:40s}  exists={exists}{n_frames}')

with open(OUT, 'w') as f:
    f.write('\n'.join(lines) + '\n')
print(f'wrote {OUT}  ({len(lines)} lines)')
