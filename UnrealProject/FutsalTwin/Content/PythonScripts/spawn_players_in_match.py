"""Spawn 10 Meshcapade characters into L_Match, one per jersey, each playing
its baked Q01 AnimSequence. Actor transform is identity because the anim's
pelvis position + yaw is already baked in (meters converted to cm; MHR yaw
into pelvis quat).

Run from the UE Python Console after loading L_Match:
    exec(open(r'.../spawn_players_in_match.py').read())

The Meshcapade skeletal mesh directly consumes our anims (no retargeter).
"""
import unreal

MAP_PATH  = '/Game/Maps/L_Match'
MESH_PATH = globals().get('MESH_OVERRIDE', '/Meshcapade/Meshes/SKM_meshcapade_glb')
ANIM_DIR  = '/Game/SMPL/Anim'
ANIM_SUFFIX = globals().get('SUFFIX_OVERRIDE', '_clip')   # '' to play the whole quarter
JERSEYS   = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']

TEAM_COLORS = {
    'R': unreal.LinearColor(0.86, 0.16, 0.16, 1.0),
    'B': unreal.LinearColor(0.16, 0.35, 0.86, 1.0),
}

def spawn_players():
    # Load L_Match if not already open.
    editor_util = unreal.EditorLevelLibrary
    if not unreal.EditorAssetLibrary.does_asset_exist(MAP_PATH):
        unreal.log_error(f'{MAP_PATH} not found')
        return
    cur_world = editor_util.get_editor_world()
    if cur_world.get_path_name() != f'{MAP_PATH}.L_Match':
        editor_util.load_level(MAP_PATH)

    mesh = unreal.load_asset(MESH_PATH)
    if mesh is None:
        unreal.log_error(f'Meshcapade mesh not found at {MESH_PATH}')
        return

    # Wipe every SkeletalMeshActor already in the level so we don't stack
    # duplicates on re-runs and don't leave stale characters behind from
    # earlier scripts (e.g. build_replay capsule replacements).
    wiped = 0
    for a in list(editor_util.get_all_level_actors()):
        if isinstance(a, unreal.SkeletalMeshActor):
            editor_util.destroy_actor(a); wiped += 1
    unreal.log(f'wiped {wiped} existing skeletal mesh actors')

    spawned = []; skipped = []
    for jersey in JERSEYS:
        anim_path = f'{ANIM_DIR}/{jersey}_Q01{ANIM_SUFFIX}'
        if not unreal.EditorAssetLibrary.does_asset_exist(anim_path):
            unreal.log_warning(f'anim missing, SKIPPING spawn: {anim_path}')
            skipped.append(jersey)
            continue
        anim = unreal.load_asset(anim_path)
        actor = editor_util.spawn_actor_from_class(
            unreal.SkeletalMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
        actor.set_actor_label(f'SMPL_Player_{jersey}')
        comp = actor.skeletal_mesh_component
        comp.set_skeletal_mesh(mesh)
        # UE 5.5: to make single-node preview animation actually stick,
        # modify the animation_data struct in place, then set the mode.
        comp.set_editor_property(
            'animation_mode', unreal.AnimationMode.ANIMATION_SINGLE_NODE)
        data = comp.get_editor_property('animation_data')
        data.anim_to_play = anim
        data.saved_looping = True
        data.saved_playing = True
        data.saved_play_rate = 1.0
        data.saved_position = 0.0
        comp.set_editor_property('animation_data', data)
        try:
            comp.initialize_animation()
        except Exception:
            pass
        # Team kits: Ch38 gets persistent red/blue kit instances; others keep their material.
        kit = f"/Game/Characters/Ch38/Numbers/MI_Ch38_{'Red' if jersey[0] == 'R' else 'Blue'}_{jersey[1:]}"
        if 'Ch38' in MESH_PATH and unreal.EditorAssetLibrary.does_asset_exist(kit):
            comp.set_material(0, unreal.load_asset(kit))
        spawned.append(jersey)

    unreal.log(f'spawned {len(spawned)} players: {spawned}')
    if skipped:
        unreal.log_warning(f'SKIPPED (no anim baked yet): {skipped}')
    editor_util.save_current_level()

spawn_players()
