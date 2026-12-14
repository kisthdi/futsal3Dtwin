"""
Run this INSIDE the UE editor from Window > Python Console (or execpython on cmd).

Reads per-jersey SMPL quaternion CSVs (produced by
M4/export_bone_quats.py) and bakes a UAnimSequence per jersey onto the SMPL
skeleton asset. Those AnimSequences then feed the IK Retargeter that maps
SMPL -> Manny bones.

Prerequisites (do these once, in the editor):
    1. Import the SMPL FBX (mesh + skeleton) into /Game/SMPL/. That gives you
       a Skeleton asset (e.g. /Game/SMPL/SMPL_Skeleton).
    2. Set SKELETON_PATH below to that asset path.
    3. The SMPL bone names must match SMPL_BONE_NAMES below (24 bones,
       standard SMPL joint order). If your FBX names differ, edit BONE_ALIAS.

CSV location:
    <project>/Reconstruction/export/664481WE_Q01/pose_bones/<JERSEY>.csv
Columns per frame: frame, t_s, present, pelvis_x/y/z, root_yaw,
                   j00_qw, j00_qx, j00_qy, j00_qz, ..., j23_qw..j23_qz.
Quaternions are PELVIS-RELATIVE in SMPL frame (w, x, y, z).

Outputs:
    /Game/SMPL/Anim/<JERSEY>_Q01
"""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal
import csv
import os

SUFFIX        = '_clip'   # '' for full quarter, '_clip' for the 6-sec preview
# SMPL joint quat → Meshcapade bone local quat. Try each variant to see which
# gives natural human bends. Set with:
#   os.environ['QUAT_MODE'] = 'A'    (default: full conjugate)
#   os.environ['QUAT_MODE'] = 'B'    (raw SMPL, no conjugate)
#   os.environ['QUAT_MODE'] = 'C'    (flip x only)
#   os.environ['QUAT_MODE'] = 'D'    (flip y only)
#   os.environ['QUAT_MODE'] = 'E'    (flip z only)
QUAT_MODE     = os.environ.get('QUAT_MODE', 'A')
CSV_DIR       = f'{PROJECT_ROOT}/Reconstruction/export/664481WE_Q01/pose_bones{SUFFIX}'
# Meshcapade plugin ships the SMPL skeleton + mesh at /Meshcapade/...
SKELETON_PATH = '/Meshcapade/Meshes/SK_Meshcapade_glb'
OUT_DIR       = '/Game/SMPL/Anim'
ANIM_SUFFIX   = SUFFIX
FPS           = 30.0
JERSEYS       = ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']

# Standard SMPL 24-joint names, index 0..23.
SMPL_BONE_NAMES = [
    'pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2',
    'left_ankle','right_ankle','spine3','left_foot','right_foot','neck',
    'left_collar','right_collar','head','left_shoulder','right_shoulder',
    'left_elbow','right_elbow','left_wrist','right_wrist','left_hand','right_hand',
]
# Meshcapade's SMPL FBX skeleton uses UE-Mannequin bone naming instead of the
# standard SMPL joint names, so we remap here.
BONE_ALIAS = {
    'pelvis':         'pelvis',
    'left_hip':       'thigh_l',
    'right_hip':      'thigh_r',
    'spine1':         'spine_01',
    'left_knee':      'calf_l',
    'right_knee':     'calf_r',
    'spine2':         'spine_02',
    'left_ankle':     'foot_l',
    'right_ankle':    'foot_r',
    'spine3':         'spine_03',
    'left_foot':      'ball_l',
    'right_foot':     'ball_r',
    'neck':           'neck_01',
    'left_collar':    'clavicle_l',
    'right_collar':   'clavicle_r',
    'head':           'head',
    'left_shoulder':  'upperarm_l',
    'right_shoulder': 'upperarm_r',
    'left_elbow':     'lowerarm_l',
    'right_elbow':    'lowerarm_r',
    'left_wrist':     'hand_l',
    'right_wrist':    'hand_r',
    'left_hand':      None,   # Manny finger group not driven
    'right_hand':     None,
}


def load_rows(csv_path):
    rows = []
    with open(csv_path, newline='') as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if int(r['present']) == 0:
                # Skip missing frames; consumer will hold last valid pose.
                continue
            frame = int(r['frame'])
            pelvis = (float(r['pelvis_x']), float(r['pelvis_y']),
                      float(r['pelvis_z']))
            quats = []
            for k in range(24):
                w = float(r[f'j{k:02d}_qw'])
                x = float(r[f'j{k:02d}_qx'])
                y = float(r[f'j{k:02d}_qy'])
                z = float(r[f'j{k:02d}_qz'])
                if   QUAT_MODE == 'A': quats.append(unreal.Quat(-x, -y, -z, w))
                elif QUAT_MODE == 'B': quats.append(unreal.Quat( x,  y,  z, w))
                elif QUAT_MODE == 'C': quats.append(unreal.Quat(-x,  y,  z, w))
                elif QUAT_MODE == 'D': quats.append(unreal.Quat( x, -y,  z, w))
                elif QUAT_MODE == 'E': quats.append(unreal.Quat( x,  y, -z, w))
                else: quats.append(unreal.Quat(-x, -y, -z, w))
            rows.append((frame, pelvis, quats))
    return rows


# SMPL joint index -> parent SMPL joint index (root -> -1).
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
                16, 17, 18, 19, 20, 21]


def build_bone_tables(skeleton):
    """Precompute per-bone lookup tables for the driven Meshcapade bones.

    Returns:
      driven          : [(smpl_idx, meshcapade_bone_name)]  in tree order
      mc_parent       : {mc_bone: parent_mc_bone or None (for root of chain)}
      rest_local_t    : {mc_bone: unreal.Vector(local translation)}
      rest_comp_rot   : {mc_bone: unreal.Quat(component rotation at rest)}
      root_comp_rot   : unreal.Quat — component rotation of the bone above pelvis
                                        (needed because pelvis's parent is undriven).
    """
    pose = skeleton.get_reference_pose()
    driven = [(k, BONE_ALIAS.get(name)) for k, name in enumerate(SMPL_BONE_NAMES)
              if BONE_ALIAS.get(name) is not None]

    mc_parent = {}
    for k, mc_name in driven:
        p_idx = SMPL_PARENTS[k]
        if p_idx < 0:
            mc_parent[mc_name] = None
        else:
            mc_parent[mc_name] = BONE_ALIAS.get(SMPL_BONE_NAMES[p_idx])

    rest_local_t  = {}
    rest_comp_rot = {}
    for _, mc_name in driven:
        loc = pose.get_bone_pose(mc_name, unreal.AnimPoseSpaces.LOCAL)
        wor = pose.get_bone_pose(mc_name, unreal.AnimPoseSpaces.WORLD)
        rest_local_t[mc_name]  = loc.translation
        rest_comp_rot[mc_name] = wor.rotation

    # Pelvis's parent in Meshcapade is 'root' (undriven). Its component rotation
    # is needed to derive pelvis's local rotation at pose time.
    try:
        root_comp_rot = pose.get_bone_pose('root', unreal.AnimPoseSpaces.WORLD).rotation
    except Exception:
        root_comp_rot = unreal.Quat(0, 0, 0, 1)

    return driven, mc_parent, rest_local_t, rest_comp_rot, root_comp_rot


def make_anim_for_jersey(skeleton, jersey, rows):
    asset_name = f'{jersey}_Q01{ANIM_SUFFIX}'
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    stale = f'{OUT_DIR}/{asset_name}'
    if unreal.EditorAssetLibrary.does_asset_exist(stale):
        unreal.EditorAssetLibrary.delete_asset(stale)
    factory = unreal.AnimSequenceFactory()
    factory.set_editor_property('target_skeleton', skeleton)
    anim = tools.create_asset(asset_name=asset_name,
                              package_path=OUT_DIR,
                              asset_class=unreal.AnimSequence,
                              factory=factory)

    controller = anim.controller
    controller.open_bracket(unreal.Text('bake_smpl_poses'))
    frames = [r[0] for r in rows]
    fmin, fmax = frames[0], frames[-1]
    total_frames = fmax - fmin + 1
    controller.set_frame_rate(unreal.FrameRate(int(FPS), 1))
    controller.set_number_of_frames(unreal.FrameNumber(total_frames))

    driven, mc_parent, rest_local_t, rest_comp_rot, root_comp_rot = \
        build_bone_tables(skeleton)

    # Preallocate per-bone key arrays.
    rot_keys   = {n: [unreal.Quat(0, 0, 0, 1)] * total_frames for _, n in driven}
    pos_keys   = {n: [rest_local_t[n]] * total_frames         for _, n in driven}
    scale_keys = {n: [unreal.Vector(1, 1, 1)] * total_frames  for _, n in driven}

    for _, mc_name in driven:
        controller.add_bone_curve(mc_name)

    # Per-frame FK: compute Meshcapade local rotation that makes the bone's
    # world orientation match what SMPL predicted.
    #   target_comp[k]  = SMPL_comp[k] * rest_comp[k]      (world delta = SMPL_comp[k])
    #   target_local[k] = Inv(target_comp[parent]) * target_comp[k]
    for (frame, pelvis_pos, quats) in rows:
        idx = frame - fmin

        target_comp = {}
        for k, mc_name in driven:
            target_comp[mc_name] = quats[k] * rest_comp_rot[mc_name]

        # Meshcapade's left-arm chain has mirrored bone axes vs the right —
        # apply an X-flip only on those bones. Adjust here if a different axis
        # (Y or Z) turns out to be the mirrored one.
        LEFT_MIRROR = {'upperarm_l', 'lowerarm_l', 'hand_l'}
        for k, mc_name in driven:
            parent_name = mc_parent[mc_name]
            parent_comp = root_comp_rot if parent_name is None \
                          else target_comp[parent_name]
            pc = parent_comp
            parent_inv = unreal.Quat(-pc.x, -pc.y, -pc.z, pc.w)
            local = parent_inv * target_comp[mc_name]
            if mc_name in LEFT_MIRROR:
                local = unreal.Quat(-local.x, local.y, local.z, local.w)
            rot_keys[mc_name][idx] = local

        # Pelvis world translation (meters -> cm, Y flipped for LH).
        pos_keys['pelvis'][idx] = unreal.Vector(pelvis_pos[0] * 100.0,
                                                -pelvis_pos[1] * 100.0,
                                                pelvis_pos[2] * 100.0)

    for _, mc_name in driven:
        controller.set_bone_track_keys(mc_name, pos_keys[mc_name],
                                       rot_keys[mc_name], scale_keys[mc_name])
    controller.close_bracket()
    unreal.EditorAssetLibrary.save_asset(anim.get_path_name())
    unreal.log(f'wrote {anim.get_path_name()}  frames={total_frames}')


def main():
    skeleton = unreal.load_asset(SKELETON_PATH)
    if skeleton is None:
        unreal.log_error(f'SMPL skeleton not found at {SKELETON_PATH}. '
                         'Import the SMPL FBX first.')
        return
    if not unreal.EditorAssetLibrary.does_directory_exist(OUT_DIR):
        unreal.EditorAssetLibrary.make_directory(OUT_DIR)
    failures = []
    log_lines = []
    for j in JERSEYS:
        csv_path = os.path.join(CSV_DIR, f'{j}.csv')
        if not os.path.exists(csv_path):
            unreal.log_warning(f'missing {csv_path}')
            failures.append((j, 'csv missing'))
            log_lines.append(f'{j}: csv missing at {csv_path}')
            continue
        try:
            rows = load_rows(csv_path)
            unreal.log(f'{j}: {len(rows)} present frames')
            make_anim_for_jersey(skeleton, j, rows)
            log_lines.append(f'{j}: OK ({len(rows)} rows)')
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            unreal.log_error(f'{j}: FAILED — {type(e).__name__}: {e}')
            unreal.log_error(tb)
            failures.append((j, str(e)))
            log_lines.append(f'{j}: FAILED {type(e).__name__}: {e}\n{tb}')
    if failures:
        unreal.log_warning(f'summary: {len(failures)} failed of {len(JERSEYS)}: {failures}')
    with open('/tmp/ue_bake_log.txt', 'w') as f:
        f.write('\n'.join(log_lines) + '\n')


if __name__ == '__main__':
    main()
