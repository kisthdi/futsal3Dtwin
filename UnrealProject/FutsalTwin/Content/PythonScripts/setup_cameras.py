"""Cameras for L_Match:
  MainCam      regular broadcast camera (rectilinear, ~20 mm) - default view
  VideoCam     calibrated position of the real camera (kept as an option)
  POV_<J>      first-person camera per player, attached to the Head bone
  CameraDirector  switches the Play view: M, V, 1-5 Blue, 6-0 Red, Tab."""
import unreal, math
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
A = {a.get_actor_label(): a for a in eas.get_all_level_actors()}
MR = unreal.MathLibrary

def cine(label, loc, rot, focal):
    cam = A.get(label)
    if cam is None:
        cam = eas.spawn_actor_from_class(unreal.CineCameraActor, loc)
    cam.set_actor_label(label); A[label] = cam
    if cam.get_attach_parent_actor() is None: cam.set_actor_location_and_rotation(loc, rot, False, False)
    cc = cam.get_cine_camera_component()
    fb = cc.get_editor_property('filmback'); fb.set_editor_property('sensor_width', 36.0); fb.set_editor_property('sensor_height', 20.25)
    cc.set_editor_property('filmback', fb); cc.set_editor_property('current_focal_length', focal)
    fs = cc.get_editor_property('focus_settings'); fs.set_editor_property('focus_method', unreal.CameraFocusMethod.DISABLE)
    cc.set_editor_property('focus_settings', fs)
    return cam

def tag(cam, name):
    cam.tags = [unreal.Name('FutsalCam'), unreal.Name(name)]

# Broadcast camera: high behind the near sideline, aimed at the centre spot.
loc = unreal.Vector(0, 2200, 1300)
main = cine('MainCam', loc, MR.find_look_at_rotation(loc, unreal.Vector(0, 0, 0)), 20.0)
main.set_actor_location_and_rotation(loc, MR.find_look_at_rotation(loc, unreal.Vector(0, 0, 0)), False, False)
tag(main, 'Main')
if 'VideoCam' in A: tag(A['VideoCam'], 'Video')

# Player POV cameras on the Head bone, positioned from the rest pose.
skel = unreal.load_asset('/Game/Characters/Ch38/Ch38_nonPBR_Skeleton')
pose = skel.get_reference_pose()
head_T = pose.get_bone_pose('Head', unreal.AnimPoseSpaces.WORLD)
lt = pose.get_bone_pose('LeftToeBase', unreal.AnimPoseSpaces.WORLD).translation
lf = pose.get_bone_pose('LeftFoot', unreal.AnimPoseSpaces.WORLD).translation
fwd = unreal.Vector(lt.x - lf.x, lt.y - lf.y, 0.0); fwd = fwd.normal()
up = unreal.Vector(0, 0, 1)
eye = head_T.translation + fwd * 16.0 + up * 9.0
cam_T = unreal.Transform(eye, MR.make_rot_from_xz(fwd, up), unreal.Vector(1, 1, 1))
rel = cam_T.make_relative(head_T)
n = 0
for lab, a in list(A.items()):
    if not lab.startswith('SMPL_Player_'): continue
    j = lab.split('_')[-1]
    cam = cine(f'POV_{j}', unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0), 18.0)
    cam.attach_to_component(a.skeletal_mesh_component, 'Head', unreal.AttachmentRule.KEEP_RELATIVE,
                            unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE, False)
    cam.root_component.set_relative_transform(rel, False, False)
    tag(cam, f'POV_{j}'); n += 1

# Camera director actor
d = A.get('CameraDirector')
if d is None: d = eas.spawn_actor_from_class(unreal.FutsalCameraDirector, unreal.Vector(0, 0, 0))
d.set_actor_label('CameraDirector')

# Play: director owns the camera (disable sequence camera cuts).
lsa = A.get('LSA_Q01') or A.get('LSA_Q01_clip')
ps = lsa.get_editor_property('playback_settings'); ps.set_editor_property('disable_camera_cuts', True)
lsa.set_editor_property('playback_settings', ps)

# Sequencer: default camera cut -> MainCam for both sequences.
for sp in ['/Game/Sequences/LS_Q01_clip', '/Game/Sequences/LS_Q01_full']:
    seq = unreal.load_asset(sp); N = seq.get_playback_end()
    for tr in list(seq.get_tracks()):
        if isinstance(tr, unreal.MovieSceneCameraCutTrack): seq.remove_track(tr)
    for b in list(seq.get_bindings()):
        if str(b.get_display_name()) in ('VideoCam', 'MainCam'): b.remove()
    cb = seq.add_possessable(main)
    cut = seq.add_track(unreal.MovieSceneCameraCutTrack); cs = cut.add_section(); cs.set_range(0, N)
    cs.set_camera_binding_id(unreal.MovieSceneSequenceExtensions.get_portable_binding_id(seq, seq, cb))
    unreal.EditorAssetLibrary.save_asset(sp, only_if_is_dirty=False)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print(f'MainCam + VideoCam + {n} POV cameras + CameraDirector ready; rel eye offset {rel.translation}')
