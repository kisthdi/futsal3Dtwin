"""Add 'VideoCam' (CineCamera at the calibrated broadcast-camera pose) and make
it the camera cut of LS_Q01_clip, so Play / Sequencer show the video's viewpoint."""
import os
PROJECT_ROOT = os.environ.get('FUTSAL_PROJECT', os.getcwd())   # project folder (data, exports)
import unreal, json, math
PROJ = PROJECT_ROOT
c = json.load(open(f'{PROJ}/Reconstruction/calib/664481WE_iso.json'))
R, t = c['R'], c['t']
Cw = [-(R[0][i]*t[0] + R[1][i]*t[1] + R[2][i]*t[2]) for i in range(3)]          # -R^T t
fw = [R[2][i] for i in range(3)]                                                   # R^T [0,0,1]
loc = unreal.Vector(Cw[0]*100, -Cw[1]*100, Cw[2]*100)
yaw = math.degrees(math.atan2(-fw[1], fw[0])); pitch = math.degrees(math.asin(fw[2]))
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
cam = next((a for a in eas.get_all_level_actors() if a.get_actor_label() == 'VideoCam'), None)
if cam is None:
    cam = eas.spawn_actor_from_class(unreal.CineCameraActor, loc); cam.set_actor_label('VideoCam')
cam.set_actor_location_and_rotation(loc, unreal.Rotator(roll=0.0, pitch=pitch, yaw=yaw), False, False)
cc = cam.get_cine_camera_component()
fb = cc.get_editor_property('filmback'); fb.set_editor_property('sensor_width', 36.0); fb.set_editor_property('sensor_height', 20.25)
cc.set_editor_property('filmback', fb)
cc.set_editor_property('current_focal_length', 10.4)          # ~120 deg horizontal FOV (fisheye approx.)
fs = cc.get_editor_property('focus_settings'); fs.set_editor_property('focus_method', unreal.CameraFocusMethod.DISABLE)
cc.set_editor_property('focus_settings', fs)
seq = unreal.load_asset('/Game/Sequences/LS_Q01_clip')
for tr in list(seq.get_tracks()):
    if isinstance(tr, unreal.MovieSceneCameraCutTrack): seq.remove_track(tr)
for b in list(seq.get_bindings()):
    if str(b.get_display_name()) == 'VideoCam': b.remove()
bind = seq.add_possessable(cam)
cut = seq.add_track(unreal.MovieSceneCameraCutTrack)
sec = cut.add_section(); sec.set_range(0, 181)
sec.set_camera_binding_id(seq.get_binding_id(bind) if hasattr(seq, 'get_binding_id') else unreal.MovieSceneSequenceExtensions.get_portable_binding_id(seq, seq, bind))
unreal.EditorAssetLibrary.save_asset('/Game/Sequences/LS_Q01_clip', only_if_is_dirty=False)
unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
print(f'VideoCam at {loc} yaw={yaw:.1f} pitch={pitch:.1f}; camera cut set')
