import unreal
import os
FR = int(os.environ.get('SNAP_FR', '90'))
w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
unreal.SystemLibrary.execute_console_command(w, 't.IdleWhenNotForeground 0')
seq = unreal.load_asset(os.environ.get('SNAP_SEQ', '/Game/Sequences/LS_Q01_clip'))
LSE = unreal.LevelSequenceEditorBlueprintLibrary
if LSE.get_current_level_sequence() != seq:
    LSE.close_level_sequence(); LSE.open_level_sequence(seq)
LSE.set_current_time(FR); LSE.refresh_current_level_sequence()
A = {a.get_actor_label(): a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()}
cam, cap = A[os.environ.get('SNAP_CAM', 'VideoCam')], A['ClaudeCapture']
cap.set_actor_location_and_rotation(cam.get_actor_location(), cam.get_actor_rotation(), False, False)
cc = cap.capture_component2d
import math
ccam = cam.get_cine_camera_component()
cc.set_editor_property('fov_angle', math.degrees(2*math.atan(ccam.get_editor_property('filmback').sensor_width/2/ccam.get_editor_property('current_focal_length'))))
cc.set_editor_property('post_process_settings', A['PP_Volume'].get_editor_property('settings')); cc.set_editor_property('post_process_blend_weight', 1.0)
flags = [unreal.EngineShowFlagsSetting(show_flag_name=n, enabled=True) for n in ('EyeAdaptation', 'PostProcessing', 'Tonemapper')]
cc.set_editor_property('show_flag_settings', flags)
rt = unreal.RenderingLibrary.create_render_target2d(w, 1920, 1080, unreal.TextureRenderTargetFormat.RTF_RGBA8)
cc.set_editor_property('texture_target', rt); cc.set_editor_property('capture_source', unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
camname = os.environ.get('SNAP_CAM', 'VideoCam')
cc.clear_hidden_components()
if camname.startswith('POV_'): cc.hide_actor_components(A['SMPL_Player_' + camname[4:]])
cc.capture_scene(); unreal.RenderingLibrary.read_render_target_pixel(w, rt, 1, 1)
unreal.RenderingLibrary.export_render_target(w, rt, '/tmp', 'ue_cap')
print('snap frame', FR)
