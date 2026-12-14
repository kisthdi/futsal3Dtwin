"""Close-up render of one player's upper body. Env: SNAP_SEQ, SNAP_FR, SNAP_PLAYER (e.g. B3),
SNAP_ANGLE (deg around the player, 0 = from the broadcast side), SNAP_OUT (png path)."""
import unreal, os, math
FR = int(os.environ.get('SNAP_FR', '90'))
w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
unreal.SystemLibrary.execute_console_command(w, 't.IdleWhenNotForeground 0')
seq = unreal.load_asset(os.environ.get('SNAP_SEQ', '/Game/Sequences/LS_Q01_clip'))
LSE = unreal.LevelSequenceEditorBlueprintLibrary
if LSE.get_current_level_sequence() != seq: LSE.open_level_sequence(seq)
LSE.set_current_time(FR); LSE.refresh_current_level_sequence()
A = {a.get_actor_label(): a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()}
sk = A['SMPL_Player_' + os.environ.get('SNAP_PLAYER', 'B3')].skeletal_mesh_component
neck = sk.get_socket_location('Neck')
yaw0 = A['VideoCam'].get_actor_rotation().yaw + 180.0 + float(os.environ.get('SNAP_ANGLE', '0'))
d = unreal.Vector(math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0)), 0.0)
cam_loc = neck + d * 140.0 + unreal.Vector(0, 0, 25.0)
look = neck - unreal.Vector(0, 0, 18.0)
rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, look)
cap = A['ClaudeCapture']; cap.set_actor_location_and_rotation(cam_loc, rot, False, False)
cc = cap.capture_component2d
cc.set_editor_property('fov_angle', 45.0)
cc.set_editor_property('post_process_settings', A['PP_Volume'].get_editor_property('settings')); cc.set_editor_property('post_process_blend_weight', 1.0)
cc.set_editor_property('show_flag_settings', [unreal.EngineShowFlagsSetting(show_flag_name=n, enabled=True) for n in ('EyeAdaptation', 'PostProcessing', 'Tonemapper')])
rt = unreal.RenderingLibrary.create_render_target2d(w, 900, 900, unreal.TextureRenderTargetFormat.RTF_RGBA8)
cc.set_editor_property('texture_target', rt); cc.set_editor_property('capture_source', unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cc.clear_hidden_components()
cc.capture_scene(); unreal.RenderingLibrary.read_render_target_pixel(w, rt, 1, 1)
out = os.environ.get('SNAP_OUT', '/tmp/closeup')
unreal.RenderingLibrary.export_render_target(w, rt, os.path.dirname(out), os.path.basename(out))
print('closeup', FR, os.environ.get('SNAP_PLAYER'))
