import unreal, json
BONES = ['pelvis','thigh_l','calf_l','foot_l','thigh_r','calf_r','foot_r','spine_01','neck_01','head',
         'upperarm_l','lowerarm_l','hand_l','upperarm_r','lowerarm_r','hand_r']
out = {}
opts = unreal.AnimPoseEvaluationOptions()
for j in ['B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']:
    anim = unreal.load_asset(f'/Game/SMPL/Anim/{j}_Q01_clip')
    out[j] = {}
    for fr in range(0, 181, 30):
        pose = unreal.AnimPoseExtensions.get_anim_pose_at_frame(anim, fr, opts)
        out[j][str(fr)] = {b: [pose.get_bone_pose(b, unreal.AnimPoseSpaces.WORLD).translation.x,
                               pose.get_bone_pose(b, unreal.AnimPoseSpaces.WORLD).translation.y,
                               pose.get_bone_pose(b, unreal.AnimPoseSpaces.WORLD).translation.z] for b in BONES}
json.dump(out, open('/tmp/ue_all_bones.json', 'w'))
print('dumped', len(out))
