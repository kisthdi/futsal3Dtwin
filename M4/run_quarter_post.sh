#!/bin/bash
# After HMR2 (local) and GVHMR (GPU server) for a quarter: lift -> smooth -> fuse GVHMR -> bone export -> refine (s2).
# First pass without the SAM 3D Body (MHR) yaw step: facing comes from the pose + M4/root_clean.py.
# Usage: bash M4/run_quarter_post.sh Q04
GPU_HOST=${GPU_HOST:-gpu-server}   # SSH host of the GPU server
P=${FUTSAL_PROJECT:-$(pwd)}; cd $P; Q=$1; q=$(echo $Q | tr A-Z a-z)
until grep -q "$Q hmr2 exit 0" Reconstruction/pose/hmr2_q04_q07.log; do grep -q "$Q hmr2 exit [1-9]" Reconstruction/pose/hmr2_q04_q07.log && { echo "$Q hmr2 failed"; exit 1; }; sleep 120; done
python3 M4/lift_pose_to_world.py --quarter $Q --suffix _sam30 | tail -1 && python3 M4/smooth_pose.py --quarter $Q --suffix _sam30 | tail -1 || exit 1
until grep -q "$Q gvhmr done" Reconstruction/pose/gvhmr_q04_q07.log; do grep -qE "$Q (prep|copy|extract|infer) failed" Reconstruction/pose/gvhmr_q04_q07.log && { echo "$Q gvhmr failed"; exit 1; }; sleep 120; done
QUARTER=$Q python3 M4/fuse_gvhmr.py --src world_smooth_sam30 --gv-dir Reconstruction/pose/gvhmr_$q | tail -1 || exit 1
python3 M4/export_bone_quats.py --quarter $Q --src world_smooth_sam30_gvhmr --out-suffix _full_gv | tail -1 || exit 1
cp -n Reconstruction/export/664481WE_Q01/rest_ch38.json Reconstruction/export/664481WE_$Q/
cd M4 && QUARTER=$Q python3 refine_motion.py --range _full_gv --tag s2 2>&1 | grep -E "restored|library|wrote|Error|Traceback" ; cd ..
echo "$Q post done $(date +%H:%M)"
