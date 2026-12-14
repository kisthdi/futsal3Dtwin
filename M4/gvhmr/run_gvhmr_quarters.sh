#!/bin/bash
# GVHMR for more quarters on the GPU server, resume-safe (a local crash / reboot does not lose GPU server work):
#   - waits for a gvhmr_extract already running on the GPU server for that quarter
#   - skips extract when all <J>_inputs.pt exist, skips infer when all <J>_gvhmr.npz exist
#   - copies the input (from M4/prepare_q01_full_input.py <Q>, in /tmp) only if the GPU server does not have it
# Results go to Reconstruction/pose/gvhmr_<q>/. Usage: bash M4/gvhmr/run_gvhmr_quarters.sh Q04 Q07
GPU_HOST=${GPU_HOST:-gpu-server}   # SSH host of the GPU server
P=${FUTSAL_PROJECT:-$(pwd)}; cd $P
J="B1 B2 B3 B4 B5 R1 R2 R3 R4 R5"
scp -q M4/gvhmr/gvhmr_extract.py M4/gvhmr/gvhmr_infer.py $GPU_HOST:sam3db/GVHMR/tools/ || exit 1
ENV='cd ~/sam3db/GVHMR && source ~/sam3db/venv_gvhmr/bin/activate && export CPATH=$HOME/pydev/root/usr/include/python3.12:$HOME/pydev/root/usr/include'
count(){ ssh $GPU_HOST "ls ~/sam3db/gvhmr_$1/*_$2 2>/dev/null | wc -l"; }
for Q in "$@"; do q=$(echo $Q | tr A-Z a-z)
  if [ "$(count $q gvhmr.npz)" -lt 10 ]; then
    if [ "$(count $q inputs.pt)" -lt 10 ]; then
      while ssh $GPU_HOST "for p in \$(pgrep -f gvhmr_extract.py); do tr '\\0' '\\n' < /proc/\$p/environ 2>/dev/null | grep -qx GV_Q=$q && exit 0; done; exit 1"; do sleep 120; done   # extract already running
      if ! ssh $GPU_HOST "test -f ~/sam3db/sam3db_${q}_full_input/${q}.mp4 && test -f ~/sam3db/sam3db_${q}_full_input/bboxes.json"; then
        until grep -q "$Q prep exit 0" Reconstruction/pose/prep_q04_q07.log 2>/dev/null; do sleep 60; done
        echo "=== $Q copy $(date +%H:%M)"
        ssh $GPU_HOST "mkdir -p ~/sam3db/sam3db_${q}_full_input" && scp -q /tmp/sam3db_${q}_full_input/{${q}.mp4,bboxes.json} $GPU_HOST:sam3db/sam3db_${q}_full_input/ || { echo "$Q copy failed"; continue; }
      fi
      if [ "$(count $q inputs.pt)" -lt 10 ]; then
        echo "=== $Q extract $(date +%H:%M)"
        ssh $GPU_HOST "$ENV && GV_Q=$q python tools/gvhmr_extract.py > ~/sam3db/gvhmr_extract_${q}.log 2>&1" || { echo "$Q extract failed"; continue; }
      fi
    fi
    echo "=== $Q infer $(date +%H:%M)"
    ssh $GPU_HOST "$ENV && GV_Q=$q python tools/gvhmr_infer.py > ~/sam3db/gvhmr_infer_${q}.log 2>&1" || { echo "$Q infer failed"; continue; }
  fi
  mkdir -p Reconstruction/pose/gvhmr_${q} && scp -q "$GPU_HOST:sam3db/gvhmr_${q}/*_gvhmr.npz" Reconstruction/pose/gvhmr_${q}/ && echo "=== $Q gvhmr done $(ls Reconstruction/pose/gvhmr_${q} | wc -l) files $(date +%H:%M)"
done
