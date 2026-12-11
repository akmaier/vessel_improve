#!/bin/bash
# Queue worker. The cluster allows 4 running and 8 submitted jobs per user, so tasks are not one job each:
# a worker job runs N parallel slots; each slot pops the next line of QUEUE (under flock) and runs it until the
# queue is empty. GPU slot k gets the k-th GPU of the job's allocation (Slurm's CUDA_VISIBLE_DEVICES list).
# Usage (inside a Slurm job): worker.sh QUEUE_FILE N_SLOTS [gpu]
Q=$1; N=$2; GPU=$3
IFS=, read -ra ALLOC <<< "${CUDA_VISIBLE_DEVICES:-}"
D=$(dirname "$Q"); mkdir -p "$D/logs"
# a node whose system Python differs from the env's (lme51: 3.12 vs 3.10) fails every task in 0 s and drains the
# queue (2026-11-23 15:00), so refuse to start unless the env imports
/cluster/maier/envs/vessel/bin/python -c 'import numpy, torch' || { echo "env broken on $(hostname)"; exit 1; }
# a GPU that drops out mid-job fails every task in seconds and drains the queue (lme49 GPU 1, 2026-11-25 06:12),
# so a GPU slot checks its device before it pops a task and stops if the device is gone
gpu_ok() { [ -z "$GPU" ] || /cluster/maier/envs/vessel/bin/python -c 'import torch; torch.ones(1).cuda()' 2>/dev/null; }
pop() { flock "$Q.lock" bash -c '[ -f "$1" ] || exit 0; l=$(head -n1 "$1"); [ -n "$l" ] && sed -i 1d "$1"; printf "%s" "$l"' _ "$1"; }
# tasks that need >= 22 GB (v6 size scan) wait in $D/big.txt; a slot on such a GPU serves that file first, so they
# do not sit behind hundreds of small tasks that any GPU could run (2026-12-02: no v6 size-scan run for 7 h)
slot() {
  [ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=${ALLOC[$1]}
  # GPU memory is queried before every task: queried once at the start, a failed query left the lme49 A6000 slots
  # at 0 MB for a whole job, so they never served big.txt (2026-12-04)
  gpu_mem() { [ -n "$GPU" ] && /cluster/maier/envs/vessel/bin/python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory >> 20)" 2>/dev/null; }
  while { gpu_ok || { echo "$(date +%F_%T) GPU ${ALLOC[$1]} unusable on $(hostname), slot$1 stops" >&2; false; }; } &&
        { mem=$(gpu_mem); t=$([ "${mem:-0}" -ge 22000 ] && pop "$D/big.txt"); [ -n "$t" ] || t=$(pop "$Q"); } && [ -n "$t" ]; do
    tag=$(echo "$t" | awk '{for(i=2;i<=NF;i++) printf "%s_", $i}' | sed 's|scripts/||;s|\.py||;s|_$||;s|/|:|g')
    # file names are limited to 255 bytes: long option lists (v6) failed every task in 0 s (2026-11-30 20:56)
    [ ${#tag} -gt 200 ] && tag="${tag:0:160}_$(printf "%s" "$t" | md5sum | cut -c1-12)"
    start=$(date +%s)
    bash -c "$t" > "$D/logs/$tag.log" 2>&1; rc=$?
    echo "$(date +%F_%T) rc=$rc $(( $(date +%s) - start ))s $(hostname) slot$1 $t" >> "$Q.done"
  done
}
for s in $(seq 0 $((N - 1))); do slot $s & done
wait
