#!/usr/bin/env bash
# Started on every node from SETUP_COMMAND (before ray): sample GPU memory every 5 s until the job ends.
#   <log-root>/gpumem/<jobid>.<node>.gpu.csv   timestamp, gpu index, memory.used MiB (all processes on the GPU)
#   <log-root>/gpumem/<jobid>.<node>.apps.csv  timestamp, gpu uuid, pid, used MiB    (per process)
D=$1/gpumem; mkdir -p "$D"
P="$D/${SLURM_JOB_ID:-nojob}.$(hostname -s)"
nohup nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -l 5 > "$P.gpu.csv" 2>&1 &
nohup nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv,noheader,nounits -l 5 > "$P.apps.csv" 2>&1 &
disown -a 2>/dev/null || true
echo "[sampler] started on $(hostname -s) -> $P.{gpu,apps}.csv"
exit 0
