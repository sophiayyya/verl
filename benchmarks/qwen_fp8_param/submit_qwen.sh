#!/usr/bin/env bash
# bash submit_qwen.sh [hydra overrides...]   -- env knobs: ../dsv4-flash-uv/env.sh, run_qwen.sh and the example script
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LOG_ROOT=${LOG_ROOT:-$HERE/logs}
source "${CLUSTER_ENV:?set CLUSTER_ENV to your site environment script}"
RECIPE="$VERL_DIR/examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh"
for p in "$CONTAINER" "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE" "$VERL_DIR/uv.lock" "$RECIPE" \
         "$HERE/run_qwen.sh" "$HERE/gpu_sampler.sh"; do
    [ -e "$p" ] || { echo "[submit] missing prerequisite: $p" >&2; exit 1; }
done
mkdir -p "$LOG_ROOT"
export CONTAINER
export MOUNTS=${MOUNTS:?set container bind mounts in CLUSTER_ENV}
export COMMAND="bash $HERE/run_qwen.sh $*"
# On every node before ray starts: materialize the lock's vllm+megatron venv from the uv cache, start the GPU sampler.
export SETUP_COMMAND="bash $WORK_DIR/setup_venv.sh $VERL_DIR $UV_EXTRAS && bash $HERE/gpu_sampler.sh $LOG_ROOT"
export BASE_LOG_DIR="$LOG_ROOT" GPUS_PER_NODE="$NGPUS_PER_NODE"
export UV_PROJECT_ENVIRONMENT
export UV_CACHE_DIR_OVERRIDE=${UV_CACHE_DIR_OVERRIDE:-$WORK_DIR/uv-cache}
cd "$VERL_DIR"   # ray.sub uses --container-workdir=$SLURM_SUBMIT_DIR; uv run must see this pyproject/uv.lock
sbatch --nodes="$NNODES" --gres=gpu:"$NGPUS_PER_NODE" --account="$SLURM_ACCOUNT_NAME" \
    --partition="$SLURM_PARTITION_NAME" --job-name="$JOB_NAME" --time="$SLURM_TIME_LIMIT" \
    ${DEP:+--dependency="$DEP"} --output="$LOG_ROOT/${JOB_NAME}-%j.out" "${RAY_SBATCH:?set RAY_SBATCH to your site Ray launcher}"
