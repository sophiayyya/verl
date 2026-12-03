#!/usr/bin/env bash
# Runs on the Ray head inside the container (COMMAND of ray.sub).
# Qwen3-30B-A3B GRPO with FP8 end to end as in verl docs/low_precision/fp8.md: Transformer Engine FP8 training
# (fp8=hybrid, blockwise) + vLLM FP8_BLOCK rollout, on examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh.
# FP8_PARAM=1 adds what Megatron's --fp8-param-gather sets: the GEMM weights become FP8 parameters
# (TransformerConfig.fp8_param) and the distributed optimizer all-gathers them in FP8 (DDP fp8_param_gather).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${CLUSTER_ENV:?set CLUSTER_ENV to your site environment script}"
export HYDRA_FULL_ERROR=1 WANDB_MODE=disabled
export MODEL_PATH NNODES NGPUS_PER_NODE
export TRAIN_FILES=$TRAIN_FILE VAL_FILES=$TEST_FILE
export ROLLOUT_QUANTIZATION=${ROLLOUT_QUANTIZATION-FP8_BLOCK}
# Per-rank CUDA allocator numbers at every model load / offload (probe hook in the verl-fp8param tree).
export VERL_DIAG_MEM_DIR=$LOG_ROOT/${SLURM_JOB_ID:-nojob}-mem
mkdir -p "$VERL_DIAG_MEM_DIR"
# Hopper: FP32 block scales on both sides (docs/low_precision/fp8.md, verl-recipe low_precision/README.md).
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 VLLM_USE_DEEP_GEMM_E8M0=0

FP8_ARGS=(
    ++actor_rollout_ref.actor.megatron.override_transformer_config.fp8=hybrid
    ++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_recipe=blockwise
    ++actor_rollout_ref.actor.optim.override_optimizer_config.fp8_recipe=blockwise
)
if [ "${FP8_PARAM:-0}" = 1 ]; then
    FP8_ARGS+=(
        ++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param=True
        ++actor_rollout_ref.actor.megatron.override_ddp_config.fp8_param_gather=True
    )
fi

# FP8_PARAM_DROP_COLUMNWISE=1: free the column-wise copy of the FP8 parameters at every offload (probe switch in the tree).
DROP_ARGS=()
if [ "${FP8_PARAM_DROP_COLUMNWISE:-0}" = 1 ]; then
    export VERL_FP8_PARAM_DROP_COLUMNWISE=1
    DROP_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FP8_PARAM_DROP_COLUMNWISE='1'")
fi

# FP8_PARAM_KEEP_INIT_MASTERS=1: skip the master-weight fix, i.e. what an unpatched tree does with fp8_param.
if [ "${FP8_PARAM_KEEP_INIT_MASTERS:-0}" = 1 ]; then
    export VERL_FP8_PARAM_KEEP_INIT_MASTERS=1
    DROP_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FP8_PARAM_KEEP_INIT_MASTERS='1'")
fi
# ACTOR_ETP: expert tensor parallel size. Megatron defaults it to the TP size; EP8 x PP2 on 16 GPUs needs 1.
ETP_ARGS=()
[ -n "${ACTOR_ETP:-}" ] && ETP_ARGS+=("actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${ACTOR_ETP}")

cd "$VERL_DIR"
echo "[run] verl=$VERL_DIR ($(git rev-parse --short HEAD)) model=$MODEL_PATH nodes=${NNODES}x${NGPUS_PER_NODE} fp8-e2e fp8_param=${FP8_PARAM:-0} drop_columnwise=${FP8_PARAM_DROP_COLUMNWISE:-0}"
( PYTHONPATH="$OVERLAY_PYTHONPATH" uv run --frozen --all-packages --extra vllm --extra megatron python3 -c 'import megatron.core as c, megatron.bridge as b, transformer_engine as te; print("[run] megatron.core", c.__version__, c.__file__); print("[run] megatron.bridge", getattr(b, "__version__", "?"), b.__file__); print("[run] transformer_engine", te.__version__)' 2>&1 | grep "^\[run\]" ) || true
set -x
exec bash "$VERL_DIR/examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh" \
    trainer.logger='["console"]' \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-3}" \
    trainer.resume_mode=disable \
    trainer.default_local_dir="$HERE/ckpts/${EXPERIMENT_NAME:-qwen}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.UV_PROJECT_ENVIRONMENT="$UV_PROJECT_ENVIRONMENT" \
    +ray_kwargs.ray_init.runtime_env.env_vars.ROCR_VISIBLE_DEVICES= \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="'$OVERLAY_PYTHONPATH'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.9}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.NVTE_FP8_BLOCK_SCALING_FP32_SCALES="'1'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_DEEP_GEMM_E8M0="'0'" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_DIAG_MEM_DIR="'$VERL_DIAG_MEM_DIR'" \
    "${FP8_ARGS[@]}" \
    ${DROP_ARGS[@]+"${DROP_ARGS[@]}"} \
    ${ETP_ARGS[@]+"${ETP_ARGS[@]}"} \
    "$@"
