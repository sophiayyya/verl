#!/usr/bin/env bash
# Run from the chosen verl checkout on the Ray head of an 8-H100 allocation.
# Use a four-layer Qwen3-30B-A3B-Base slice and prepared DAPO-Math/AIME parquet files.
set -euo pipefail
: "${MODEL_PATH:?set MODEL_PATH to the four-layer checkpoint}"
: "${TRAIN_FILES:?set TRAIN_FILES to the training parquet}"
: "${VAL_FILES:?set VAL_FILES to the validation parquet}"
case "${ARM:?set ARM to a, b or c}" in
    a) commit=cc3b8579; fp8_args=() ;;
    b) commit=d851fe7f; fp8_args=(++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param=True
                                    ++actor_rollout_ref.actor.megatron.override_ddp_config.fp8_param_gather=True) ;;
    c) commit=d73112cc; fp8_args=(++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_param=True
                                    ++actor_rollout_ref.actor.megatron.override_ddp_config.fp8_param_gather=True) ;;
    *) echo "Expected ARM=a, b or c" >&2; exit 2 ;;
esac
if [[ $(git rev-parse HEAD) != "$(git rev-parse "$commit^{commit}")" ]]; then
    echo "For this comparison run arm $ARM from the $commit checkout" >&2
    exit 2
fi
export INFER_BACKEND=vllm ROLLOUT_QUANTIZATION=FP8_BLOCK
export NNODES=1 NGPUS_PER_NODE=8 ACTOR_TP=2 ACTOR_PP=2 ACTOR_EP=2
export TRAIN_BATCH_SIZE=16 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=8 MAX_RESPONSE_LENGTH=1024
export ROLLOUT_MAX_MODEL_LEN=4096 ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096
export ROLLOUT_TP=2 GEN_MOE_TP=1 GEN_MOE_EP=1 ROLLOUT_GPU_MEM_UTIL=0.5
export SAVE_FREQ=-1 TEST_FREQ=-1
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 VLLM_USE_DEEP_GEMM_E8M0=0
exec bash examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh \
    'trainer.logger=["console"]' trainer.total_training_steps=2 trainer.resume_mode=disable \
    "+ray_kwargs.ray_init.runtime_env.env_vars.NVTE_FP8_BLOCK_SCALING_FP32_SCALES='1'" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_DEEP_GEMM_E8M0='0'" \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.fp8=hybrid \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.fp8_recipe=blockwise \
    ++actor_rollout_ref.actor.optim.override_optimizer_config.fp8_recipe=blockwise \
    ${fp8_args[@]+"${fp8_args[@]}"} "$@"
