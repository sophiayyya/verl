#!/usr/bin/env bash
# Qwen3-30B-A3B FP8 end to end, with and without FP8 parameters (Megatron --fp8-param-gather), to compare GPU memory.
#   ARM=a  FP8 E2E as documented (BF16 weights, TE FP8 GEMMs, vLLM FP8_BLOCK rollout)
#   ARM=b  the same + override_transformer_config.fp8_param=True + override_ddp_config.fp8_param_gather=True
#   ARM=c  arm b + free the column-wise copy of the FP8 parameters at every offload
#   ARM=n  arm b without the master-weight fix (what an unpatched verl tree does with fp8_param)
#   SIZE=mini  4-layer slice, 1 node, TP2/PP2/EP2: plumbing only (the slice generates garbage)
#   SIZE=full  Qwen3-30B-A3B-Base, 2 nodes, TP4/PP2/EP8 (the layout of verl-recipe's FP8 E2E script on H100)
# Usage: ARM=a|b|c [SIZE=mini|full] [DEP=afterok:<jobid>] bash qwen_arm.sh [hydra overrides]
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
B=${EXPERIMENT_ROOT:?set EXPERIMENT_ROOT to your shared experiment directory}
ARM=${ARM:?set ARM=a, b or c}; SIZE=${SIZE:-full}
case "$ARM" in
    a) export FP8_PARAM=0 ;;
    b) export FP8_PARAM=1 ;;
    c) export FP8_PARAM=1 FP8_PARAM_DROP_COLUMNWISE=1 ;;
    n) export FP8_PARAM=1 FP8_PARAM_KEEP_INIT_MASTERS=1 ;;
    *) echo "ARM must be a, b, c or n" >&2; exit 1 ;;
esac
export VERL_DIR=${VERL_DIR:-$B/verl-fp8param}
if [ "$SIZE" = mini ]; then
    export MODEL_PATH=$B/models/Qwen3-30B-A3B-Base-mini4L NNODES=1
    export ACTOR_TP=${ACTOR_TP:-2} ACTOR_PP=${ACTOR_PP:-2} ACTOR_EP=${ACTOR_EP:-2}
    export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16} ROLLOUT_N=${ROLLOUT_N:-4} PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
    export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024} ROLLOUT_MAX_MODEL_LEN=4096 ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096
    export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2} SLURM_TIME_LIMIT=${SLURM_TIME_LIMIT:-1:00:00}
else
    export MODEL_PATH=$B/hf_models/Qwen3-30B-A3B-Base NNODES=${NNODES:-2}
    export ACTOR_TP=${ACTOR_TP:-4} ACTOR_PP=${ACTOR_PP:-2} ACTOR_EP=${ACTOR_EP:-8} ACTOR_ETP=${ACTOR_ETP:-1}
    export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32} ROLLOUT_N=${ROLLOUT_N:-8} PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
    export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-3} SLURM_TIME_LIMIT=${SLURM_TIME_LIMIT:-2:00:00}
fi
# vLLM rollout as in verl-recipe's FP8 E2E script: TP2 engines, no expert parallelism. The example's own defaults
# (GEN_MOE_TP=2 / GEN_MOE_EP=2 with ROLLOUT_TP=4) are TensorRT-LLM values and fail RolloutConfig's vLLM check.
export ROLLOUT_TP=${ROLLOUT_TP:-2} GEN_MOE_TP=${GEN_MOE_TP:-1} GEN_MOE_EP=${GEN_MOE_EP:-1}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
export SAVE_FREQ=-1 TEST_FREQ=-1 WANDB=0
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-30b-${SIZE}-fp8e2e-arm${ARM}}
export JOB_NAME=${JOB_NAME:-qwen-${SIZE}-${ARM}}
export SLURM_PARTITION_NAME=${SLURM_PARTITION_NAME:-batch_short,batch}
bash "$HERE/submit_qwen.sh" "$@"
