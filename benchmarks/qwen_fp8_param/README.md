# Qwen3-30B-A3B FP8 parameter memory experiment

This directory archives the scripts behind the reported H100 measurements. The launchers use environment variables for site-specific paths. The experiment used a local instrumented verl checkout based on `aea1011e`, Megatron-Core dev `4ceb3c4ea`, Megatron-Bridge 0.7.0 and TE 2.20.2.

| Run | HF parameter load | DDP offload |
| --- | --- | --- |
| A | BF16 parameters, blockwise FP8 compute | Baseline |
| B | FP8 parameters and gather, loaded BF16 values kept for the optimizer | Keep columnwise storage |
| C | Same as B | Drop regenerable 2D columnwise storage |

On the historical checkout, apply [the experiment diff](verl-fp8param.diff) to enable the probes and arm switches. Its paths match the old tree. Set `VERL_DIR` to that checkout. The clean PR uses the existing Megatron configuration keys and enables the C behavior automatically.

[qwen_arm.sh](qwen_arm.sh) defines the three configurations. [submit_qwen.sh](submit_qwen.sh) requests the allocation and calls the site's Ray launcher. [run_qwen.sh](run_qwen.sh) passes the FP8 options to the [upstream GRPO recipe](../../examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh). Set `EXPERIMENT_ROOT`, `CLUSTER_ENV`, `RAY_SBATCH` and the container mounts for your cluster. The site environment supplies the image, model/data paths, uv setup, Python paths, account and GPU settings referenced by the launchers. The historical site setup and checkpoints are external prerequisites.

```bash
for arm in a b c; do ARM=$arm SIZE=full bash qwen_arm.sh; done
```

Each run used 2 nodes × 8 H100s for 3 steps. The mini configuration uses a 4-layer slice created by [make_qwen_mini.py](make_qwen_mini.py). It is a two-step smoke test.

[gpu_sampler.sh](gpu_sampler.sh) samples whole-device and per-process memory every five seconds on each node. [phase.py](phase.py) selects training and rollout windows using rank 0's timestamps. [memsum.py](memsum.py) summarizes allocator events across ranks and [detail.py](detail.py) sums the surviving TE parameter fields after offload. Use the same time zone as the nodes when analyzing the CSV timestamps.

```bash
python3 phase.py "$LOG_ROOT" "$RUN"
python3 memsum.py "$LOG_ROOT/$RUN-mem"
python3 detail.py "$LOG_ROOT/$RUN-mem"
```

## Smoke test on the port

[run_mini_smoke.sh](run_mini_smoke.sh) exposes the four-layer smoke test's recipe options in a standalone launcher. Start from the Ray head with one 8-H100 node and set `MODEL_PATH`, `TRAIN_FILES` and `VAL_FILES` to the four-layer checkpoint and prepared parquet files. Run the launcher by absolute path with `ARM=a`, `b` or `c` from the corresponding checkout. The three revisions are `cc3b8579` (baseline), `d851fe7f` (loaded optimizer values) and `d73112cc` (both fixes). These runs use the repository's locked Megatron-Core 0.19.2, Bridge 0.6.2 and TE 2.20.2.
