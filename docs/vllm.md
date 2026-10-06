# Native FuRA / BlockTT rollout in vLLM

Implemented and profiled on 2026-10-01, branch `feat/vllm-blocktt`.
Worktree: `/home/yequan/Project/lora/FuRA/.worktrees/vllm-blocktt`.

Native BlockTT rollout now keeps factor buffers in a persistent vLLM worker,
synchronizes the changing factors in place, and replays CUDA graphs for decode.
It does not reconstruct dense BlockTT weights between rollouts. On Qwen3-1.7B,
the measured synchronization time falls from **23.40 ms to 3.84 ms (6.1×)**.
Generation is approximately competitive with vLLM's native rank-32 LoRA, but
**merged dense FuRA remains faster end to end for the measured 128-token rollouts**.
Removing the merge is useful for synchronization; it does not make factorized
matrix multiplication faster than a dense GEMM.

## Existing behavior and reference

The original `rl/run_rl.py` already keeps the vLLM engine alive. Before each
generation call, `export_weights_for_vllm` materializes every BTT projection,
collects dense tensors, and reloads the full policy through `load_weights`.
Checkpoint merging is a separate operation and remains available for export.

The supplied [ISO: An RLVR-Native Optimization Stack](https://arxiv.org/pdf/2607.19331)
concerns spectral parameterization and optimization, rather than a BlockTT serving
kernel. Its discussion of rollout-dominated RL steps motivates reporting both
weight-update cost and complete generation latency here. This implementation is
an independent BlockTT integration; no serving-speed claim is taken from that paper.

The integration targets **vLLM 0.11.0**, pinned in the `rl` dependency group.
It uses the [worker `apply_model` / `collective_rpc` APIs](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/llm.html)
and vLLM's existing scheduler, attention, KV cache and sampler. The comparison
uses [vLLM's native LoRA support](https://docs.vllm.ai/en/v0.11.0/features/lora.html),
including its GPU adapter slots and Punica kernels, rather than merged LoRA.

## Factorized execution

For the canonical two-core layout, let input width be `n*b`, output width `m*a`,
and block rank `r`. The training tensors are:

| Tensor | Shape |
| --- | --- |
| `btt_r` | `(n, b, m*r)` |
| `btt_l` | `(m, n*r, a)` |
| optional `btt_s` | `(m, n, r)` |

The projection computes

```text
z[t,m,n,r] = sum_b x[t,n,b] * R[n,b,m,r]
y[t,m,a]   = sum_(n,r) z[t,m,n,r] * S[m,n,r] * L[m,n,r,a] + bias[m,a]
```

`BlockTTProjection` implements the two contractions with `torch.bmm`. At
synchronization, S is folded into the smaller core. This avoids scaling the
large core on every token. The large frozen core is copied once at installation;
subsequent updates copy only trainable cores, the S-scaled core when S changes,
and trainable bias. Both-core training is also supported, with correspondingly
higher update traffic. Repeated synchronization never multiplies an already
scaled buffer by S: it always starts from the training parameters.

For the default Qwen3-1.7B configuration, persistent projection updates copy
**84,410,368 bytes (80.50 MiB)** per synchronization. Dense adapted projections
alone contain **2,818,572,288 bytes (2.625 GiB)** in BF16, about 33.4× more.
These are colocated GPU buffer writes, not measured PCIe/network traffic.
The scalar copy counter excludes reads and temporary S-scaling work.

Packed `qkv_proj` and `gate_up_proj` are replaced by `PackedBlockTTLinear`, which
preserves Q/K/V and gate/up ordering and the vLLM `(output, bias)` return contract.
Each constituent projection uses its own factorization. Unadapted slices of a
partially adapted packed projection retain dense weights. Output packing is
preserved, but the constituent BTT contractions are not fused into one kernel.

## Worker lifetime and CUDA graphs

```mermaid
flowchart LR
    A[Training BTT factors] -->|initial copy before profiling| B[Persistent worker factors]
    A -->|changing factors copied in place| B
    B --> C[Two BTT contractions]
    C --> D[vLLM attention and KV cache]
    D --> E[Rollout tokens]
```

`create_blocktt_llm` constructs an in-process V1 engine with
`fura.vllm_worker.BlockTTWorker`. The worker loads the base model once, then
installs BTT projections **before memory profiling, warmup and graph capture**.
Thus cache sizing accounts for the factorized model and graphs capture the
correct operators. The construction-only source registry is cleared in a
`finally` block. The worker owns detached buffers; it does not alias optimizer
parameters.

Decode uses `FULL_DECODE_ONLY` CUDA graphs with Torch compilation disabled
(`level=0`). Prefill uses eager execution. Captured batch sizes are powers of
two up to the configured sequence limit, capped at 256; other batches can use
vLLM's normal fallback. Updates use `copy_` and preserve buffer addresses, so
graphs remain valid after optimizer steps. `--blocktt-rollout-eager` disables
graphs for debugging. A graph-enabled engine cannot be patched after capture;
the controller rejects that use and directs callers to `create_blocktt_llm`.

Generation and updates are synchronous. Prefix caching is disabled because
cached activations from an earlier policy are invalid after a weight update.
Training rollout, validation rollout and the final in-memory math evaluation all
synchronize through the same controller. No step-number cache suppresses a final
update or an evaluation that happens to use the same step number.

The dense fallback and local PEFT fallback were migrated from removed V0 worker
internals to V1 `apply_model`, with prefix caching disabled as well. The local
PEFT training fallback still merges its adapters; **the profiling script explicitly
uses native LoRA instead**, making it a stronger comparator. Native LoRA refresh
in the benchmark clones the small PEFT tensors, constructs a vLLM `LoRAModel`,
replaces adapter ID 1, and activates its GPU slot. There is no checkpoint I/O in
that synchronization measurement.

## Scope

- Validated with vLLM 0.11.0, PyTorch 2.8.0+cu128 and Transformers 4.56.1.
- One colocated GPU and one active policy; TP=PP=1, in-process V1 execution.
- Canonical, linear `BTTLayer` only; all three decomposition layouts and optional
  singular values/bias are supported. Full-model GPU validation used Qwen3.
- Uses unquantized vLLM projections. Quantized/calibrated BTT, nonlinear BTT,
  extra trainable non-BTT parameters, `skip_bias_add=True`, remote workers,
  concurrent policy updates and per-request multi-FuRA routing are unsupported.
  Unsupported projections/configurations fail explicitly.
- Frozen non-BTT layers must come from the same base checkpoint as the trainer.
  Training and rollout factors must use the same device and dtype.
- This is a repository integration, not an upstream vLLM patch. Internal worker
  and packed-layer contracts are version-specific, hence the explicit version pin.

## Profiling protocol

Hardware: NVIDIA H100 NVL, 95,830 MiB reported memory, driver 570.207.
Each process used one otherwise idle GPU: native FuRA on device 2, dense FuRA on
device 3, native LoRA on device 1. GPU clocks were not locked. Host CPU resources
were shared; close differences should be treated as approximate parity.

Model: `Qwen/Qwen3-1.7B`, cached revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, seed 42.
All seven projection types in all 28 decoder layers were adapted (196 projections).

| Setting | FuRA | LoRA |
| --- | --- | --- |
| Adaptation | full block rank, `output_one_block` | rank 32, alpha 32, dropout 0 |
| Trainable selection | small core and S | A and B |
| Head alignment | enabled, matching `reproduce.sh` defaults | not applicable |
| Trainable parameters | 42,721,280 | 34,865,152 |
| Initialization | SVD of pretrained weights | PEFT A; B sampled with std 0.001 |

These configurations are the repository defaults, not an exact parameter-count
match or a comparison of trained policy quality. No optimizer step is included
in the speed measurements. The independent integration test covers updates.

Workload: batches of 1, 8 and 32 requests; 128 input tokens and exactly 128 output
tokens per request. Input IDs are `[100 + request_index % 100] + [100] * 127`.
Generation is greedy with `ignore_eos=True`. This synthetic workload controls
sequence lengths; it is not a math-accuracy evaluation. FlashAttention and the
PyTorch sampler are used, with `VLLM_USE_FLASHINFER_SAMPLER=0` for every method.
The KV budget is 0.35 of GPU memory, max model length 272, max batched tokens 4096,
and max sequences 32. CUDA-graph capture sizes are 1, 2, 4, 8, 16 and 32.

Each workload has one full warmup and five timed repetitions. Timings are
wall-clock measurements bracketed by CUDA synchronization, reported as medians.
Model loading, SVD, initial worker installation, graph capture and first-use
kernel compilation are excluded. The prefill number includes request handling
and one generated token; it is not a pure attention/GEMM kernel time.

The dense comparison reconstructs and reloads weights every refresh, but streams
the reconstructed projections to the loader instead of retaining the original
trainer's complete dense tensor list. It is a conservative dense baseline with
lower temporary memory demand. Engine initialization is never repeated during
a timed rollout.

## Measured results

| Backend | Median policy synchronization (ms) |
| --- | ---: |
| Dense FuRA, streamed reconstruction | 23.401 |
| Native FuRA | **3.841** |
| Native vLLM LoRA, rank 32 | 11.436 |

CUDA graphs enabled for decode in every row below:

| Backend | Batch | Prefill + 1 token (ms) | 128-token rollout (ms) | Output tokens/s | Sync + rollout (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FuRA | 1 | 11.31 | 370.20 | 345.8 | 393.60 |
| Native FuRA | 1 | 17.45 | 526.90 | 242.9 | 530.75 |
| Native LoRA | 1 | 33.12 | 686.05 | 186.6 | 697.49 |
| Dense FuRA | 8 | 24.01 | 425.74 | 2,405.2 | 449.15 |
| Native FuRA | 8 | 28.95 | 668.21 | 1,532.5 | 672.05 |
| Native LoRA | 8 | 44.63 | 684.31 | 1,496.4 | 695.74 |
| Dense FuRA | 32 | 80.92 | 624.54 | 6,558.4 | 647.94 |
| Native FuRA | 32 | 90.28 | 863.01 | 4,746.2 | 866.85 |
| Native LoRA | 32 | 94.04 | 856.79 | 4,780.6 | 868.23 |

`Sync + rollout` is the sum of the separately measured medians. Output throughput
counts only generated tokens and excludes synchronization. Across the five runs,
batch-32 rollout ranges were 623.76–633.11 ms (dense FuRA), 861.67–868.90 ms
(native FuRA), and 849.62–871.61 ms (native LoRA).

Native FuRA is about 1.30× as fast as native LoRA at batch 1 and approximately
at parity at batches 8 and 32. It saves about 19.56 ms per update relative to
dense reconstruction, but its extra contractions/layout movement exceed that
saving for 128 output tokens. At batch 32, synchronization plus generation is
866.85 ms versus dense FuRA's 647.94 ms. This experiment therefore demonstrates
lower refresh overhead and practical native rollout support, **not an overall
speedup over merging for long rollouts**. Dense rollout remains an explicit option.
The next optimization target is projection/kernel fusion, especially the small
core contraction and packed projection output assembly.

The initial eager experiment, with head alignment disabled and three repeats,
measured native FuRA rollouts at 1,660/2,052/2,170 ms for batches 1/8/32 and native
LoRA at 3,633/3,784/3,818 ms. That experiment exposed kernel-launch overhead and
motivated installation before graph capture. It is an exploratory configuration,
not the default-configuration comparison above.

## Correctness and validation

Passed six CPU unit tests, including 18 combinations of layout, trainable side
and singular-value presence. They compare native output to reconstructed dense
weights and the training forward, check trainable gradients, exercise S-only
updates without bias, check repeated updates and stable buffer addresses, verify
partially adapted QKV packing, and reject unmapped/nonlinear layers.

Passed the H100 integration test using a locally generated two-layer Qwen3:
an SGD step (learning rate 0.5) updates the actual training factors, then the
same captured rollout engine generates again. All 256 vocabulary log-probabilities
for four generated tokens agree with teacher-forced training-model outputs within
absolute tolerance 0.035 before and after the update. The test also verifies
that predictions change, buffers retain their addresses, and CUDA graphs exist.
No model download is needed for this test.

In the separate Qwen3-1.7B eager correctness probe without head alignment,
dense and native paths chose the same first token. Their top-20 candidate sets
shared 18 tokens; maximum shared-token log-probability difference was 0.224.
After changing a factor and synchronizing it, one projection's relative L2
difference from the training forward was 0.00406. These results are not bitwise
equivalence: BF16 changes accumulation order, and folding S into the smaller
core reassociates rounding. Full RL convergence and math accuracy were not run.

Also passed Python compilation, `git diff --check`, and `run_rl.py --help`.

## Reproduction

From the worktree root, in the RL environment:

```bash
pip install -e '.[rl]'
python -m unittest discover -s tests -v
python tests/test_vllm_blocktt_gpu.py -v

# The existing launcher now defaults to native BlockTT rollout.
cd rl
bash reproduce.sh fura
# Explicit dense alternative:
BLOCKTT_ROLLOUT=dense bash reproduce.sh fura
```

Direct invocation supports `--blocktt-rollout native|dense` and
`--blocktt-rollout-eager`. Existing checkpoint export flags retain their meaning.
For the profiler, run each method in a fresh process:

```bash
MODEL=/data/yequan/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
python rl/profile_vllm.py --model "$MODEL" --mode fura-native --graphs \
  --device 2 --batches 1 8 32 --repeats 5 --output /tmp/fura-vllm-head-graphs.json
python rl/profile_vllm.py --model "$MODEL" --mode fura-dense --graphs \
  --device 3 --batches 1 8 32 --repeats 5 --output /tmp/dense-vllm-head-graphs.json
python rl/profile_vllm.py --model "$MODEL" --mode lora --graphs \
  --device 1 --batches 1 8 32 --repeats 5 --output /tmp/lora-vllm-final-graphs.json
```

The environment used here was `/home/yequan/miniconda3/envs/verl/bin/python`.
JSON outputs contain every timed sample and configuration. They remain at the
paths above; generated model files and profiling outputs are not added to Git.
`--no-factorize-by-head` reproduces the exploratory layout; omitting `--graphs`
measures eager execution. `--mode fura` performs an eager dense/native correctness
comparison within the same engine.

## Files

| File | Responsibility |
| --- | --- |
| `fura/vllm.py` | BTT inference layers, factor synchronization, engine/controller construction |
| `fura/vllm_worker.py` | Installation before profiling and CUDA-graph capture |
| `rl/run_rl.py` | Native rollout routing, V1 weight updates, final evaluation synchronization |
| `rl/reproduce.sh` | Native/dense launcher selection |
| `rl/profile_vllm.py` | Reproducible FuRA/dense/native-LoRA profiling |
| `tests/test_vllm_blocktt.py` | Tensor/layout/update correctness |
| `tests/test_vllm_blocktt_gpu.py` | Optimizer-update and captured-decode integration |
| `pyproject.toml` | vLLM 0.11.0 version pin |
