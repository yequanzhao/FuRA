# FuRA / BlockTT Triton kernel design and profiling

## Brief summary

- **Original bottleneck:** FuRA copies activations between layouts and
  materializes a large singular-value-scaled weight. Training singular values
  also creates a large weight-gradient intermediate even when that core is
  frozen, adding memory traffic, allocations, and computation.
- **Design:** Move singular-value scaling onto the smaller activation tensor.
  Triton fuses the first projection, layout conversion, and scaling, then
  fuses gradient scaling/reduction and writes input gradients directly in the
  required layout. cuBLAS handles the large GEMMs. The algebraic rewrite
  removes large intermediates; kernel fusion removes copies and launches.
- **Measured benefit:** On an H100 NVL, a BF16 4096×4096 layer with 128 tokens
  takes **175.5 → 44.3 µs** for forward plus backward, approximately **4×
  higher layer throughput**, with **68 → 5.57 MiB** temporary peak memory
  (**91.8% less**). Whole-model throughput was not measured.
- **Limits:** The backend is opt-in for linear `output_one_block` BF16/FP16
  FuRA with first-order gradients. Arithmetic reordering changes rounding;
  measured BF16 output/gradient relative L2 differences are about 0.3–0.4%.
  Speedups depend on shape: the largest down-projection had a slight forward
  slowdown in one sweep, while reducing temporary forward memory by 70%.
  Quantized and nonlinear variants retain their existing implementation.

## Scope and result

This work adds an opt-in backend for **linear `output_one_block` FuRA**, with
full-rank or explicit-rank cores, BF16/FP16 inputs, and first-order autograd.
It targets the paper configuration: train the small right core and singular
values, freeze the large left core. The default PyTorch backend is unchanged.
Quantized QBTT and nonlinear/gated BlockTT are outside this optimization.
The baseline is commit `6ba9caf`; work is on branch `perf/blocktt-triton`.

Implementation: [`fura/triton_blocktt.py`](../fura/triton_blocktt.py), selected
through [`BTTLayer`](../fura/btt_layer.py). Measurements below are complete
single-layer forward or forward-plus-backward operations, not whole-model
training throughput. They exclude SVD initialization and optimizer updates.

## Baseline and algebra

Let `T` be the flattened token count, `n` the number of input blocks, `b` their
width, `r` the rank, and `a` the output width. With `m=1`:

- `X`: `[T,n,b]`; `R`: `[n,b,r]`; `L`: `[1,n*r,a]`; `S`: `[1,n,r]`.
- `H[t,n,k] = sum_b X[t,n,b] R[n,b,k]`.
- The original computes `Y = flatten(H) @ (S[...,None] * L)`.

The original implementation copies `X` to block-major layout, runs a batched
GEMM, copies `H` back to token-major layout, materializes the scaled large
core, and runs the second GEMM. When `S` is trainable, backward computes a
large-core-shaped gradient even if `L` is frozen.

For a 4096-by-4096 BF16 layer, each scaled-core tensor occupies **32 MiB**;
for the 4096-by-14336 and 14336-by-4096 cases it occupies **112 MiB**.
The baseline operator profile for 4096-by-4096 at 128 tokens attributes
77.8 microseconds and 64 MiB of allocations to two elementwise multiplies,
plus 20.2 microseconds to the singular-value gradient reduction. These are
one profiled invocation, separate from the repeated timing measurements.

Reassociate the expression as `Z = H * S`, then `Y = flatten(Z) @ L`.
This removes the scaled large core and permits the following backward:

```text
dZ = dY @ L.T
dS[n,k] = sum_t dZ[t,n,k] * H[t,n,k]
dH = dZ * S
dX[t,n,:] = dH[t,n,:] @ R[n,:,:].T
dR[n,:,:] = X[:,n,:].T @ dH[:,n,:]
dL = flatten(Z).T @ dY                 # only if L is trainable
```

The identity is exact in real arithmetic. **It is not bitwise equivalent in
BF16/FP16**: rounding `S*L` differs from rounding `H*S`. No materialized dense
weight is cached, so optimizer updates are immediately reflected.

## Kernel design and iterations

### 0. PyTorch algebraic ablation

`blocktt_reassociated` changes only the scaling location while retaining
PyTorch batched GEMMs and layout copies. Benchmarking it separately isolates
the algebraic benefit from the Triton contribution. It can use more temporary
memory than the original at large token counts; for example, its first-run
4096-by-4096 / 2048-token training peak was 160 MiB versus 128 MiB originally.

### 1. Fuse projection, layout conversion, and scaling

`_project` loads token-major `X` directly, multiplies each input block by its
small `R` core, and stores token-major `Z`. The tile is 32 tokens by 64 rank
columns, with 32-element reduction tiles and four warps. Boundary masks
support nonmultiples of tile sizes. `tl.dot` accumulates in FP32. The
projection result rounds to the activation dtype before multiplying by `S`,
matching the reassociated PyTorch expression's intermediate rounding.

When `S` needs gradients, the same kernel also stores unscaled `H`. Backward
fuses `dH` formation and partial `dS` reduction in `_scale_backward`, using
32-token by 128-feature tiles. `_sum_partials` completes the FP32 reduction
and casts once to the parameter dtype. There are no floating-point atomics.
The large forward GEMM, `dZ`, and optional `dL` remain with cuBLAS via PyTorch.
The first iteration used cuBLAS plus a transpose copy for `dX`.

### 2. Remove the backward copy and inference-only waste

The operator profile exposed a 23.4-microsecond `dX` layout copy at
4096-by-4096 / 2048 tokens. Reuse `_project` with transposed `R` to write
`dX` directly in token-major layout. Keep the small `dR` GEMM in cuBLAS.
Do not save `H` during no-grad inference. Bound the final reduction tile to
128 rows and loop over longer reductions, avoiding unbounded register use.

Recorded iteration measurements (BF16, training, microseconds / peak MiB):

| Shape; tokens | Original | PyTorch ablation | Triton v1 | Triton v2 |
|---|---:|---:|---:|---:|
| 4096×4096; 128 | 173.5 / 68.0 | 68.9 / 6.01 | 48.4 / 6.07 | 43.8 / 5.57 |
| 4096×4096; 2048 | 649.9 / 128.0 | 492.2 / 160.01 | 405.0 / 97.01 | 377.0 / 81.51 |
| 14336×4096; 2048 | 2607.4 / 408.0 | 1705.9 / 430.03 | 1411.0 / 299.53 | 1478.1 / 247.03 |

The last row demonstrates a memory improvement with no demonstrated latency
improvement between v1 and v2: timing ranges overlap substantially. Do not
interpret every change in median as a kernel speedup. Raw results:
[`iteration1.json`](profiles/iteration1.json),
[`iteration2.json`](profiles/iteration2.json), and
[original operator profiles](profiles/iteration1/).

## Final measurements

All final rows below use BF16 on GPU 0. Times are microseconds; memory is peak additional allocated MiB. See [final.json](profiles/final.json) for all samples and the PyTorch ablation.

### Forward (no grad)

| Input×output | Tokens | Original µs | Triton µs | Speedup | Original MiB | Triton MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4096×4096 | 1 | 64.7 | 13.6 | 4.76× | 32.016 | 0.016 |
| 4096×4096 | 128 | 75.2 | 17.5 | 4.29× | 35.000 | 2.000 |
| 4096×4096 | 2048 | 259.4 | 165.9 | 1.56× | 80.000 | 32.000 |
| 4096×14336 | 1 | 205.0 | 39.4 | 5.20× | 112.035 | 0.035 |
| 4096×14336 | 128 | 232.2 | 52.8 | 4.40× | 117.500 | 4.500 |
| 4096×14336 | 2048 | 874.9 | 623.6 | 1.40× | 200.000 | 72.000 |
| 14336×4096 | 1 | 210.6 | 44.1 | 4.77× | 112.035 | 0.035 |
| 14336×4096 | 128 | 255.4 | 68.5 | 3.73× | 120.000 | 4.500 |
| 14336×4096 | 2048 | 923.9 | 961.3 | 0.96× | 240.000 | 72.000 |

### Forward + backward

| Input×output | Tokens | Original µs | Triton µs | Speedup | Original MiB | Triton MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4096×4096 | 1 | 171.4 | 37.3 | 4.60× | 64.023 | 0.562 |
| 4096×4096 | 128 | 176.1 | 43.3 | 4.07× | 68.000 | 5.570 |
| 4096×4096 | 2048 | 656.0 | 399.7 | 1.64× | 128.000 | 81.508 |
| 4096×14336 | 1 | 541.8 | 87.6 | 6.18× | 224.043 | 0.582 |
| 4096×14336 | 128 | 544.7 | 132.9 | 4.10× | 230.500 | 8.070 |
| 4096×14336 | 2048 | 2189.1 | 1566.8 | 1.40× | 328.000 | 121.508 |
| 14336×4096 | 1 | 533.5 | 94.0 | 5.68× | 224.062 | 3.699 |
| 14336×4096 | 128 | 559.8 | 155.6 | 3.60× | 235.500 | 18.746 |
| 14336×4096 | 2048 | 2769.2 | 2241.4 | 1.24× | 408.000 | 247.027 |

### Attribution, variability, and numerical error

- 4096x4096 / 128 tokens: original 176.1 µs, PyTorch reassociation 67.4 µs, Triton 43.3 µs. Triton relative to the algebraic ablation: 1.56×.
- 4096x14336 / 128 tokens: original 544.7 µs, PyTorch reassociation 164.5 µs, Triton 132.9 µs. Triton relative to the algebraic ablation: 1.24×.
- 14336x4096 / 2048 tokens: original 2769.2 µs, PyTorch reassociation 1730.4 µs, Triton 2241.4 µs. Triton relative to the algebraic ablation: 0.77×.

For the largest down-projection training case, original samples span 2332–3217 µs and Triton samples span 1795–2298 µs. Variation is large, so the precise speedup is uncertain. Its forward median is slightly slower with Triton in this sweep; its forward memory falls from 240 to 72 MiB. The PyTorch ablation is faster than Triton for this training case. These results support a clear memory reduction, not a universal latency win. Smaller cases have much tighter timing ranges.

- `output` relative L2 error versus the original: 0.311%–0.320%.
- `dx` relative L2 error versus the original: 0.392%–0.409%.
- `dr` relative L2 error versus the original: 0.344%–0.397%.
- `ds` relative L2 error versus the original: 0.352%–0.404%.

After the full sweep, explicit CUDA device guards were added for layers on a
noncurrent GPU. A final recheck with those guards measured 175.5 → 44.3 µs
at 128 tokens and 649.0 → 380.1 µs at 2048 tokens for the 4096×4096 training
case, with unchanged memory peaks. See
[final_operators.json](profiles/final_operators.json) and
[final operator tables](profiles/final_operators/). The JSON includes source
hashes for the finished implementation.

## Measurement method

- Hardware: one NVIDIA H100 NVL, 95,830 MiB reported by `nvidia-smi`, driver
  570.207. Performance uses GPU 0 only; a correctness test also exercises GPU 1. No model weights are downloaded.
- Environment: Python 3.12.0, PyTorch 2.8.0+cu128, Triton 3.4.0, CUDA 12.8.
- Full-rank `output_one_block`; closest input factorization. `4096` uses
  `(n,b,r)=(64,64,64)`; `14336` uses `(112,128,128)`.
- Synthetic identically shared inputs/cores per case, seed 123; singular
  values in `[0.5,1.5]`. No bias in performance cases. `L` is frozen; `X`,
  `R`, and `S` require gradients. Both cores are trainable in correctness tests.
- Forward uses `torch.no_grad()`. Training calls `torch.autograd.grad` with a
  fixed upstream gradient, without accumulating `.grad` or updating parameters.
- Five warmup invocations, followed by three `do_bench_cudagraph` samples with
  `rep=60` milliseconds each. Report the median of these three measurements;
  each sample averages graph replay. Compilation, Python dispatch, data loading,
  and optimizer time are excluded. GPU clocks are not locked.
- BF16/FP16 reduced-precision GEMM reductions and TF32 are disabled. Measure
  temporary memory separately outside CUDA graphs with
  `max_memory_allocated() - memory_allocated_before_call`. This includes
  outputs, gradients, and intermediates, but excludes existing inputs, model
  parameters, optimizer state, allocator reservations, and CUDA context memory.
- Operator tables use `torch.profiler` with CPU/CUDA activities, shapes, and
  memory enabled. Profiling is separate from timed graph runs. Three timing
  samples per row, environment metadata, and numeric errors are kept in JSON.

## Correctness and supported behavior

`tests/test_triton_blocktt.py` checks forward values and gradients of input,
both cores, singular values, and bias against PyTorch. Coverage includes
BF16/FP16, irregular tile tails, one-token inputs, noncontiguous inputs,
absent/frozen/trainable singular values, zero scales, SVD initialization,
long reductions, frozen inputs, repeated parameter updates, autocast, empty
inputs, unchanged state-dict keys, noncurrent CUDA devices, and fallback behavior. Nine test methods
passed on the H100, including their parameterized subcases.

Accuracy is measured as `||actual-reference||₂ / ||reference||₂`, separately
for each tensor. Numerical checks do not establish downstream model quality;
validate task metrics before using the reordered arithmetic in experiments.
FP16 overflow behavior can also differ because scaling occurs elsewhere.

CPU, FP32, noncontiguous core parameters, mismatched tensor dtypes/devices,
nonlinear/gated layers, multiple output blocks, missing Triton, and GPUs
older than compute capability 8 use the original implementation. Matching
BF16/FP16 autocast is supported; mismatching autocast uses the original path.
The custom projection supports first-order gradients only. Higher-order
autograd, `torch.compile`, export, distributed training, and end-to-end model
quality were not benchmarked. QFuRA retains its existing forward path.

## Using and reproducing the backend

Run from the worktree root in a CUDA-enabled environment with Triton and the
repository's dependencies installed. The measured environment was the existing
`randopt` Conda environment.

```python
from fura import BTTLayer, convert_linear_to_btt

# Select when converting a model. Configure trainability as usual afterward.
convert_linear_to_btt(
    model, btt_rank="full", decomp_mode="output_one_block",
    lr_act=False, s_merged_to="keep_trainable", forward_impl="triton",
)

# Or select on existing layers; no parameter/checkpoint layout changes.
for module in model.modules():
    if isinstance(module, BTTLayer):
        module.forward_impl = "triton"  # use "torch" to restore the baseline
```

```bash
python benchmarks/profile_blocktt.py --check
python benchmarks/profile_blocktt.py \
  --backends torch reassociated triton --tokens 1 128 2048 \
  --output docs/profiles/reproduce.json
python benchmarks/profile_blocktt.py \
  --shapes 4096x4096 --tokens 128 --backends torch triton --profile \
  --output docs/profiles/operators.json
```

The design uses Triton's standard tiled `tl.dot` approach and fused epilogues;
see the official [matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).
The optimization decisions and timings above come from this repository's
experiments, not the tutorial's example benchmarks.
