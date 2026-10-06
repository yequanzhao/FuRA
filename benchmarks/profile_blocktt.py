"""Reproducible single-layer FuRA benchmarks. Run from the repository root."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import triton
from triton.testing import do_bench_cudagraph

from fura import BTTLayer
from fura.triton_blocktt import blocktt_reassociated


def make_layer(din, dout, dtype):
    layer = BTTLayer(din, dout, "full", bias=False, lr_act=False,
                     decomp_mode="output_one_block").to("cuda", dtype)
    # Isolate execution, not the costly SVD initialization. Use moderate,
    # nonconstant singular values and identical tensors for every backend.
    layer.btt_s = torch.nn.Parameter(
        torch.rand((1, layer.n, layer.rank), device="cuda", dtype=dtype) + 0.5
    )
    layer.btt_l.requires_grad_(False)
    return layer


def relative_error(actual, expected):
    a, b = actual.float(), expected.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def benchmark(args):
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    dtype = getattr(torch, args.dtype)
    results = []
    for shape in args.shapes:
        din, dout = map(int, shape.split("x"))
        for tokens in args.tokens:
            layer = make_layer(din, dout, dtype)
            x = torch.randn((tokens, din), device="cuda", dtype=dtype, requires_grad=True)
            dy = torch.randn((tokens, dout), device="cuda", dtype=dtype)
            targets = (x, layer.btt_r, layer.btt_s)
            layer.forward_impl = "torch"
            expected = layer(x)
            expected_grads = torch.autograd.grad(expected, targets, dy)
            expected = expected.detach()
            for backend in args.backends:
                layer.forward_impl = "triton" if backend == "triton" else "torch"

                def forward():
                    if backend == "reassociated":
                        return blocktt_reassociated(x, layer.btt_r, layer.btt_l, layer.btt_s)
                    return layer(x)

                y = forward()
                grads = torch.autograd.grad(y, targets, dy)
                errors = {"output": relative_error(y, expected)}
                errors.update({name: relative_error(a, b) for name, a, b in
                               zip(("dx", "dr", "ds"), grads, expected_grads)})
                if max(errors.values()) > 0.025:
                    raise AssertionError(f"Numerical error exceeds 2.5%: {errors}")
                del y, grads
                for mode in ("forward", "forward_backward"):
                    def run():
                        if mode == "forward":
                            with torch.no_grad():
                                return forward()
                        return torch.autograd.grad(forward(), targets, dy)

                    for _ in range(5):
                        run()
                    torch.cuda.synchronize()
                    samples = [do_bench_cudagraph(run, rep=args.rep) for _ in range(3)]
                    gc.collect()
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    outputs = run()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() - before
                    del outputs
                    row = dict(shape=shape, tokens=tokens, n=layer.n, b=layer.b,
                               rank=layer.rank, backend=backend, mode=mode,
                               ms=sorted(samples)[1], samples_ms=samples,
                               peak_extra_mib=peak / 2**20, relative_l2_error=errors)
                    results.append(row)
                    print(json.dumps(row), flush=True)
                    if args.profile:
                        with torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=True, profile_memory=True,
                        ) as prof:
                            run()
                            torch.cuda.synchronize()
                        directory = Path(args.output).with_suffix("")
                        directory.mkdir(parents=True, exist_ok=True)
                        path = directory / f"{shape}-{tokens}-{backend}-{mode}.txt"
                        path.write_text(prof.key_averages().table(
                            sort_by="self_cuda_time_total", row_limit=25))
            del expected, expected_grads, x, dy, targets, layer
            gc.collect()
            torch.cuda.empty_cache()
    output = dict(
        environment=dict(torch=torch.__version__, triton=triton.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                         python=platform.python_version(), dtype=args.dtype,
                         device=os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
                         time=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
        source_sha256={path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                       for path in ("fura/btt_layer.py", "fura/triton_blocktt.py")},
        method="median of three CUDA-graph timings; warmed; allocator peak outside graphs",
        arguments=vars(args), results=results,
    )
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", default=["4096x4096", "4096x14336", "14336x4096"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[128, 2048])
    parser.add_argument("--backends", nargs="+", choices=["torch", "reassociated", "triton"],
                        default=["torch", "reassociated", "triton"])
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--rep", type=int, default=60)
    parser.add_argument("--output", default="docs/profiles/blocktt.json")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--check", action="store_true", help="Run correctness tests instead of profiling")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; no GPU timings were collected.")
    if args.check:
        import unittest
        suite = unittest.defaultTestLoader.discover("tests", pattern="test_triton_blocktt.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(not result.wasSuccessful())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    benchmark(args)
