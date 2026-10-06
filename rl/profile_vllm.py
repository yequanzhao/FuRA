"""Profile dense-refresh FuRA, native FuRA, and vLLM's native LoRA kernels.

Run each --mode in a fresh process. Results include warm synchronized wall-clock
timings; model loading, decomposition and first-use kernel compilation are excluded.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM

from fura.btt_layer import BTTLayer, configure_blocktt_trainability, convert_linear_to_btt
from fura.vllm import BlockTTRollout, configure_native_vllm, create_blocktt_llm


def measure(fn, repeats):
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(values), "samples_ms": values}


def load_dense(worker_model, source):
    def weights():
        covered = set()
        for name, layer in source.named_modules():
            if isinstance(layer, BTTLayer):
                covered.add(name)
                yield name + ".weight", layer.materialize_dense_weight()
                if layer.bias is not None:
                    yield name + ".bias", layer.bias
        for name, param in source.named_parameters():
            if name.rpartition(".")[0] not in covered:
                yield name, param.detach()
    worker_model.load_weights(weights())


def install_lora(worker, tensors, helper):
    from vllm.lora.models import LoRAModel
    manager = worker.model_runner.lora_manager._adapter_manager
    # vLLM scales B in-place, so never hand it a training parameter alias.
    detached = {name: tensor.detach().clone() for name, tensor in tensors.items()}
    adapter = LoRAModel.from_lora_tensors(
        1, detached, helper, device="cuda", dtype=torch.bfloat16,
        embedding_padding_modules=[],
    )
    manager.remove_adapter(1)
    manager.add_adapter(adapter)
    manager.activate_adapter(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["fura", "fura-native", "fura-dense", "lora"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--native-impl", choices=["triton", "torch"], default="triton",
                        help="Native FuRA projection kernel inside vLLM")
    parser.add_argument("--factorize-by-head", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["FURA_VLLM_TRITON"] = "1" if args.native_impl == "triton" else "0"
    # Use the same torch sampler for every backend, without optional FlashInfer JIT.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    configure_native_vllm()
    from vllm import LLM, SamplingParams

    torch.manual_seed(args.seed)
    source = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if args.graphs and args.mode == "fura":
        parser.error("Use separate fura-native / fura-dense processes for graph profiling")
    if args.mode.startswith("fura"):
        convert_linear_to_btt(source, "full", decomp_mode="output_one_block", include_names=targets,
                              s_merged_to="keep_trainable", train_position="small",
                              factorize_by_head=args.factorize_by_head, model_config=source.config)
        configure_blocktt_trainability(source, train_singular_values=True)
    else:
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from vllm.lora.peft_helper import PEFTHelper
        from vllm.lora.request import LoRARequest
        source = get_peft_model(source, LoraConfig(r=args.lora_rank, lora_alpha=32,
                                                 target_modules=targets, lora_dropout=0))
        # Nonzero B exercises actual adaptation, not the initial zero update.
        with torch.no_grad():
            for name, p in source.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.001)
        helper = PEFTHelper(r=args.lora_rank, lora_alpha=32, target_modules=targets)
        tensors = get_peft_model_state_dict(source)
        request = LoRARequest("profile", 1, "in-memory")

    common = dict(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.35,
                  max_model_len=args.prompt_tokens + args.output_tokens + 16,
                  max_num_batched_tokens=4096, max_num_seqs=max(args.batches),
                  seed=args.seed, disable_log_stats=True)
    if args.mode == "fura-native":
        llm = create_blocktt_llm(source, eager=not args.graphs, **common)
    else:
        compilation = {"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                       "cudagraph_capture_sizes": [n for n in (1, 2, 4, 8, 16, 32, 64, 128)
                                                   if n <= max(args.batches)]}
        llm = LLM(**common, tensor_parallel_size=1, enforce_eager=not args.graphs,
                  compilation_config=compilation if args.graphs else 0, enable_prefix_caching=False,
                  distributed_executor_backend="uni", enable_lora=args.mode == "lora",
                  max_lora_rank=args.lora_rank)
    report = {"args": vars(args), "torch": torch.__version__, "vllm": "0.11.0",
              "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16", "eager": not args.graphs,
              "trainable_params": sum(p.numel() for p in source.parameters() if p.requires_grad),
              "results": {}}

    def generate(batch, length, logprobs=None):
        # Identical token IDs for all backends; fixed length and ignore_eos avoid
        # model-dependent response length confounding the speed comparison.
        prompts = [{"prompt_token_ids": [100 + i % 100] + [100] * (args.prompt_tokens - 1)}
                   for i in range(batch)]
        return llm.generate(prompts, SamplingParams(temperature=0, max_tokens=length,
                            ignore_eos=True, logprobs=logprobs), use_tqdm=False,
                            lora_request=request if args.mode == "lora" else None)

    def profile(name, sync):
        sync()
        row = {"sync": measure(sync, max(5, args.repeats)), "batches": {}}
        for batch in args.batches:
            generate(batch, args.output_tokens)
            prefill = measure(lambda: generate(batch, 1), args.repeats)
            rollout = measure(lambda: generate(batch, args.output_tokens), args.repeats)
            row["batches"][batch] = {"prefill_plus_one_token": prefill, "rollout": rollout,
                "output_tokens_per_s": batch * args.output_tokens / (rollout["median_ms"] / 1000),
                "sync_plus_rollout_ms": row["sync"]["median_ms"] + rollout["median_ms"]}
        row["allocated_gpu_bytes"] = torch.cuda.memory_allocated()
        report["results"][name] = row

    with torch.inference_mode():
        if args.mode == "fura-native":
            profile("fura_native", llm._fura_rollout.sync)
            report["steady_state_copy_bytes"] = llm._fura_rollout.sync()
        elif args.mode == "fura-dense":
            profile("fura_dense", lambda: llm.apply_model(lambda model: load_dense(model, source)))
        elif args.mode == "fura":
            dense_sync = lambda: llm.apply_model(lambda model: load_dense(model, source))
            profile("fura_dense", dense_sync)
            reference = generate(1, 1, logprobs=20)[0].outputs[0]
            rollout = BlockTTRollout(llm, source)
            profile("fura_native", rollout.sync)
            actual = generate(1, 1, logprobs=20)[0].outputs[0]
            shared = set(reference.logprobs[0]) & set(actual.logprobs[0])
            report["correctness"] = {
                "first_token_equal": reference.token_ids == actual.token_ids,
                "shared_top20": len(shared),
                "max_shared_logprob_error": max(abs(reference.logprobs[0][i].logprob
                                                     - actual.logprobs[0][i].logprob) for i in shared),
                "steady_state_copy_bytes": rollout.sync(),
            }
            # Check an actual optimizer-like mutation reaches the worker.
            layer = next(iter(rollout.sources.values()))
            layer.btt_r.add_(0.001)
            rollout.sync()
            x = torch.randn(4, layer.in_features, device="cuda", dtype=torch.bfloat16)
            name = next(iter(rollout.sources))
            expected = layer(x)
            observed = llm.apply_model(lambda model: model._fura_targets[name](x))[0]
            report["correctness"]["updated_layer_relative_l2"] = (
                (observed.float() - expected.float()).norm() / expected.float().norm()).item()
            torch.testing.assert_close(observed.float(), expected.float(), rtol=0.05, atol=0.05)
        else:
            sync = lambda: llm.collective_rpc(install_lora, args=(tensors, helper))
            profile("lora_native", sync)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
