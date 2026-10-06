"""Persistent, single-policy BlockTT rollout for vLLM 0.11 (single GPU).

The worker owns detached factor buffers. No dense BTT weight is reconstructed,
and only trainable factors are copied after installation. vLLM remains responsible
for scheduling, attention, KV cache, sampling and the unchanged model layers.
"""

import os
from functools import partial

import torch
from torch import nn

from .btt_layer import BTTLayer

# Construction-only handoff to the colocated worker. Cleared even on failure.
_pending_sources = None


class BlockTTProjection(nn.Module):
    """Two contractions, with S folded into the smaller core at synchronization."""

    def __init__(self, layer):
        super().__init__()
        if type(layer) is not BTTLayer or layer.lr_act:
            raise ValueError("Native rollout requires plain BTTLayer with lr_act=False")
        for name in ("m", "n", "a", "b", "rank", "in_features", "out_features"):
            setattr(self, name, getattr(layer, name))
        self.scale_right = layer.btt_r.numel() <= layer.btt_l.numel()
        for name in ("btt_r", "btt_l", "bias"):
            value = getattr(layer, name)
            self.register_buffer(name, None if value is None else value.detach().clone())
        self.sync(layer, initial=True)
        self.use_triton = _triton_enabled(self.btt_r) and self.m == 1

    @torch.no_grad()
    def sync(self, layer, initial=False):
        if tuple(getattr(layer, k) for k in ("m", "n", "a", "b", "rank")) != (
            self.m, self.n, self.a, self.b, self.rank
        ):
            raise ValueError("BlockTT layout changed; rebuild the rollout engine")
        s = layer.btt_s
        s_changed = s is not None and (initial or s.requires_grad)
        copied = 0
        for name, scaled in (("btt_r", self.scale_right), ("btt_l", not self.scale_right)):
            src = getattr(layer, name)
            if initial or src.requires_grad or (scaled and s_changed):
                value = src.detach()
                if scaled and s is not None:
                    if name == "btt_r":
                        value = (value.reshape(self.n, self.b, self.m, self.rank)
                                 * s.permute(1, 0, 2).unsqueeze(1)).reshape_as(src)
                    else:
                        value = (value.reshape(self.m, self.n, self.rank, self.a)
                                 * s.unsqueeze(-1)).reshape_as(src)
                getattr(self, name).copy_(value)
                copied += src.numel() * src.element_size()
        if self.bias is not None and (initial or layer.bias.requires_grad):
            self.bias.copy_(layer.bias)
            copied += layer.bias.numel() * layer.bias.element_size()
        return copied

    def forward(self, x):
        if self.use_triton:
            # S is already folded into a core, so no activation scale is needed.
            from .triton_blocktt import blocktt_triton
            return blocktt_triton(x, self.btt_r, self.btt_l, None, self.bias)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.n, self.b).transpose(0, 1)
        inner = torch.bmm(x, self.btt_r)
        inner = inner.reshape(self.n, -1, self.m, self.rank).permute(2, 1, 0, 3)
        out = torch.bmm(inner.reshape(self.m, -1, self.n * self.rank), self.btt_l)
        out = out.permute(1, 0, 2).reshape(*shape, self.out_features)
        return out if self.bias is None else out + self.bias


def _triton_enabled(tensor):
    """Fused Triton projection for m=1 layouts; FURA_VLLM_TRITON=0 disables it."""
    if os.environ.get("FURA_VLLM_TRITON", "1") == "0":
        return False
    if not (tensor.is_cuda and tensor.dtype in (torch.float16, torch.bfloat16)):
        return False
    if torch.cuda.get_device_capability(tensor.device)[0] < 8:
        return False
    import importlib.util
    return importlib.util.find_spec("triton") is not None


class PackedBlockTTLinear(nn.Module):
    """Preserve vLLM's packed projection order and (output, bias) contract."""

    def __init__(self, original, parts):
        super().__init__()
        self.parts = nn.ModuleList(parts)
        self.return_bias = original.return_bias
        if original.skip_bias_add:
            raise ValueError("Native BlockTT does not support skip_bias_add=True")

    def forward(self, x):
        values = [part(x) for part in self.parts]
        out = values[0] if len(values) == 1 else torch.cat(values, dim=-1)
        return (out, None) if self.return_bias else out


def _install(model, sources):
    mapping = getattr(model, "packed_modules_mapping", {})
    replacements, targets = [], {}
    # Validate and prepare everything before mutating the worker model.
    for path, original in list(model.named_modules()):
        parent, _, leaf = path.rpartition(".")
        names = mapping.get(leaf, [leaf])
        paths = [f"{parent}.{name}" if parent else name for name in names]
        if not any(name in sources for name in paths):
            continue
        if type(original).__name__ not in {
            "QKVParallelLinear", "MergedColumnParallelLinear", "RowParallelLinear",
            "ColumnParallelLinear", "ReplicatedLinear",
        }:
            raise ValueError(f"Unsupported vLLM projection {path}: {type(original).__name__}")
        if getattr(original, "tp_size", 1) != 1:
            raise ValueError("Native BlockTT currently requires tensor_parallel_size=1")
        if type(original.quant_method).__name__ != "UnquantizedLinearMethod":
            raise ValueError("Native BlockTT currently requires unquantized vLLM weights")
        sizes = getattr(original, "output_sizes", [original.output_size])
        if len(sizes) != len(paths):
            raise ValueError(f"Unsupported packed layout at {path}")
        parts, offset = [], 0
        for name, size in zip(paths, sizes):
            if name in sources:
                source = sources[name]
                if (source.in_features, source.out_features) != (original.input_size, size):
                    raise ValueError(f"Projection shape mismatch at {name}")
                if source.btt_r.device != original.weight.device or source.btt_r.dtype != original.weight.dtype:
                    raise ValueError(f"Training and rollout device/dtype must match at {name}")
                part = BlockTTProjection(source)
                targets[name] = part
            else:
                part = nn.Linear(original.input_size, size, bias=original.bias is not None,
                                 device=original.weight.device, dtype=original.weight.dtype)
                with torch.no_grad():
                    part.weight.copy_(original.weight[offset:offset + size])
                    if part.bias is not None:
                        part.bias.copy_(original.bias[offset:offset + size])
                part.requires_grad_(False)
            parts.append(part)
            offset += size
        replacements.append((path, PackedBlockTTLinear(original, parts)))
    if set(targets) != set(sources):
        raise ValueError(f"Unmapped BlockTT projections: {sorted(set(sources) - set(targets))}")
    for path, replacement in replacements:
        parent, _, leaf = path.rpartition(".")
        setattr(model.get_submodule(parent), leaf, replacement)
    # A plain dict avoids registering the same buffers twice in state_dict.
    model._fura_targets = targets
    return len(targets)


def _sync(model, sources):
    return sum(target.sync(sources[name]) for name, target in model._fura_targets.items())


def configure_native_vllm():
    """Must run before constructing/importing the vLLM engine."""
    from importlib.metadata import version
    if version("vllm").split("+")[0] != "0.11.0":
        raise RuntimeError("Native BlockTT rollout is validated with vllm==0.11.0")
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def create_blocktt_llm(source_model, *, eager=False, **kwargs):
    """Install factors before vLLM memory profiling, warmup and graph capture."""
    global _pending_sources
    configure_native_vllm()
    from vllm import LLM

    if _pending_sources is not None:
        raise RuntimeError("Concurrent BlockTT engine construction is unsupported")
    sources = _get_sources(source_model)
    max_seqs = kwargs.get("max_num_seqs", 256)
    sizes = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= max_seqs]
    _pending_sources = sources
    try:
        llm = LLM(
            **kwargs, tensor_parallel_size=1, distributed_executor_backend="uni",
            worker_cls="fura.vllm_worker.BlockTTWorker", enforce_eager=eager,
            compilation_config=0 if eager else {
                "level": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": sizes,
            }, enable_prefix_caching=False,
        )
    finally:
        _pending_sources = None
    llm._fura_rollout = BlockTTRollout(llm, source_model)
    return llm


def _get_sources(model):
    sources = {name: layer for name, layer in model.named_modules() if isinstance(layer, BTTLayer)}
    if not sources:
        raise ValueError("No canonical BTTLayer found; use dense rollout for calibrated BTT")
    covered = {id(p) for layer in sources.values() for p in layer.parameters()}
    extra = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in covered]
    if extra:
        raise ValueError(f"Native BlockTT cannot synchronize non-BTT trainables: {extra}")
    return sources


class BlockTTRollout:
    """Synchronous, colocated policy updates through vLLM's apply_model API.

    Use create_blocktt_llm to install before CUDA-graph capture, or construct an
    eager engine with compilation_config=0, TP=1 and prefix caching disabled.
    Generation must finish before sync; concurrent updates
    and concurrent policies are deliberately unsupported.
    """

    def __init__(self, llm, model):
        config = llm.llm_engine.vllm_config
        if (config.parallel_config.tensor_parallel_size != 1
                or config.parallel_config.pipeline_parallel_size != 1
                or config.cache_config.enable_prefix_caching
                or config.compilation_config.level != 0
                or os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"):
            raise ValueError("BlockTT requires TP=PP=1, compilation=0, no prefix cache, in-process V1")
        self.llm = llm
        self.sources = _get_sources(model)
        installed = llm.apply_model(lambda worker_model: hasattr(worker_model, "_fura_targets"))
        if not all(installed):
            if not config.model_config.enforce_eager:
                raise ValueError("Use create_blocktt_llm to install BlockTT before graph capture")
            llm.apply_model(partial(_install, sources=self.sources))

    @torch.inference_mode()
    def sync(self):
        # No step-number cache: evaluation and the final update can share a step.
        return sum(self.llm.apply_model(partial(_sync, sources=self.sources)))
