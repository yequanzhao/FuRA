"""Optional kernels for linear, output-one-block FuRA (no quantization).

Scale the small activation, rather than materializing the scaled large core.
This is equivalent in real arithmetic, but changes low-precision rounding.
Triton is imported only when this backend is explicitly selected on CUDA.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


# Token counts vary per batch; keep them runtime values to avoid recompiling.
@triton.jit(do_not_specialize=["T"])
def _project(
    X, R, S, H, Z, T, N: tl.constexpr, B: tl.constexpr,
    K: tl.constexpr, HAS_S: tl.constexpr, SAVE_H: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BB: tl.constexpr,
    TRANSPOSE_R: tl.constexpr = False,
):
    """X[T,N,B] @ R[N,B,K], directly into token-major Z[T,N,K]."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n = tl.program_id(2)
    b = tl.arange(0, BB)
    acc = tl.zeros((BT, BK), tl.float32)
    for start in range(tl.cdiv(B, BB)):
        bb = start * BB + b
        x = tl.load(X + (t[:, None] * N + n) * B + bb[None, :],
                    (t[:, None] < T) & (bb[None, :] < B), 0)
        if TRANSPOSE_R:
            r_off = n * B * K + k[None, :] * B + bb[:, None]
        else:
            r_off = (n * B + bb[:, None]) * K + k[None, :]
        r = tl.load(R + r_off,
                    (bb[:, None] < B) & (k[None, :] < K), 0)
        acc = tl.dot(x, r, acc)
    # Match the intermediate rounding of the reassociated PyTorch reference.
    h = acc.to(Z.dtype.element_ty)
    offsets = (t[:, None] * N + n) * K + k[None, :]
    mask = (t[:, None] < T) & (k[None, :] < K)
    if SAVE_H:
        tl.store(H + offsets, h, mask)
    if HAS_S:
        s = tl.load(S + n * K + k, k < K, 0).to(tl.float32)
        z = h.to(tl.float32) * s[None, :]
    else:
        z = h
    tl.store(Z + offsets, z, mask)


@triton.jit(do_not_specialize=["T"])
def _scale_backward(
    DZ, H, S, DH, PARTIAL, T, D: tl.constexpr,
    NEED_S: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    off = t[:, None] * D + d[None, :]
    mask = (t[:, None] < T) & (d[None, :] < D)
    dz = tl.load(DZ + off, mask, 0).to(tl.float32)
    s = tl.load(S + d, d < D, 0).to(tl.float32)
    tl.store(DH + off, dz * s[None, :], mask)
    if NEED_S:
        h = tl.load(H + off, mask, 0).to(tl.float32)
        # PyTorch's multiply rounds to the activation dtype before reduction.
        product = (dz * h).to(DZ.dtype.element_ty).to(tl.float32)
        ds = tl.sum(product, axis=0)
        tl.store(PARTIAL + tl.program_id(0) * D + d, ds, d < D)


@triton.jit(do_not_specialize=["ROWS"])
def _sum_partials(P, S, D: tl.constexpr, ROWS,
                  BR: tl.constexpr, BD: tl.constexpr):
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    rows = tl.arange(0, BR)
    total = tl.zeros((BR, BD), tl.float32)
    for start in range(tl.cdiv(ROWS, BR)):
        rr = start * BR + rows
        p = tl.load(P + rr[:, None] * D + d[None, :],
                    (rr[:, None] < ROWS) & (d[None, :] < D), 0)
        total += p
    tl.store(S + d, tl.sum(total, axis=0), d < D)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, s, track_grad):
        tokens, n, b = x.shape
        k = r.shape[-1]
        z = torch.empty((tokens, n, k), device=x.device, dtype=x.dtype)
        need_s = track_grad and s is not None and ctx.needs_input_grad[2]
        h = torch.empty_like(z) if need_s else None
        with torch.cuda.device(x.device):
            _project[(triton.cdiv(tokens, 32), triton.cdiv(k, 64), n)](
                x, r, s, h, z, tokens, n, b, k, s is not None, need_s,
                32, 64, 32, num_warps=4,
            )
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None,
                              r if ctx.needs_input_grad[0] else None, s, h)
        ctx.shape = (tokens, n, b, k)
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, dz):
        x, r, s, h = ctx.saved_tensors
        tokens, n, b, k = ctx.shape
        with torch.cuda.device(dz.device):
            dz = dz.contiguous()
            ds = None
            if s is None:
                dh = dz
            else:
                dh = torch.empty_like(dz)
                rows = triton.cdiv(tokens, 32)
                partial = torch.empty((rows, n * k), device=dz.device, dtype=torch.float32) if h is not None else None
                _scale_backward[(rows, triton.cdiv(n * k, 128))](
                    dz, h, s, dh, partial, tokens, n * k, h is not None,
                    32, 128, num_warps=4,
                )
                if h is not None:
                    ds = torch.empty_like(s)
                    _sum_partials[(triton.cdiv(n * k, 64),)](
                        partial, ds, n * k, rows, min(128, triton.next_power_of_2(rows)), 64,
                        num_warps=4,
                    )
            dh_n = dh.transpose(0, 1)
            dx = None
            if ctx.needs_input_grad[0]:
                dx = torch.empty((tokens, n, b), device=dz.device, dtype=dz.dtype)
                _project[(triton.cdiv(tokens, 32), triton.cdiv(b, 64), n)](
                    dh, r, None, None, dx, tokens, n, k, b, False, False,
                    32, 64, 32, True, num_warps=4,
                )
            dr = torch.bmm(x.permute(1, 2, 0), dh_n) if ctx.needs_input_grad[1] else None
            return dx, dr, ds, None



def blocktt_triton(x, r, l, s=None, bias=None):
    """Linear output-one-block forward; first-order autograd for every input.

    The caller validates the supported layout/dtypes. cuBLAS handles the large
    GEMM and its gradients; Triton fuses the small projection, layout, and scale.
    """
    shape = x.shape
    n, b, _ = r.shape
    x = x.reshape(-1, n, b).contiguous()
    z = _Projection.apply(x, r, s, torch.is_grad_enabled())
    out = torch.mm(z.flatten(1), l[0])
    if bias is not None:
        out = out + bias
    return out.reshape(*shape[:-1], l.shape[-1])


def blocktt_reassociated(x, r, l, s=None, bias=None):
    """Pure PyTorch ablation: same arithmetic order as the Triton backend."""
    shape = x.shape
    n, b, k = r.shape
    h = torch.bmm(x.reshape(-1, n, b).transpose(0, 1).contiguous(), r)
    h = h.transpose(0, 1).contiguous()
    if s is not None:
        h = h * s.reshape(1, n, k)
    out = torch.mm(h.flatten(1), l[0])
    if bias is not None:
        out = out + bias
    return out.reshape(*shape[:-1], l.shape[-1])
