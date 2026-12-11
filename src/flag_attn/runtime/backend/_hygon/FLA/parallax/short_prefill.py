# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import update_wrapper

import torch
import triton
import triton.language as tl
from triton.runtime.jit import JITFunction

from .dense_prefill import parallax_dense_prefill
from .short_prefill_t111 import parallax_short_prefill_t111


@triton.jit(do_not_specialize=["T"])
def _parallax_short_prefill_rect(q, r, k, v, o, scale, T, H: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr):
    """Assign each CTA 16 query rows and compute the causal KV prefix in one pass."""
    head = tl.program_id(1)
    rows = tl.program_id(0) * BQ + tl.arange(0, BQ)
    cols = tl.arange(0, BS)
    features = tl.arange(0, 64)
    qr = (rows[:, None] * H + head) * 64 + features[None, :]
    kv = (cols[:, None] * H + head) * 64 + features[None, :]
    qv = tl.load(q + qr, rows[:, None] < T, 0)
    rv = tl.load(r + qr, rows[:, None] < T, 0)
    kk = tl.load(k + kv, cols[:, None] < T, 0)
    vv = tl.load(v + kv, cols[:, None] < T, 0)
    logits = tl.dot(qv, tl.trans(kk), out_dtype=tl.float32) * (scale * 1.4426950216)
    logits = tl.where((rows[:, None] >= cols[None, :]) & (cols[None, :] < T), logits, -float("inf"))
    p = tl.math.exp2(logits - tl.max(logits, axis=1, keep_dims=True))
    pr = p * tl.dot(rv, tl.trans(kk), out_dtype=tl.float32)
    inv = 1.0 / tl.sum(p, axis=1, keep_dims=True)
    barv = tl.dot(p.to(vv.dtype), vv, out_dtype=tl.float32) * inv
    output = barv + tl.sum(pr, axis=1, keep_dims=True) * inv * barv
    output -= tl.dot(pr.to(vv.dtype), vv, out_dtype=tl.float32) * inv
    tl.store(o + qr, output.to(o.dtype.element_ty), rows[:, None] < T)


def _compile(index, inputs):
    from .parallel import (
        parallel_parallax_fwd_kernel,
        parallel_parallax_fwd_kernel_short,
        parallel_parallax_fwd_kernel_short_multi,
    )

    if torch.cuda.device_count() != 1 or torch.cuda.is_current_stream_capturing():
        return None
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != "gfx936" or target.warp_size != 64:
        return None

    q, r, k, v = inputs
    batch, length, heads, dim = q.shape
    out = torch.empty_like(q)
    compact = index in (1, 5, 6, 7, 8)
    if index == 1:
        kernel = _parallax_short_prefill_rect
        grid = (4, 1)
        waves = 4
        args = (q, r, k, v, out, 0.125, length)
        options = dict(H=1, BQ=16, BS=64, num_warps=waves, num_stages=1)
    elif index < 3:
        single_tile = index == 0
        kernel = parallel_parallax_fwd_kernel_short if single_tile else parallel_parallax_fwd_kernel_short_multi
        grid = (1 if single_tile else 2, heads)
        waves = 1 if single_tile else 4
        args = (q, r, k, v, out, out, out, out, out, 0.125, length)
        options = dict(
            HQ=heads, H=heads, G=1, K=64, BK=64, BT=16 if single_tile else 64,
            WINDOW_SIZE_LEFT=-1, STORE_AUX=False, num_warps=waves,
            num_stages=1 if single_tile else 2,
        )
        if not single_tile:
            options["NT"] = 2
    elif index in (5, 6, 8):
        kernel = parallax_dense_prefill
        block = 64
        tiles = length // block
        grid = (tiles * batch * heads, 1)
        waves = 4
        args = (q, r, k, v, out, dim**-0.5, length)
        options = dict(B=batch, H=k.shape[2], HQ=heads, D=dim, NT=tiles, BLOCK=block,
                       num_warps=waves, num_stages=1)
        if index == 8:
            options["KV_GROUPS"] = 8
    elif index == 7:
        kernel = parallax_short_prefill_t111
        block, channels, waves = 32, 64, 2
        grid = (triton.cdiv(length, block) * triton.cdiv(dim, channels), batch * heads)
        args = (q, r, k, v, out, dim**-0.5, length)
        options = dict(D=dim, H=heads, Q=block, V=channels, num_warps=waves, num_stages=1)
    else:
        kv_heads = k.shape[2]
        group = heads // kv_heads
        kernel = parallel_parallax_fwd_kernel
        while not isinstance(kernel, JITFunction):
            kernel = kernel.fn
        reordered = group > 1
        waves = 4
        grid = (length // 64 * group, batch * kv_heads) if reordered else (length // 64, batch * heads)
        args = (q, r, k, v, out, out, out, out, out, dim**-0.5, None, None, length)
        options = dict(
            HQ=heads, H=kv_heads, G=group, K=dim, BK=dim, BT=64, BS=64,
            WINDOW_SIZE_LEFT=-1, IS_VARLEN=False, STORE_AUX=False, FUSE_PV_ROWS=False,
            CTA_ORDER_GQA=reordered, KV_CACHE_CG=False, num_warps=waves,
            num_stages=2 if index == 4 else 1,
        )
    if kernel.pre_run_hooks:
        return None
    compiled = kernel.warmup(*args, grid=grid, **options)
    if compiled is None:
        return None
    meta = compiled.metadata
    abi = [arg for arg in compiled.src.signature.values() if arg != "constexpr"]
    if (
        abi != ["*bf16"] * (5 if compact else 9) + ["fp32", "i32"]
        or meta.num_ctas != 1 or meta.launch_cooperative_grid
        or meta.global_scratch_size != 0 or meta.profile_scratch_size != 0
    ):
        return None
    compiled[(grid[0], grid[1], 1)]  # Initialize the HIP module and function.
    return compiled.function, *grid, waves * 64, meta.shared, compact, compiled, kernel.pre_run_hooks


def install(fallback):
    """Wrap the public facade when the matching optional HIP host launcher is built."""
    if triton.__version__ != "3.7.0" or torch.__version__.split("+")[0] != "2.13.0":
        return fallback
    if not (torch.version.hip or "").startswith("7.2."):
        return fallback
    try:
        from flag_attn_parallax_short_hip_api import ShortPrefill
    except ImportError:
        return fallback
    from flag_attn.runtime.backend._hygon import device

    return update_wrapper(ShortPrefill(fallback, _compile, triton.knobs.runtime, device), fallback, updated=())
