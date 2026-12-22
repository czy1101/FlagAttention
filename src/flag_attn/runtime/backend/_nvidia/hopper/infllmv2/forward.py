# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Hopper InfLLM-V2 inference, with optional TMA/WGMMA and radix kernels."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from flag_attn.infllmv2 import forward as generic
from flag_attn.infllmv2 import operator
from flag_attn.infllmv2.operator import InfLLMV2Config
from flag_attn.runtime import torch_device_fn
from flag_attn.runtime.backend._nvidia.infllmv2 import (
    _dense_packed,
    select_blocks,
    sparse_attention,
    stage1,
)

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor
except (ImportError, AttributeError):
    tle = None
    TensorDescriptor = None

# Standard Triton inference is available on Hopper even without TLE.
HAS_TLE = all(hasattr(getattr(tle, "gpu", None), name) for name in (
    "alloc", "local_ptr", "alloc_barriers", "barrier_wait", "barrier_arrive",
    "copy", "wgmma", "wgmma_wait", "smem", "READY",
))


def _descriptor_allocator(size: int, align: int, stream: Optional[int]):
    del align, stream
    return torch.empty(size, dtype=torch.int8, device=triton.runtime.driver.active.get_active_torch_device())


@triton.autotune(
    configs=[
        triton.Config({"block_q": 4, "block_n": 128}, num_warps=4, num_stages=1),
        triton.Config({"block_q": 8, "block_n": 128}, num_warps=4, num_stages=1),
    ],
    key=["d", "tune_key"],
    cache_results=True,
)
@triton.jit
def _stage1_tle_hopper_kernel(
    q_ptr,
    desc_k1,
    desc_k2,
    out_ptr,
    cu_q_ptr,
    cu_k1_ptr,
    cu_k2_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    max_k1,
    scale,
    k1_stride: tl.constexpr,
    k2_stride: tl.constexpr,
    causal: tl.constexpr,
    tune_key: tl.constexpr,
    block_q: tl.constexpr,
    block_n: tl.constexpr,
):
    """Long-prefill Stage1: register Q, TMA K tiles and Hopper WGMMA."""
    q_local_start = tl.program_id(0) * block_q
    batch = tl.program_id(1)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local_start >= q_end:
        return
    k1_start = tl.load(cu_k1_ptr + batch)
    k1_end = tl.load(cu_k1_ptr + batch + 1)
    k2_start = tl.load(cu_k2_ptr + batch)
    k2_end = tl.load(cu_k2_ptr + batch + 1)
    k1_len = k1_end - k1_start
    k2_len = k2_end - k2_start
    q_len = q_end - q_start

    offs_q = tl.arange(0, block_q)
    offs_g = tl.arange(0, group)
    offs_d = tl.arange(0, d)
    q_local = q_local_start + offs_q
    q_index = q_start.to(tl.int64) + q_local
    q_mask = q_index < q_end
    qv = tl.load(
        q_ptr
        + q_index[:, None, None] * hq * d
        + offs_g[None, :, None] * d
        + offs_d[None, None, :],
        mask=q_mask[:, None, None],
        other=0.0,
    )
    q_flat = tl.reshape(qv, [block_q * group, d])

    # Both passes reuse a two-slot K pipeline. Distinct barrier sets restart
    # phase numbering between K2 and K1; the 32 KiB data allocation is shared.
    k_smem = tle.gpu.alloc([2, block_n, d], dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem)
    k2_empty = tle.gpu.alloc_barriers(2, arrive_count=1, init=tle.gpu.READY)
    k2_full = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=block_n * d * 2)
    k1_empty = tle.gpu.alloc_barriers(2, arrive_count=1, init=tle.gpu.READY)
    k1_full = tle.gpu.alloc_barriers(2, arrive_count=1, expect_bytes=block_n * d * 2)

    m = tl.full((block_q, group), float("-inf"), tl.float32)
    l = tl.zeros((block_q, group), tl.float32)
    coarse_stride = tl.where(k1_len == k2_len, k1_stride, k2_stride)
    coarse_q_len = tl.maximum(0, q_len - coarse_stride + 1) // coarse_stride
    coarse_right = tl.maximum(0, (q_local + 1) // coarse_stride - 1 + k2_len - coarse_q_len)
    offs_n = tl.arange(0, block_n)
    tle.gpu.barrier_wait(k2_empty[0], phaseIdx=0)
    tle.gpu.copy(desc_k2, k_smem.slot(0), [block_n, d], [k2_start, 0], barrier=k2_full[0])
    for start_n in tl.range(0, k2_len, block_n):
        tile = start_n // block_n
        buf = tile % 2
        phase = tile // 2
        tle.gpu.barrier_wait(k2_full[buf], phaseIdx=phase)
        if start_n + block_n < k2_len:
            next_tile = tile + 1
            next_buf = next_tile % 2
            next_phase = next_tile // 2
            tle.gpu.barrier_wait(k2_empty[next_buf], phaseIdx=next_phase)
            tle.gpu.copy(
                desc_k2, k_smem.slot(next_buf), [block_n, d],
                [k2_start + start_n + block_n, 0], barrier=k2_full[next_buf],
            )
        logits = tle.gpu.wgmma(q_flat, k_smem.slot(buf), out_dtype=tl.float32, trans_b=True)
        logits = tle.gpu.wgmma_wait(0, logits) * scale
        tle.gpu.barrier_arrive(k2_empty[buf], phaseIdx=phase)
        logits = tl.reshape(logits, [block_q, group, block_n])
        pos = start_n + offs_n
        valid = q_mask[:, None] & (pos[None, :] < k2_len)
        if causal:
            valid = valid & (pos[None, :] < coarse_right[:, None])
        logits = tl.where(valid[:, None, :], logits, float("-inf"))
        tile_m = tl.max(logits, axis=2)
        new_m = tl.maximum(m, tile_m)
        alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
        p = tl.where(valid[:, None, :], tl.exp(logits - new_m[:, :, None]), 0.0)
        l = l * alpha + tl.sum(p, axis=2)
        m = new_m
    lse = m + tl.log(l)

    fine_q_len = tl.maximum(0, q_len - k1_stride + 1) // k1_stride
    fine_right = tl.maximum(0, (q_local + 1) // k1_stride - 1 + k1_len - fine_q_len)
    tle.gpu.barrier_wait(k1_empty[0], phaseIdx=0)
    tle.gpu.copy(desc_k1, k_smem.slot(0), [block_n, d], [k1_start, 0], barrier=k1_full[0])
    for start_n in tl.range(0, k1_len, block_n):
        tile = start_n // block_n
        buf = tile % 2
        phase = tile // 2
        tle.gpu.barrier_wait(k1_full[buf], phaseIdx=phase)
        if start_n + block_n < k1_len:
            next_tile = tile + 1
            next_buf = next_tile % 2
            next_phase = next_tile // 2
            tle.gpu.barrier_wait(k1_empty[next_buf], phaseIdx=next_phase)
            tle.gpu.copy(
                desc_k1, k_smem.slot(next_buf), [block_n, d],
                [k1_start + start_n + block_n, 0], barrier=k1_full[next_buf],
            )
        logits = tle.gpu.wgmma(q_flat, k_smem.slot(buf), out_dtype=tl.float32, trans_b=True)
        logits = tle.gpu.wgmma_wait(0, logits) * scale
        tle.gpu.barrier_arrive(k1_empty[buf], phaseIdx=phase)
        logits = tl.reshape(logits, [block_q, group, block_n])
        pos = start_n + offs_n
        valid_n = q_mask[:, None] & (pos[None, :] < k1_len)
        if causal:
            valid_n = valid_n & (pos[None, :] < fine_right[:, None])
        probs = tl.where(
            valid_n[:, None, :] & (l[:, :, None] > 0.0),
            tl.exp(logits - lse[:, :, None]),
            0.0,
        )
        score = tl.sum(probs, axis=1).to(tl.bfloat16)
        tl.store(
            out_ptr + q_index[:, None] * max_k1 + pos[None, :],
            score,
            mask=q_mask[:, None] & (pos[None, :] < k1_len),
        )


def stage1_tle_hopper(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k1: torch.Tensor,
    cu_seqlens_k2: torch.Tensor,
    max_seqlen_q: int,
    k1_stride: int = 16,
    k2_stride: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    cu_seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Production BF16 H100 Stage1 path for optimized GQA16 shapes."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    tensors = (q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
    if not all(t.is_cuda and t.is_contiguous() for t in tensors):
        raise ValueError("TLE Stage1 requires contiguous CUDA tensors")
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    group = hq // hkv
    if q.dtype != torch.bfloat16 or k1.dtype != q.dtype or k2.dtype != q.dtype:
        raise ValueError("the TLE Stage1 path currently supports BF16 only")
    if group != 16 or d not in (64, 128) or max_seqlen_q < 1024:
        raise ValueError("the TLE Stage1 path requires group=16, D in {64,128} and Q>=1024")
    max_k1 = max_sequence_length(cu_seqlens_k1)
    out = torch.zeros((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    if max_k1 == 0:
        return out

    triton.set_allocator(_descriptor_allocator)
    total_k1, total_k2 = k1.shape[0], k2.shape[0]
    batch = cu_seqlens_q.numel() - 1
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    for hk in range(hkv):
        desc_k1 = TensorDescriptor(
            k1[:, hk, :], shape=[total_k1, d], strides=[hkv * d, 1], block_shape=[128, d]
        )
        desc_k2 = TensorDescriptor(
            k2[:, hk, :], shape=[total_k2, d], strides=[hkv * d, 1], block_shape=[128, d]
        )
        tune_key = triton.next_power_of_2(max_seqlen_q)
        def grid(meta):
            return (triton.cdiv(max_seqlen_q, meta["block_q"]), batch)
        _stage1_tle_hopper_kernel[grid](
            q[:, hk * group :, :], desc_k1, desc_k2, out[hk],
            cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k,
            hq=hq, group=group, d=d, total_q=total_q, max_k1=max_k1, scale=scale,
            k1_stride=k1_stride, k2_stride=k2_stride, causal=causal,
            tune_key=tune_key,
        )
    return out


@triton.jit
def _tle_topk_float_key(x_bits):
    sign = tl.full(x_bits.shape, 0x80000000, tl.uint32)
    full = tl.full(x_bits.shape, 0xFFFFFFFF, tl.uint32)
    return x_bits ^ tl.where((x_bits & sign) != 0, full, sign)


@triton.jit
def _select_blocks_tle_radix_kernel(
    score_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k_ptr,
    total_q,
    max_blocks,
    hkv: tl.constexpr,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    block_k: tl.constexpr,
    block_t: tl.constexpr,
):
    """TLE shared-memory radix select adapted to InfLLM-V2 packed rows."""
    q_local = tl.program_id(0)
    hk = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    q_len = q_end - q_start
    k_len = tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)
    q_position = k_len - q_len + q_local
    valid_blocks = tl.minimum(
        max_blocks,
        tl.minimum((k_len + block_size - 1) // block_size, (q_position + block_size) // block_size),
    )
    q_index = q_start.to(tl.int64) + q_local
    off_t = tl.arange(0, block_t)
    out_row = out_ptr + hk.to(tl.int64) * total_q * topk + q_index * topk
    if valid_blocks <= topk:
        tl.store(out_row + off_t, tl.where(off_t < valid_blocks, off_t, -1), mask=off_t < topk)
        return

    lane = tl.arange(0, block_k)
    bins = tl.arange(0, 16)
    counts_smem = tle.gpu.alloc(
        [16], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False
    )
    count_ptrs = tle.gpu.local_ptr(counts_smem, (bins,))
    score_row = score_ptr + hk.to(tl.int64) * total_q * max_blocks + q_index * max_blocks
    n_tiles = tl.cdiv(valid_blocks, block_k)
    desired = tl.full((), 0, tl.uint32)
    desired_mask = tl.full((), 0, tl.uint32)
    k_to_find = tl.full((), topk, tl.int32)
    for digit_pos in tl.static_range(28, -1, -4):
        tl.store(count_ptrs, tl.zeros([16], tl.int32))
        tl.debug_barrier()
        for tile in tl.range(0, n_tiles):
            block_idx = tile * block_k + lane
            valid = block_idx < valid_blocks
            score = tl.load(score_row + block_idx, mask=valid, other=float("-inf")).to(tl.float32)
            score = tl.where(score == score, score, float("-inf"))
            key = _tle_topk_float_key(score.to(tl.uint32, bitcast=True))
            matches = (key & desired_mask) == desired
            digit = ((key >> digit_pos) & 15).to(tl.int32)
            tl.atomic_add(
                tle.gpu.local_ptr(counts_smem, (digit,)),
                tl.full([block_k], 1, tl.int32),
                mask=valid & matches,
                sem="relaxed",
                scope="cta",
            )
        tl.debug_barrier()
        counts = tl.load(count_ptrs)
        suffix = tl.cumsum(counts, axis=0, reverse=True)
        selected_mask = suffix >= k_to_find
        selected = tl.max(tl.where(selected_mask, bins, 0), axis=0).to(tl.int32)
        greater = tl.max(tl.where(bins == selected + 1, suffix, 0), axis=0)
        desired |= selected.to(tl.uint32) << digit_pos
        desired_mask |= tl.full((), 15, tl.uint32) << digit_pos
        k_to_find -= greater

    written = tl.full((), 0, tl.int32)
    equal_seen = tl.full((), 0, tl.int32)
    for tile in tl.range(0, n_tiles):
        block_idx = tile * block_k + lane
        valid = block_idx < valid_blocks
        score = tl.load(score_row + block_idx, mask=valid, other=float("-inf")).to(tl.float32)
        score = tl.where(score == score, score, float("-inf"))
        key = _tle_topk_float_key(score.to(tl.uint32, bitcast=True))
        take_gt = valid & (key > desired)
        equal = valid & (key == desired)
        equal_rank = tl.cumsum(equal.to(tl.int32), axis=0)
        take = take_gt | (equal & (equal_seen + equal_rank <= k_to_find))
        take_rank = tl.cumsum(take.to(tl.int32), axis=0)
        tl.store(out_row + written + take_rank - 1, block_idx, mask=take)
        written += tl.sum(take.to(tl.int32), axis=0)
        equal_seen += tl.sum(equal.to(tl.int32), axis=0)


def select_blocks_tle_radix(
    block_score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
    block_size: int = 64,
    cu_seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Production TLE radix TopK for wide full-prefill selector rows."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    tensors = (block_score, cu_seqlens_q, cu_seqlens_k)
    if not all(t.is_cuda and t.is_contiguous() for t in tensors):
        raise ValueError("TLE radix TopK requires contiguous CUDA tensors")
    hkv, total_q, max_blocks = block_score.shape
    if topk > 64 or max_blocks > 4096:
        raise ValueError("TLE radix TopK requires topk<=64 and max_blocks<=4096")
    out = torch.full((hkv, total_q, topk), -1, dtype=torch.int32, device=block_score.device)
    if max_blocks == 0:
        return out
    max_q = max_sequence_length(cu_seqlens_q)
    block_k = max(32, triton.next_power_of_2(min(max_blocks, 1024)))
    _select_blocks_tle_radix_kernel[(max_q, hkv, cu_seqlens_q.numel() - 1)](
        block_score, out, cu_seqlens_q, cu_seqlens_k, total_q, max_blocks,
        hkv=hkv, block_size=block_size, topk=topk, block_k=block_k,
        block_t=triton.next_power_of_2(topk), num_warps=8, num_stages=1,
    )
    return out


@triton.jit
def _sparse_attention_tle_hopper_kernel(
    q_ptr,
    desc_k,
    desc_v,
    selected_ptr,
    out_ptr,
    cu_q_ptr,
    cu_k_ptr,
    hq: tl.constexpr,
    group: tl.constexpr,
    d: tl.constexpr,
    total_q,
    scale,
    topk: tl.constexpr,
    sparse_block: tl.constexpr,
    causal: tl.constexpr,
):
    """One query token/GQA group using TMA and transpose-mapped WGMMA."""
    q_local = tl.program_id(0)
    batch = tl.program_id(1)
    q_start = tl.load(cu_q_ptr + batch)
    q_end = tl.load(cu_q_ptr + batch + 1)
    if q_start + q_local >= q_end:
        return
    k_start = tl.load(cu_k_ptr + batch)
    k_end = tl.load(cu_k_ptr + batch + 1)
    q_len = q_end - q_start
    k_len = k_end - k_start
    q_index = q_start.to(tl.int64) + q_local

    offs_g = tl.arange(0, group)
    offs_d = tl.arange(0, d)
    qv = tl.load(q_ptr + q_index * hq * d + offs_g[:, None] * d + offs_d[None, :])

    q_smem = tle.gpu.alloc([group, d], dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem)
    kv_smem = tle.gpu.alloc([sparse_block, d], dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem)
    p_smem = tle.gpu.alloc([sparse_block, group], dtype=tl.bfloat16, layout=None, scope=tle.gpu.smem)
    tl.store(tle.gpu.local_ptr(q_smem), qv)

    kv_empty = tle.gpu.alloc_barriers(num_barriers=1, arrive_count=1, init=tle.gpu.READY)
    kv_full = tle.gpu.alloc_barriers(
        num_barriers=1,
        arrive_count=1,
        expect_bytes=sparse_block * d * 2,
    )

    m_i = tl.full((group,), float("-inf"), tl.float32)
    l_i = tl.zeros((group,), tl.float32)
    acc_t = tl.zeros((d, group), tl.float32)
    causal_limit = k_len - q_len + q_local + 1
    rank_count = topk
    if causal:
        rank_count = tl.minimum(topk, (causal_limit + sparse_block - 1) // sparse_block)

    offs_n = tl.arange(0, sparse_block)
    for rank in tl.range(0, rank_count):
        block = tl.load(selected_ptr + q_index * topk + rank)
        safe_block = tl.maximum(block, 0)
        block_start = k_start + safe_block * sparse_block
        pos = safe_block * sparse_block + offs_n
        n_mask = (block >= 0) & (pos < k_len)
        if causal:
            n_mask = n_mask & (pos < causal_limit)

        k_phase = rank * 2
        tle.gpu.barrier_wait(kv_empty[0], phaseIdx=k_phase)
        tle.gpu.copy(
            desc_k,
            kv_smem,
            [sparse_block, d],
            [block_start, 0],
            barrier=kv_full[0],
        )
        tle.gpu.barrier_wait(kv_full[0], phaseIdx=k_phase)
        qk_t = tle.gpu.wgmma(kv_smem, q_smem, out_dtype=tl.float32, trans_b=True)
        qk_t = tle.gpu.wgmma_wait(0, qk_t)
        tle.gpu.barrier_arrive(kv_empty[0], phaseIdx=k_phase)

        v_phase = k_phase + 1
        tle.gpu.barrier_wait(kv_empty[0], phaseIdx=v_phase)
        tle.gpu.copy(
            desc_v,
            kv_smem,
            [sparse_block, d],
            [block_start, 0],
            barrier=kv_full[0],
        )

        logits = tl.trans(qk_t) * scale
        logits = tl.where(n_mask[None, :], logits, float("-inf"))
        tile_m = tl.max(logits, axis=1)
        new_m = tl.maximum(m_i, tile_m)
        alpha = tl.where(new_m == float("-inf"), 0.0, tl.exp(m_i - new_m))
        probs = tl.where(n_mask[None, :], tl.exp(logits - new_m[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(probs, axis=1)
        m_i = new_m
        tl.store(tle.gpu.local_ptr(p_smem), tl.trans(probs).to(tl.bfloat16))

        tle.gpu.barrier_wait(kv_full[0], phaseIdx=v_phase)
        acc_t *= alpha[None, :]
        acc_t = tle.gpu.wgmma(kv_smem, p_smem, acc_t, trans_a=True)
        acc_t = tle.gpu.wgmma_wait(0, acc_t)
        tle.gpu.barrier_arrive(kv_empty[0], phaseIdx=v_phase)

    result = tl.where(l_i[:, None] > 0.0, tl.trans(acc_t) / l_i[:, None], 0.0)
    tl.store(out_ptr + q_index * hq * d + offs_g[:, None] * d + offs_d[None, :], result)


def sparse_attention_tle_hopper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selected_blocks: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    block_size: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Production BF16 H100 Stage2 path for the optimized GQA16 D128 shape."""
    if not all(t.is_cuda for t in (q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("TLE Hopper Stage2 requires CUDA tensors")
    if not all(t.is_contiguous() for t in (q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("TLE Hopper Stage2 requires contiguous tensors")
    total_q, hq, d = q.shape
    total_k, hkv, _ = k.shape
    group = hq // hkv
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("the TLE Stage2 path currently supports BF16 only")
    if group != 16 or d != 128 or block_size != 64:
        raise ValueError("the TLE Stage2 path requires group=16, D=128 and block_size=64")
    if selected_blocks.shape[:2] != (hkv, total_q):
        raise ValueError("selected_blocks must have [Hkv, total_q, topk] layout")

    triton.set_allocator(_descriptor_allocator)
    out = torch.empty_like(q)
    scale = softmax_scale if softmax_scale is not None else d**-0.5
    topk = selected_blocks.shape[-1]
    batch = cu_seqlens_q.numel() - 1
    for hk in range(hkv):
        k_h = k[:, hk, :]
        v_h = v[:, hk, :]
        desc_k = TensorDescriptor(
            k_h,
            shape=[total_k, d],
            strides=[hkv * d, 1],
            block_shape=[block_size, d],
        )
        desc_v = TensorDescriptor(
            v_h,
            shape=[total_k, d],
            strides=[hkv * d, 1],
            block_shape=[block_size, d],
        )
        _sparse_attention_tle_hopper_kernel[(max_seqlen_q, batch)](
            q[:, hk * group :, :],
            desc_k,
            desc_v,
            selected_blocks[hk],
            out[:, hk * group :, :],
            cu_seqlens_q,
            cu_seqlens_k,
            hq=hq,
            group=group,
            d=d,
            total_q=total_q,
            scale=scale,
            topk=topk,
            sparse_block=block_size,
            causal=causal,
            num_warps=4,
            num_stages=1,
        )
    return out


@triton.jit
def _max_sequence_length_kernel(
    input_ptr, result_ptr, size, cumulative: tl.constexpr, block_size: tl.constexpr
):
    largest = 0
    for start in range(0, size, block_size):
        idx = start + tl.arange(0, block_size)
        x = tl.load(input_ptr + idx, idx < size, 0)
        if cumulative:
            x = tl.load(input_ptr + idx + 1, idx < size, 0) - x
        largest = tl.maximum(largest, tl.max(x, 0))
    tl.store(result_ptr, largest)


def max_sequence_length(x: torch.Tensor, *, cumulative: bool = True) -> int:
    """Read the longest sequence from lengths or cumulative offsets."""
    with torch_device_fn.device(x.device):
        maximum = torch.empty((), device=x.device, dtype=x.dtype)
        _max_sequence_length_kernel[(1,)](
            x.contiguous(), maximum, x.numel() - int(cumulative), cumulative, 256
        )
        return int(maximum.item())


@triton.jit
def _compressed_offsets_kernel(
    cu_seqlens_ptr, offsets_ptr, size, window, stride, block_size: tl.constexpr
):
    carry = 0
    tl.store(offsets_ptr, 0)
    for start in range(0, size, block_size):
        i = start + tl.arange(0, block_size)
        n = tl.load(cu_seqlens_ptr + i + 1, i < size, 0) - tl.load(cu_seqlens_ptr + i, i < size, 0)
        counts = tl.maximum(n - window + stride, 0) // stride
        tl.store(offsets_ptr + i + 1, carry + tl.cumsum(counts, 0), i < size)
        carry += tl.sum(counts, 0)


def compressed_lengths(
    cu_seqlens: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> torch.Tensor:
    """Return packed cumulative lengths after sliding-window compression."""
    generic._check_contiguous(cu_seqlens)
    with torch_device_fn.device(cu_seqlens.device):
        offsets = torch.empty_like(cu_seqlens)
        _compressed_offsets_kernel[(1,)](
            cu_seqlens, offsets, cu_seqlens.numel() - 1, kernel_size, stride, 256
        )
        return offsets


def compress_k(
    k: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    kernel_size: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton mean-pooling compression for packed ``[Tk, Hkv, D]`` keys."""
    generic._check_contiguous(k)
    if cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_k must be int32")
    cu_out = compressed_lengths(cu_seqlens_k, kernel_size, stride)
    total_out = int(cu_out[-1].item())
    out = torch.empty((total_out, k.shape[1], k.shape[2]), device=k.device, dtype=k.dtype)
    if total_out == 0:
        return out, cu_out
    max_chunks = max_sequence_length(cu_out)
    block_window = triton.next_power_of_2(kernel_size)
    block_d = triton.next_power_of_2(k.shape[2])
    with torch_device_fn.device(k.device):
        generic._compress_k_kernel[(max_chunks, k.shape[1], cu_seqlens_k.numel() - 1)](
            k,
            out,
            cu_seqlens_k,
            cu_out,
            hkv=k.shape[1],
            d=k.shape[2],
            kernel_size=kernel_size,
            stride=stride,
            block_window=block_window,
            block_d=block_d,
            num_warps=4,
        )
    return out, cu_out


# Widen both independent row products before entering the portable JIT body.
_stage1_kernel = generic._stage1_kernel.fn


@triton.jit
def _stage1_wide_kernel(
    q, k1, k2, out, cu_q, cu_k1, cu_k2, cu_k,
    hq: tl.constexpr, hkv: tl.constexpr, group: tl.constexpr, d: tl.constexpr,
    total_q, max_k1, scale, k1_stride: tl.constexpr, k2_stride: tl.constexpr,
    causal: tl.constexpr, tune_key: tl.constexpr, block_q: tl.constexpr,
    block_g: tl.constexpr, block_d: tl.constexpr, block_n: tl.constexpr,
):
    _stage1_kernel(
        q, k1, k2, out, cu_q, cu_k1, cu_k2, cu_k, hq, hkv, group, d,
        tl.cast(total_q, tl.int64), tl.cast(max_k1, tl.int64), scale,
        k1_stride, k2_stride, causal, tune_key, block_q, block_g, block_d, block_n,
    )


def _stage1_triton(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k1: torch.Tensor,
    cu_seqlens_k2: torch.Tensor,
    max_seqlen_q: int,
    k1_stride: int = 16,
    k2_stride: int = 64,
    softmax_scale: float | None = None,
    causal: bool = True,
    cu_seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    generic._check_contiguous(q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k)
    total_q, hq, d = q.shape
    hkv = k1.shape[1]
    if hq % hkv:
        raise ValueError("number of query heads must be divisible by KV heads")
    group = hq // hkv
    max_k1 = max_sequence_length(cu_seqlens_k1)
    out = torch.zeros((hkv, total_q, max_k1), dtype=q.dtype, device=q.device)
    if max_k1 == 0:
        return out

    def grid(meta):
        return triton.cdiv(max_seqlen_q, meta["block_q"]), hkv, cu_seqlens_q.numel() - 1

    kernel = generic._stage1_kernel
    options = {}
    wide = out.numel() >= 2**31
    if wide or max_seqlen_q < 1024:
        # Use the portable short-query schedule for the wide JIT wrapper too.
        kernel = _stage1_wide_kernel if wide else kernel.fn
        options = dict(block_q=1, block_n=128, num_warps=4, num_stages=2)
    kernel[grid](
        q, k1, k2, out, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, cu_seqlens_k,
        hq=hq, hkv=hkv, group=group, d=d, total_q=total_q, max_k1=max_k1,
        scale=softmax_scale if softmax_scale is not None else d**-0.5,
        k1_stride=k1_stride, k2_stride=k2_stride, causal=causal,
        tune_key=triton.next_power_of_2(max_seqlen_q),
        block_g=max(16, triton.next_power_of_2(group)),
        block_d=triton.next_power_of_2(d),
        **options,
    )
    return out


def infllmv2_attn_stage1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cu_seqlens_v: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = True,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use existing fine/coarse scoring on compressed packed keys."""

    if (
        dropout_p
        or window_size != (-1, -1)
        or softcap
        or alibi_slopes is not None
        or block_table is not None
    ):
        raise NotImplementedError("only continuous packed stage 1 inference is supported")
    with torch_device_fn.device(q.device):
        y = stage1(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_v,
            max_seqlen_q,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        if y.shape[-1] > max_seqlen_k:
            raise ValueError("max_seqlen_k too small")
        if y.shape[-1] < max_seqlen_k:
            padded = y.new_zeros((*y.shape[:-1], max_seqlen_k))
            padded[:, :, : y.shape[-1]].copy_(y)
            return padded
        return y


@triton.jit
def _trim_topk_candidates_kernel(
    scores_ptr, candidates_ptr, out_ptr, num_blocks, topk: tl.constexpr, padded_k: tl.constexpr,
):
    """Re-rank the ID-sorted candidates by score before restoring ascending ID order."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, padded_k)
    ids = tl.load(candidates_ptr + row * padded_k + rank)
    valid = ids >= 0
    scores = tl.load(scores_ptr + row * num_blocks + ids, valid, -float("inf")).to(tl.float32)
    scores = tl.where(scores == scores, scores, -float("inf"))
    # Match the portable selector's tie break: smaller block IDs win equal scores.
    score_key = generic._topk_float_to_ordered_key(scores.to(tl.uint32, bitcast=True))
    id_key = generic._topk_index_to_key(ids)
    keys = (score_key.to(tl.uint64) << 16) | id_key.to(tl.uint64)
    ranked = tl.sort(tl.where(valid, keys, tl.zeros_like(keys)), descending=True)
    kept = tl.where(rank < topk, (ranked & 0xFFFF).to(tl.uint32), 0)
    ordered = tl.sort(kept, descending=True)
    selected = tl.where(ordered != 0, generic._topk_key_to_index(ordered), -1)
    tl.store(out_ptr + row * topk + rank, selected, mask=rank < topk)


@triton.jit
def _query_offsets_kernel(src, dst, size, tile: tl.constexpr):
    """Generate unit-length decode offsets or widen existing packed offsets."""
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    if src is None:
        tl.store(dst + i, i, i < size)
    else:
        value = tl.load(src + i, i < size, 0)
        tl.store(dst + i, value.to(tl.int64), i < size)


@triton.jit
def _select_blocks_wide_kernel(
    scores, out, cu_q, cu_k, total_q, max_blocks, hkv: tl.constexpr,
    block_size: tl.constexpr, topk: tl.constexpr, block_b: tl.constexpr,
):
    generic._select_blocks_streaming_kernel(
        scores, out, cu_q, cu_k, tl.cast(total_q, tl.int64), tl.cast(max_blocks, tl.int64),
        hkv, block_size, topk, block_b,
    )


def _select_blocks_streaming(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k):
    """Use the portable power-of-two kernel and trim only non-power-of-two selections."""
    cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    generic._check_contiguous(block_score, cu_seqlens_q, cu_seqlens_k)
    hkv, total_q, max_blocks = block_score.shape
    if max_blocks > 4096:
        raise ValueError("TopK currently supports at most 4096 KV blocks")
    if not max_blocks or not total_q or not hkv:
        return torch.full((hkv, total_q, topk), -1, dtype=torch.int32, device=block_score.device)

    padded_k = triton.next_power_of_2(topk)
    candidates = torch.full((hkv, total_q, padded_k), -1, dtype=torch.int32, device=block_score.device)
    grid = (max_sequence_length(cu_seqlens_q), hkv, cu_seqlens_q.numel() - 1)
    block_b = max(64, padded_k, triton.next_power_of_2(min(max_blocks, 1024)))
    kernel = generic._select_blocks_streaming_kernel
    if max(block_score.numel(), candidates.numel()) >= 2**31:
        kernel = _select_blocks_wide_kernel
        # The selector multiplies q_start by the constexpr TopK for the output.
        offsets = torch.empty_like(cu_seqlens_q, dtype=torch.int64)
        size = offsets.numel()
        _query_offsets_kernel[(triton.cdiv(size, 256),)](cu_seqlens_q, offsets, size, 256)
        cu_seqlens_q = offsets
    kernel[grid](
        block_score, candidates, cu_seqlens_q, cu_seqlens_k, total_q, max_blocks,
        hkv=hkv, block_size=block_size, topk=padded_k, block_b=block_b,
        num_warps=2 if block_b <= 64 else (4 if block_b <= 128 else 8), num_stages=2,
    )
    if padded_k == topk:
        return candidates

    out = torch.empty((hkv, total_q, topk), dtype=torch.int32, device=block_score.device)
    _trim_topk_candidates_kernel[(hkv * total_q,)](
        block_score, candidates, out, max_blocks, topk, padded_k,
    )
    return out


@triton.jit
def _normalize_block_indices_kernel(
    indices, selected, num_blocks, topk: tl.constexpr, tile: tl.constexpr,
):
    """Sort unique logical blocks ahead of padding for the causal rank bound."""
    start = tl.program_id(0).to(tl.int64) * topk
    rank = tl.arange(0, tile)
    ids = tl.load(indices + start + rank, rank < topk, -1)
    ids = tl.sort(tl.where((ids >= 0) & (ids < num_blocks), ids, num_blocks))
    prev = tl.gather(ids, tl.maximum(rank - 1, 0), axis=0)
    ids = tl.sort(tl.where((rank > 0) & (ids == prev), num_blocks, ids))
    tl.store(selected + start + rank, tl.where(ids < num_blocks, ids, -1), rank < topk)


@triton.jit
def _transpose_lse_kernel(src, dst, rows, heads, tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * tile + tl.arange(0, tile)
    head = tl.program_id(1)
    value = tl.load(src + row * heads + head, row < rows, 0.0)
    tl.store(dst + head.to(tl.int64) * rows + row, tl.where(value == -float("inf"), float("inf"), value), row < rows)


@torch.no_grad()
def _packed_sparse_forward(
    q, k, v, topk_idx, cu_q, cu_k, max_q, max_k, softmax_scale, causal, return_softmax_lse,
):
    """Reuse Stage2 for packed input with the block-set semantics of the inference API."""
    topk = topk_idx.shape[-1]
    # Retain the strided, 64-bit inference path outside the Stage2 launch bounds.
    if (
        not 0 < topk <= 2048 or not k.is_contiguous() or not v.is_contiguous()
        or not k.numel() or max(q.numel(), k.numel(), topk_idx.numel()) >= 2**31
        or q.shape[1] // k.shape[1] > 64
    ):
        return None
    selected = torch.empty_like(topk_idx)
    _normalize_block_indices_kernel[(topk_idx.numel() // topk,)](
        topk_idx, selected, triton.cdiv(max_k, 64), topk, triton.next_power_of_2(topk),
    )
    args = (q.contiguous(), k, v, selected, cu_q, cu_k, max_q, 64, softmax_scale, causal)
    if not return_softmax_lse:
        return sparse_attention(*args)
    # Hopper Stage2 returns only O. Portable Stage2 also supplies per-token LSE.
    out, lse = generic._sparse_attention_forward(*args, store_lse=True)
    rows, heads = lse.shape
    result = lse.new_empty((heads, rows))
    if lse.numel():
        _transpose_lse_kernel[(triton.cdiv(rows, 256), heads)](lse, result, rows, heads, 256)
    return out, result


@triton.jit
def _apply_rotary_embedding(
    input_ptr, cos_ptr, sin_ptr, base, pos, d, rotary_dim: tl.constexpr, interleaved: tl.constexpr
):
    x = tl.load(input_ptr + base + d)
    if rotary_dim:
        if interleaved:
            pair = d ^ 1
            second = d % 2 == 1
            angle = d // 2
        else:
            second = d >= rotary_dim // 2
            pair = tl.where(second, d - rotary_dim // 2, d + rotary_dim // 2)
            angle = d % (rotary_dim // 2)
        y = tl.load(input_ptr + base + pair, d < rotary_dim, 0.0).to(tl.float32)
        idx = pos.to(tl.int64) * (rotary_dim // 2) + angle
        c = tl.load(cos_ptr + idx, d < rotary_dim, 1.0).to(tl.float32)
        s = tl.load(sin_ptr + idx, d < rotary_dim, 0.0).to(tl.float32)
        x = (x.to(tl.float32) * c + tl.where(second, y, -y) * s).to(x.dtype)
    return x


@triton.jit
def _append_kv_cache_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    rotated_q_ptr,
    cos_ptr,
    sin_ptr,
    cache_seqlens_ptr,
    cache_batch_idx_ptr,
    block_table_ptr,
    q_len: tl.constexpr,
    append_len: tl.constexpr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    head_dim: tl.constexpr,
    capacity: tl.constexpr,
    page_size: tl.constexpr,
    num_cache_rows: tl.constexpr,
    rotary_dim: tl.constexpr,
    interleaved: tl.constexpr,
    causal: tl.constexpr,
    k_strides: tl.constexpr,
    v_strides: tl.constexpr,
):
    i, b = tl.program_id(0), tl.program_id(1).to(tl.int64)
    length = tl.load(cache_seqlens_ptr + b)
    if length < 0 or length > capacity - append_len:
        return
    d = tl.arange(0, head_dim)
    if rotary_dim:
        if i < q_len * hq:
            qi = (b * q_len * hq + i) * head_dim
            pos = length + i // hq if causal else length
            tl.store(
                rotated_q_ptr + qi + d,
                _apply_rotary_embedding(q_ptr, cos_ptr, sin_ptr, qi, pos, d, rotary_dim, interleaved),
            )
    if i < append_len * hkv:
        pos = length + i // hkv
        if page_size:
            page = tl.load(
                block_table_ptr + b.to(tl.int64) * (capacity // page_size) + pos // page_size
            )
            if page < 0 or page >= num_cache_rows:
                return
            row, slot = page, pos % page_size
        else:
            slot = pos
            row = tl.load(cache_batch_idx_ptr + b) if cache_batch_idx_ptr is not None else b
            if row < 0 or row >= num_cache_rows:
                return
        row = row.to(tl.int64)
        slot = slot.to(tl.int64)
        dk = row * k_strides[0] + slot * k_strides[1] + (i % hkv) * k_strides[2] + d * k_strides[3]
        dv = row * v_strides[0] + slot * v_strides[1] + (i % hkv) * v_strides[2] + d * v_strides[3]
        src = (b * append_len * hkv + i) * head_dim
        tl.store(
            k_cache_ptr + dk,
            _apply_rotary_embedding(k_ptr, cos_ptr, sin_ptr, src, pos, d, rotary_dim, interleaved),
        )
        tl.store(v_cache_ptr + dv, tl.load(v_ptr + src + d))


@triton.jit
def _inference_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cu_q_ptr,
    cu_k_ptr,
    cache_seqlens_ptr,
    cache_batch_idx_ptr,
    leftpad_ptr,
    block_table_ptr,
    block_mask_ptr,
    out_ptr,
    lse_ptr,
    scale,
    max_q: tl.constexpr,
    total_q: tl.constexpr,
    hq: tl.constexpr,
    hkv: tl.constexpr,
    head_dim: tl.constexpr,
    capacity: tl.constexpr,
    page_size: tl.constexpr,
    num_cache_rows: tl.constexpr,
    append_len: tl.constexpr,
    mask_words: tl.constexpr,
    num_splits: tl.constexpr,
    causal: tl.constexpr,
    grouped: tl.constexpr,
    block_m: tl.constexpr,
    k_strides: tl.constexpr,
    v_strides: tl.constexpr,
):
    b, split = tl.program_id(1), tl.program_id(2)
    pid = tl.program_id(0)
    if cu_q_ptr is not None:
        qs = tl.load(cu_q_ptr + b)
        nq = tl.load(cu_q_ptr + b + 1) - qs
        ks = tl.load(cu_k_ptr + b).to(tl.int64)
        nk = tl.load(cu_k_ptr + b + 1) - ks
        left = 0
    else:
        qs, nq = b.to(tl.int64) * max_q, max_q
        row = tl.load(cache_batch_idx_ptr + b) if cache_batch_idx_ptr is not None else b
        nk = tl.load(cache_seqlens_ptr + b) + append_len if cache_seqlens_ptr is not None else capacity
        left = tl.load(leftpad_ptr + b) if leftpad_ptr is not None else 0
        if not page_size:
            nk = tl.where((row >= 0) & (row < num_cache_rows), nk, 0)
    nk = tl.minimum(nk, capacity)
    m = tl.arange(0, block_m)
    if grouped:
        # A KV head may serve more query heads than fit in one tile.
        head_tiles: tl.constexpr = (hq // hkv + block_m - 1) // block_m
        qi = pid // (hkv * head_tiles)
        hk = (pid // head_tiles) % hkv
        head_offset = (pid % head_tiles) * block_m + m
        h = hk * (hq // hkv) + head_offset
        valid = head_offset < hq // hkv
        if qi >= nq:
            return
        qrow = (qs + qi).to(tl.int64) * hq + h
        causal_limit = nk - nq + qi
    else:
        h = pid % hq
        hk = h // (hq // hkv)
        qi = pid // hq * block_m + m
        valid = qi < nq
        qrow = (qs + qi).to(tl.int64) * hq + h
        causal_limit = nk - nq + qi
    d = tl.arange(0, head_dim)
    q = tl.load(q_ptr + qrow[:, None] * head_dim + d[None, :], valid[:, None], 0.0)
    mx = tl.full((block_m,), -float("inf"), tl.float32)
    den = tl.zeros((block_m,), tl.float32)
    acc = tl.zeros((block_m, head_dim), tl.float32)
    count = tl.cdiv(nk, 64)
    if causal and not grouped:
        count = tl.minimum(count, tl.cdiv(tl.maximum(0, nk - nq + (pid // hq + 1) * block_m), 64))
    if block_mask_ptr is not None:
        if cu_q_ptr is not None:
            mask_row = hk.to(tl.int64) * total_q + qs + qi
        else:
            mask_row = (b.to(tl.int64) * hkv + hk) * max_q + qi
    # Partition logical blocks, so duplicate indices never contribute twice across splits.
    for block in tl.range(split, count, num_splits):
        if block_mask_ptr is not None:
            word = tl.load(block_mask_ptr + mask_row * mask_words + block // 64).to(tl.uint64)
            selected = ((word >> (block % 64).to(tl.uint64)) & 1) != 0
        else:
            selected = True
        if selected:
            j = block * 64 + tl.arange(0, 64)
            good = (j >= left) & (j < nk) & (j >= 0)
            if page_size:
                page = tl.load(
                    block_table_ptr + b.to(tl.int64) * (capacity // page_size) + j // page_size, good, 0
                )
                good = good & (page >= 0) & (page < num_cache_rows)
                cache_row, loc = page.to(tl.int64), (j % page_size).to(tl.int64)
            elif cu_q_ptr is not None:
                cache_row, loc = 0, ks + j
            else:
                cache_row, loc = row.to(tl.int64), j.to(tl.int64)
            kp = cache_row * k_strides[0] + loc * k_strides[1] + hk * k_strides[2]
            vp = cache_row * v_strides[0] + loc * v_strides[1] + hk * v_strides[2]
            k = tl.load(k_ptr + kp[:, None] + d[None, :] * k_strides[3], good[:, None], 0.0)
            v = tl.load(v_ptr + vp[:, None] + d[None, :] * v_strides[3], good[:, None], 0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            allowed = valid[:, None] & good[None, :]
            if causal:
                if grouped:
                    allowed = allowed & (j[None, :] <= causal_limit)
                else:
                    allowed = allowed & (j[None, :] <= causal_limit[:, None])
            s = tl.where(allowed, s, -float("inf"))
            new = tl.maximum(mx, tl.max(s, 1))
            safe = tl.where(new == -float("inf"), 0.0, new)
            alpha = tl.exp(mx - safe)
            p = tl.exp(s - safe[:, None])
            den = den * alpha + tl.sum(p, 1)
            acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
            mx = new
    index = split.to(tl.int64) * total_q * hq + qrow
    tl.store(
        out_ptr + index[:, None] * head_dim + d[None, :],
        acc / tl.where(den > 0, den, 1.0)[:, None],
        valid[:, None],
    )
    if lse_ptr is not None:
        # Empty partials carry zero weight. Only the public LSE uses +inf.
        empty = -float("inf") if num_splits > 1 else float("inf")
        tl.store(lse_ptr + index, tl.where(den > 0, mx + tl.log(den), empty), valid)


@triton.jit
def _merge_attention_splits_kernel(
    partial_ptr,
    partial_lse_ptr,
    out_ptr,
    lse_ptr,
    num_rows,
    head_dim: tl.constexpr,
    num_splits: tl.constexpr,
    block_splits: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, block_splits)
    d = tl.arange(0, head_dim)
    idx = s.to(tl.int64) * num_rows + row
    l = tl.load(partial_lse_ptr + idx, s < num_splits, -float("inf"))
    m = tl.max(l, 0)
    w = tl.exp(l - tl.where(m == -float("inf"), 0.0, m))
    z = tl.sum(w, 0)
    v = tl.load(partial_ptr + idx[:, None] * head_dim + d[None, :], s[:, None] < num_splits, 0.0)
    tl.store(out_ptr + row * head_dim + d, tl.sum(v * w[:, None], 0) / tl.where(z > 0, z, 1.0))
    if lse_ptr is not None:
        tl.store(lse_ptr + row, tl.where(z > 0, m + tl.log(z), float("inf")))


@triton.jit
def _validate_metadata_range_kernel(input_ptr, result_ptr, size, limit, block_size: tl.constexpr):
    invalid = 0
    for start in range(0, size, block_size):
        idx = start + tl.arange(0, block_size)
        x = tl.load(input_ptr + idx, idx < size, 0)
        invalid = tl.maximum(invalid, tl.max(((x < 0) | (x > limit)).to(tl.int32), 0))
    tl.store(result_ptr, invalid == 0)


def _validate_metadata_range(x: torch.Tensor, limit: int, message: str) -> None:
    """Check integer metadata bounds on the input device."""
    valid = torch.empty((), device=x.device, dtype=torch.bool)
    _validate_metadata_range_kernel[(1,)](x, valid, x.numel(), limit, 256)
    torch._assert_async(valid, message)


def _validate_inference_metadata(
    x: torch.Tensor | None, shape: tuple[int, ...], device: torch.device
) -> None:
    if x is not None and (
        x.shape != shape or x.dtype != torch.int32 or x.device != device or not x.is_contiguous()
    ):
        raise ValueError(f"expected contiguous int32 metadata {shape} on {device}")


def _prepare_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rotary_cos: torch.Tensor | None,
    rotary_sin: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    cache_batch_idx: torch.Tensor | None,
    block_table: torch.Tensor | None,
    capacity: int,
    page_size: int,
    rotary_interleaved: bool,
    causal: bool,
) -> tuple[torch.Tensor, int]:
    """Validate optional updates and return the rotated queries and append length."""
    batch, q_len, hq, d = q.shape
    hkv = k_cache.shape[-2]
    k_strides, v_strides = k_cache.stride(), v_cache.stride()
    append_len = 0
    if k is not None:
        if (
            cache_seqlens is None
            or k.ndim != 4
            or k.shape != v.shape
            or k.shape != (batch, k.shape[1], hkv, d)
        ):
            raise ValueError("append requires cache_seqlens and [B,A,Hkv,D] new K/V")
        append_len = k.shape[1]
        if not 0 < append_len <= capacity:
            raise ValueError("invalid append length")
    if rotary_cos is not None:
        if (
            not append_len
            or rotary_cos.ndim != 2
            or rotary_cos.shape != rotary_sin.shape
            or rotary_cos.shape[0] < capacity
            or not 0 < 2 * rotary_cos.shape[1] <= d
            or rotary_cos.shape[1] % 8
        ):
            raise ValueError("rotary append needs matching [capacity, rotary_dim/2] tables")
    if cache_seqlens is not None:
        required = max(q_len, append_len) if rotary_cos is not None and causal else append_len
        _validate_metadata_range(cache_seqlens, capacity - required, "invalid cache length")
    if cache_batch_idx is not None:
        _validate_metadata_range(cache_batch_idx, k_cache.shape[0] - 1, "invalid cache row")
    if append_len:
        rotary_dim = 0 if rotary_cos is None else rotary_cos.shape[1] * 2
        rotated_q = torch.empty_like(q) if rotary_dim else q
        _append_kv_cache_kernel[(max(q_len * hq if rotary_dim else 0, append_len * hkv), batch)](
            q,
            k.contiguous(),
            v.contiguous(),
            k_cache,
            v_cache,
            rotated_q,
            rotary_cos.contiguous() if rotary_dim else None,
            rotary_sin.contiguous() if rotary_dim else None,
            cache_seqlens,
            cache_batch_idx,
            block_table,
            q_len,
            append_len,
            hq,
            hkv,
            d,
            capacity,
            page_size,
            k_cache.shape[0],
            rotary_dim,
            rotary_interleaved,
            causal,
            k_strides,
            v_strides,
        )
        q = rotated_q
    return q, append_len


def inference_attention_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    rotary_interleaved: bool = True,
    num_splits: int = 1,
    return_softmax_lse: bool = False,
    topk_idx: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run packed or cached attention and optionally return per-head log-sum-exp."""
    packed = cu_seqlens_q is not None
    if q.ndim != (3 if packed else 4) or k_cache.ndim != (3 if packed and block_table is None else 4):
        raise ValueError("incorrect query or cache rank")
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        raise NotImplementedError("CUDA BF16/FP16 inference only")
    hq, d = q.shape[-2:]
    hkv = k_cache.shape[-2]
    if d not in (64, 128) or min(hq, hkv) < 1 or hq % hkv:
        raise NotImplementedError("requires D64/D128 and query heads divisible by KV heads")
    if k_cache.shape != v_cache.shape or k_cache.shape[-1] != d:
        raise ValueError("K/V layout mismatch")
    if (k is None) != (v is None) or (rotary_cos is None) != (rotary_sin is None):
        raise ValueError("provide both K/V and both rotary tables for each optional pair")
    if any(
        x is not None and (x.dtype != q.dtype or x.device != q.device)
        for x in (k_cache, v_cache, k, v, rotary_cos, rotary_sin)
    ):
        raise ValueError("data tensors must match query device and dtype")
    # Packed KV has no physical batch dimension.
    k_strides = (0,) * (4 - k_cache.ndim) + k_cache.stride()
    v_strides = (0,) * (4 - v_cache.ndim) + v_cache.stride()
    if packed:
        batch, q_len, total_q = cu_seqlens_q.numel() - 1, max_seqlen_q, q.shape[0]
        if cu_seqlens_k is None or max_seqlen_k <= 0:
            raise ValueError("missing KV lengths")
        _validate_inference_metadata(cu_seqlens_q, (batch + 1,), q.device)
        _validate_inference_metadata(cu_seqlens_k, (batch + 1,), q.device)
    else:
        batch, q_len = q.shape[:2]
        total_q = batch * q_len
    if min(batch, q_len, total_q) < 1:
        raise ValueError("empty batch or queries")
    page_size = 0
    if block_table is not None:
        if cache_batch_idx is not None or cache_leftpad is not None:
            raise ValueError("paged KV excludes cache_batch_idx and cache_leftpad")
        page_size = k_cache.shape[1]
        if block_table.ndim != 2 or page_size == 0 or page_size % 256:
            raise ValueError("expected a 2D page table and page size divisible by 256")
        _validate_inference_metadata(block_table, (batch, block_table.shape[1]), q.device)
        capacity = page_size * block_table.shape[1]
        if packed and max_seqlen_k > capacity:
            raise ValueError("max_seqlen_k exceeds page capacity")
    else:
        capacity = max_seqlen_k if packed else k_cache.shape[1]
        if not packed and cache_batch_idx is None and k_cache.shape[0] != batch:
            raise ValueError("batch mismatch")
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full((batch,), cache_seqlens, dtype=torch.int32, device=q.device)
    for x in (cache_seqlens, cache_batch_idx, cache_leftpad):
        _validate_inference_metadata(x, (batch,), q.device)
    block_mask = None
    topk = 0
    if topk_idx is not None:
        topk = topk_idx.shape[-1]
        _validate_inference_metadata(
            topk_idx, (hkv, total_q, topk) if packed else (batch, hkv, q_len, topk), q.device
        )
        if packed and not page_size and num_splits == 1:
            result = _packed_sparse_forward(
                q, k_cache, v_cache, topk_idx, cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q, max_seqlen_k, softmax_scale, causal, return_softmax_lse,
            )
            if result is not None:
                return result
        # None means dense attention. An explicit zero-width selection masks every block.
        block_mask = convert_block_mask(topk_idx, max(1, triton.cdiv(capacity, 64)), mode="topk")
    if not 0 <= num_splits <= 128:
        raise ValueError("num_splits must be in [0,128]")
    if num_splits == 0:
        tiles = topk if block_mask is not None else triton.cdiv(capacity, 64)
        num_sms = torch_device_fn.get_device_properties(q.device).multi_processor_count
        num_splits = max(1, min(16, tiles // 8, num_sms // (batch * hkv * q_len)))
    if packed:
        q, append_len = q.contiguous(), 0
    else:
        q, append_len = _prepare_kv_cache(
            q.contiguous(),
            k,
            v,
            k_cache,
            v_cache,
            rotary_cos,
            rotary_sin,
            cache_seqlens,
            cache_batch_idx,
            block_table,
            capacity,
            page_size,
            rotary_interleaved,
            causal,
        )
    grouped = block_mask is not None or q_len < 16
    if grouped:
        block_m = min(64, max(16, triton.next_power_of_2(hq // hkv)))
        programs = q_len * hkv * triton.cdiv(hq // hkv, block_m)
    else:
        block_m = 64
        programs = triton.cdiv(q_len, block_m) * hq
    grid = (programs, batch, num_splits)
    out = torch.empty_like(q)
    lse_out = (
        torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32) if return_softmax_lse else None
    )
    partial = (
        torch.empty((num_splits, total_q, hq, d), device=q.device, dtype=torch.float32)
        if num_splits > 1
        else out
    )
    partial_lse = (
        torch.empty((num_splits, total_q, hq), device=q.device, dtype=torch.float32)
        if num_splits > 1
        else lse_out
    )
    _inference_attention_kernel[grid](
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        cache_seqlens,
        cache_batch_idx,
        cache_leftpad,
        block_table,
        block_mask,
        partial,
        partial_lse,
        d**-0.5 if softmax_scale is None else softmax_scale,
        q_len,
        total_q,
        hq,
        hkv,
        d,
        capacity,
        page_size,
        k_cache.shape[0],
        append_len,
        block_mask.shape[-1] if block_mask is not None else 0,
        num_splits,
        causal,
        grouped,
        block_m,
        k_strides,
        v_strides,
        num_warps=4,
    )
    if num_splits > 1:
        _merge_attention_splits_kernel[(total_q * hq,)](
            partial,
            partial_lse,
            out,
            lse_out,
            total_q * hq,
            d,
            num_splits,
            triton.next_power_of_2(num_splits),
        )
    if return_softmax_lse:
        return out, lse_out.transpose(-1, -2).contiguous()
    return out


def infllmv2_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    alibi_slopes: torch.Tensor | None = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
    topk_idx: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Inference only. Append in place without advancing caller-owned lengths.

    Pass logical block IDs [B,Hkv,Q,K] (duplicates ignored, -1 pads), valid page IDs and
    disjoint writable cache rows/pages. Each attention block contains 64 tokens.
    """
    if window_size != (-1, -1) or softcap or alibi_slopes is not None:
        raise NotImplementedError("local attention, softcap and ALiBi are not supported")
    with torch_device_fn.device(q.device):
        return inference_attention_forward(
            q,
            k_cache,
            v_cache,
            k=k,
            v=v,
            rotary_cos=rotary_cos,
            rotary_sin=rotary_sin,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            cache_leftpad=cache_leftpad,
            block_table=block_table,
            softmax_scale=softmax_scale,
            causal=causal,
            rotary_interleaved=rotary_interleaved,
            num_splits=num_splits,
            return_softmax_lse=return_softmax_lse,
            topk_idx=topk_idx,
        )


@torch.no_grad()
def infllmv2_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    *,
    return_softmax_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward only. Packed int32 offsets, optional [Hkv,total_q,K] logical block IDs."""
    if dropout_p or window_size != (-1, -1) or softcap or alibi_slopes is not None:
        raise NotImplementedError("dropout, local windows, softcap and ALiBi are unsupported")
    with torch_device_fn.device(q.device):
        result = inference_attention_forward(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            block_table=block_table,
            softmax_scale=softmax_scale,
            causal=causal,
            topk_idx=topk_idx,
            return_softmax_lse=return_softmax_lse or return_attn_probs,
        )
        if return_attn_probs:
            if topk_idx is not None:
                # OpenBMB folds each group of query heads into the sequence dimension.
                out, lse = result
                hkv = k.shape[-2]
                lse = lse.T.reshape(q.shape[0], hkv, -1).transpose(0, 1).reshape(hkv, -1)
                result = out, lse.contiguous()
            # OpenBMB returns an empty probability tensor when dropout is disabled.
            return (*result, q.new_empty((0,)))
        return result


@triton.jit
def _reduce_bitwise_or(a, b):
    return a | b


@triton.jit
def _convert_block_mask_kernel(
    input_ptr,
    output_ptr,
    num_blocks: tl.constexpr,
    num_words: tl.constexpr,
    mode: tl.constexpr,
    input_width: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    word = tl.program_id(1)
    i = tl.arange(0, block_size)
    if mode == "topk":
        # Reduce bounded tiles so the number of indices is independent of the Triton tile size.
        bits = tl.full((), 0, tl.uint64)
        for start in range(0, input_width, block_size):
            offset = start + i
            ids = tl.load(input_ptr + row * input_width + offset, offset < input_width, -1)
            valid = (ids >= 0) & (ids < num_blocks) & (ids // 64 == word)
            bit = tl.full((block_size,), 1, tl.uint64) << (ids & 63).to(tl.uint64)
            bits = bits | tl.reduce(tl.where(valid, bit, 0), 0, _reduce_bitwise_or)
        tl.store(output_ptr + row * num_words + word, bits)
    else:
        j = word * 64 + i
        if mode == "pack":
            mask = tl.load(input_ptr + row * num_blocks + j, j < num_blocks, False)
            bits = mask.to(tl.uint64) << i.to(tl.uint64)
            tl.store(output_ptr + row * num_words + word, tl.sum(bits, 0, dtype=tl.uint64))
        else:
            x = tl.load(input_ptr + row * num_words + word).to(tl.uint64)
            tl.store(output_ptr + row * num_blocks + j, (x >> i.to(tl.uint64)) & 1, j < num_blocks)


def convert_block_mask(x: torch.Tensor, length: int, *, mode: str) -> torch.Tensor:
    """Pack a boolean mask or TopK indices, or unpack 64-bit mask words."""
    if x.ndim < 1 or not x.is_cuda or length < 1:
        raise ValueError("expected nonempty GPU input")
    words = triton.cdiv(length, 64)
    k = x.shape[-1]
    if mode == "pack":
        expected_dtype = torch.bool
    elif mode == "unpack":
        expected_dtype = torch.int64
    elif mode == "topk":
        expected_dtype = torch.int32
    else:
        raise ValueError(f"Unknown block mask conversion: {mode}")
    if x.dtype != expected_dtype or (mode == "unpack" and k != words):
        raise ValueError("invalid mask type or width")
    if mode == "pack" and k != length:
        raise ValueError("boolean mask width must match the block count")
    if mode == "topk" and k == 0:
        return torch.zeros((*x.shape[:-1], words), device=x.device, dtype=torch.int64)
    with torch_device_fn.device(x.device):
        out = torch.empty(
            (*x.shape[:-1], length if mode == "unpack" else words),
            device=x.device,
            dtype=torch.bool if mode == "unpack" else torch.int64,
        )
        _convert_block_mask_kernel[(x.numel() // k, words)](
            x.contiguous(), out, length, words, mode, k,
            min(256, triton.next_power_of_2(k)) if mode == "topk" else 64,
        )
        return out


def blockmask_to_uint64(blockmask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack a boolean block mask and return its original width."""
    return convert_block_mask(blockmask, blockmask.shape[-1], mode="pack"), blockmask.shape[-1]


def uint64_to_bool(uint64_array: torch.Tensor, last_dim_size: int) -> torch.Tensor:
    """Unpack mask words, trimming padding at the last block."""
    return convert_block_mask(uint64_array, last_dim_size, mode="unpack")


def topk_to_uint64(
    topk_idx: torch.Tensor,
    max_seqlen_k: int,
    block_size: int,
    memory_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Pack TopK indices into new storage. OpenBMB accepts but ignores memory_buffer."""
    length = triton.cdiv(max_seqlen_k, block_size)
    return convert_block_mask(topk_idx, length, mode="topk"), length


@triton.jit
def _pool_offsets_kernel(cu_q, cu_k, cache, cu_kv, clipped, batch, width, tile: tl.constexpr):
    """Reconstruct KV offsets and bound each compressed sequence by the score width."""
    tl.store(cu_kv, tl.load(cu_q))
    tl.store(clipped, 0)
    cache_prefix = 0
    key_prefix = 0
    for start in range(0, batch, tile):
        i = start + tl.arange(0, tile)
        valid = i < batch
        q_end = tl.load(cu_q + i + 1, valid, 0)
        history = tl.load(cache + i, valid, 0)
        length = tl.load(cu_k + i + 1, valid, 0) - tl.load(cu_k + i, valid, 0)
        length = tl.minimum(length, width)
        tl.store(cu_kv + i + 1, q_end + cache_prefix + tl.cumsum(history, 0), valid)
        tl.store(clipped + i + 1, key_prefix + tl.cumsum(length, 0), valid)
        cache_prefix += tl.sum(history, 0)
        key_prefix += tl.sum(length, 0)


@triton.jit
def _pool_scores_wide_kernel(
    scores, out, cu_q, cu_k1, cu_kv, total_q, width, blocks,
    heads: tl.constexpr, block_size: tl.constexpr, step: tl.constexpr,
    initial: tl.constexpr, local: tl.constexpr, tile: tl.constexpr,
    pad: tl.constexpr, valid_only: tl.constexpr,
):
    generic._pool_scores_kernel(
        scores, out, cu_q, cu_k1, cu_kv, tl.cast(total_q, tl.int64),
        tl.cast(width, tl.int64), tl.cast(blocks, tl.int64),
        heads, block_size, step, step + pad, pad, initial, local, tile, valid_only,
    )


def max_pooling_1d_forward(
    scores: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    cache_lens: torch.Tensor | None,
    max_seqlen_q: int,
    cache_len: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int,
    stride: int,
) -> torch.Tensor:
    """Pool scores with the integer block_size // stride used by OpenBMB."""
    if (
        scores.ndim != 3
        or scores.dtype not in (torch.float16, torch.bfloat16)
        or block_size <= 0
        or stride <= 0
        or stride > block_size
    ):
        raise ValueError("invalid pool input or stride")
    _, total, width = scores.shape
    with torch_device_fn.device(scores.device):
        if cu_seqlens_q is None:
            cu_seqlens_q, cu_seqlens_k, cu_kv = torch.tensor(
                [[0, total], [0, width], [0, total + cache_len]], device=scores.device, dtype=torch.int32,
            ).unbind()
        else:
            batch = cu_seqlens_q.numel() - 1
            _validate_inference_metadata(cu_seqlens_q, (batch + 1,), scores.device)
            _validate_inference_metadata(cu_seqlens_k, (batch + 1,), scores.device)
            _validate_inference_metadata(cache_lens, (batch,), scores.device)
            cache_len = max_sequence_length(cache_lens, cumulative=False)
            cu_kv = torch.empty_like(cu_seqlens_q)
            clipped = torch.empty_like(cu_seqlens_k)
            _pool_offsets_kernel[(1,)](
                cu_seqlens_q, cu_seqlens_k, cache_lens, cu_kv, clipped, batch, width, 256,
            )
            cu_seqlens_k = clipped

        blocks = triton.cdiv(max_seqlen_q + cache_len, block_size)
        heads = scores.shape[0]
        out = scores.new_empty((heads, total, blocks))
        if out.numel():
            _pool_scores_wide_kernel[(max_seqlen_q, heads, cu_seqlens_q.numel() - 1)](
                scores.contiguous(), out, cu_seqlens_q, cu_seqlens_k, cu_kv, total, width, blocks,
                heads, block_size, block_size // stride, init_blocks, local_blocks,
                triton.next_power_of_2(blocks), pad=1, valid_only=False, num_warps=8,
            )
        return out


def max_pooling_1d(
    input: torch.Tensor,
    cache_len: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int = 64,
    stride: int = 16,
) -> torch.Tensor:
    """Max-pool compressed attention scores for one sequence."""
    return max_pooling_1d_forward(
        input,
        None,
        None,
        None,
        input.shape[1],
        cache_len,
        local_blocks,
        init_blocks,
        block_size,
        stride,
    )


def max_pooling_1d_varlen(
    input: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cache_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int = 64,
    stride: int = 16,
) -> torch.Tensor:
    """Max-pool packed scores using per-sequence cache lengths."""
    if input.shape[-1] != max_seqlen_k or cu_seqlens_k is None or cache_lens is None:
        raise ValueError("expected packed lengths and padded score width")
    return max_pooling_1d_forward(
        input,
        cu_seqlens_q,
        cu_seqlens_k,
        cache_lens,
        max_seqlen_q,
        0,
        local_blocks,
        init_blocks,
        block_size,
        stride,
    )


def _supports_dense_inference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (64, 128)
        and (not torch.is_grad_enabled() or not any(x.requires_grad for x in (q, k, v)))
    )


def _run_sparse_pipeline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    config: InfLLMV2Config,
    softmax_scale: float | None,
) -> torch.Tensor:
    # Top-k selection is discrete. Gradients flow through Stage-2 Q/K/V only.
    with torch.no_grad():
        k1, cu_k1 = compress_k(k, cu_seqlens_k, config.k1_kernel_size, config.k1_stride)
        k2, cu_k2 = compress_k(k, cu_seqlens_k, config.k2_kernel_size, config.k2_stride)
        # A single suffix query can see every compressed key in its KV history.
        score_causal = config.causal and max_seqlen_q > 1
        token_score = stage1(
            q, k1, k2, cu_seqlens_q, cu_k1, cu_k2, max_seqlen_q,
            config.k1_stride, config.k2_stride, softmax_scale, score_causal, cu_seqlens_k,
        )
        heads, total, width = token_score.shape
        blocks = triton.cdiv(max_seqlen_k, config.block_size)
        if max(token_score.numel(), heads * total * blocks) >= 2**31:
            block_score = token_score.new_empty((heads, total, blocks))
            _pool_scores_wide_kernel[(max_seqlen_q, heads, cu_seqlens_q.numel() - 1)](
                token_score, block_score, cu_seqlens_q, cu_k1, cu_seqlens_k, total, width, blocks,
                heads, config.block_size, config.block_size // config.k1_stride,
                config.init_blocks, config.local_blocks, triton.next_power_of_2(blocks),
                pad=config.k1_kernel_size // config.k1_stride - 1, valid_only=True, num_warps=8,
            )
        else:
            block_score = generic.pool_scores(
                token_score, cu_seqlens_q, cu_k1, max_seqlen_q,
                config.k1_kernel_size, config.k1_stride, config.block_size,
                config.init_blocks, config.local_blocks, cu_seqlens_k, max_seqlen_k,
                _valid_only=True,
            )
        selected = select_blocks(
            block_score, cu_seqlens_q, config.topk, config.block_size, cu_seqlens_k
        )
    return sparse_attention(
        q, k, v, selected, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        config.block_size, softmax_scale, config.causal,
    )


def infllmv2_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    config: InfLLMV2Config | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run packed NVIDIA prefill or a suffix query over a continuous KV cache."""
    config = config or InfLLMV2Config()
    config.validate()
    operator._validate_packed_inputs(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    cu_seqlens_q, cu_seqlens_k = cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous()
    with torch_device_fn.device(q.device):
        if max_seqlen_k < config.dense_len:
            if _supports_dense_inference(q, k, v):
                return infllmv2_attn_varlen_func(
                    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                    causal=True, softmax_scale=softmax_scale,
                )
            return _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
        return _run_sparse_pipeline(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            config, softmax_scale,
        )


def infllmv2_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_k: int,
    *,
    config: InfLLMV2Config | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run one query per sequence with the current token already in the cache."""
    batch = cu_seqlens_k.numel() - 1
    if q.ndim != 3 or q.shape[0] != batch:
        raise ValueError("decode q must have [batch, Hq, D] layout")
    cu_seqlens_q = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
    with torch_device_fn.device(q.device):
        _query_offsets_kernel[(triton.cdiv(batch + 1, 256),)](None, cu_seqlens_q, batch + 1, 256)
    return infllmv2_attention(
        q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k, 1, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )
