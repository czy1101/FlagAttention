# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA InfLLM-V2 inference and dispatch to optional Hopper kernels."""

from __future__ import annotations

import os
from contextlib import nullcontext

import torch

from flag_attn.runtime import torch_device_fn


def _force_generic():
    return os.getenv("FLAG_ATTN_FORCE_GENERIC", "0").lower() in {"1", "true", "yes", "on"}


def _hopper_forward(tensor):
    """Load Hopper implementations only for SM90 inputs."""
    if _force_generic() or not tensor.is_cuda or torch.cuda.get_device_capability(tensor.device) != (9, 0):
        return None
    from .hopper.infllmv2 import forward

    return forward


def _attention_backend(q):
    hopper = _hopper_forward(q)
    if hopper is not None:
        return hopper

    # The public package resolves decode while importing this module.
    from flag_attn.infllmv2 import operator

    return operator


def infllmv2_attention(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, config=None, softmax_scale=None,
):
    backend = _attention_backend(q)
    return backend.infllmv2_attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        config=config, softmax_scale=softmax_scale,
    )


def infllmv2_decode(q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, *, config=None, softmax_scale=None):
    backend = _attention_backend(q)
    return backend.infllmv2_decode(
        q, k_cache, v_cache, cu_seqlens_k, max_seqlen_k, config=config, softmax_scale=softmax_scale,
    )


def stage1(
    q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
    k1_stride=16, k2_stride=64, softmax_scale=None, causal=True, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    hopper = _hopper_forward(q)
    if hopper is None:
        from flag_attn.infllmv2 import forward

        implementation = forward.stage1
    else:
        implementation = hopper._stage1_triton
    # H100 only amortizes the double-buffered TMA/WGMMA setup at long prefill.
    if (
        _allow_tle and max_seqlen_q >= 65536
        and q.dtype == k1.dtype == k2.dtype == torch.bfloat16
        and q.shape[1] == 16 * k1.shape[1] and q.shape[2] in (64, 128)
        # Empty compressed K2 cannot be described by a CUDA TensorMap.
        and k1.shape[0] > 0 and k2.shape[0] > 0
        and hopper is not None and hopper.HAS_TLE
    ):
        implementation = hopper.stage1_tle_hopper
    with torch_device_fn.device(q.device) if hopper is not None else nullcontext():
        return implementation(
            q, k1, k2, cu_seqlens_q, cu_seqlens_k1, cu_seqlens_k2, max_seqlen_q,
            k1_stride, k2_stride, softmax_scale, causal, cu_seqlens_k,
        )


def select_blocks(
    block_score, cu_seqlens_q, topk, block_size=64, cu_seqlens_k=None,
    *, _allow_tle=True,
):
    hopper = _hopper_forward(block_score)
    if hopper is None:
        if topk <= 0 or topk > 2048 or topk & (topk - 1):
            raise ValueError("TopK must be a power of two no greater than 2048")
        from flag_attn.infllmv2 import forward

        return forward.select_blocks(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)
    if topk <= 0 or topk > 2048:
        raise ValueError("TopK must be in [1, 2048]")
    with torch_device_fn.device(block_score.device):
        # Only the streaming selector handles non-power-of-two requests.
        if topk & (topk - 1):
            return hopper._select_blocks_streaming(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)
        implementation = hopper._select_blocks_streaming
        if (
            _allow_tle and block_score.shape[1] >= 1024
            and 256 < block_score.shape[-1] <= 4096 and topk <= 64
            and block_score.dtype == torch.bfloat16 and hopper.HAS_TLE
            and hopper.max_sequence_length(cu_seqlens_q) >= 1024
        ):
            implementation = hopper.select_blocks_tle_radix
        return implementation(block_score, cu_seqlens_q, topk, block_size, cu_seqlens_k)


def sparse_attention(
    q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    block_size=64, softmax_scale=None, causal=True, *, _allow_tle=True,
):
    hopper = _hopper_forward(q)
    if (
        _allow_tle and (not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)))
        and max_seqlen_q >= 1024 and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[1] == 16 * k.shape[1] and q.shape[2] == 128 and block_size == 64
        and hopper is not None and hopper.HAS_TLE
    ):
        implementation = hopper.sparse_attention_tle_hopper
    else:
        from flag_attn.infllmv2 import forward

        implementation = forward.sparse_attention

    with torch_device_fn.device(q.device) if hopper is not None else nullcontext():
        return implementation(
            q, k, v, selected_blocks, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
            block_size, softmax_scale, causal,
        )


def _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    if _force_generic():
        from flag_attn.infllmv2 import operator

        return operator._dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
    from flag_attn.flash import attention as flash_attention

    chunks = []
    q_cu = cu_seqlens_q.detach().cpu().tolist()
    k_cu = cu_seqlens_k.detach().cpu().tolist()
    for qs, qe, ks, ke in zip(q_cu[:-1], q_cu[1:], k_cu[:-1], k_cu[1:]):
        q_seq = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_seq = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_seq = v[ks:ke].transpose(0, 1).unsqueeze(0)
        out = flash_attention(q_seq, k_seq, v_seq, causal=True, sm_scale=softmax_scale)
        chunks.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(chunks, dim=0)
