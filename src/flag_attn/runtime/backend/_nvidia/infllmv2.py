# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""NVIDIA policy for InfLLM-V2; unsupported shapes use standard Triton."""

import os

import torch

from flag_attn.infllmv2 import forward as generic
from flag_attn.infllmv2 import operator


def _force_generic():
    return os.getenv("FLAG_ATTN_FORCE_GENERIC", "0").lower() in {"1", "true", "yes", "on"}


def _implementation(tensor):
    """Select SM90 per input device, independently of optional TLE support."""
    if not _force_generic() and tensor.is_cuda and torch.cuda.get_device_capability(tensor.device) == (9, 0):
        from .hopper.infllmv2 import forward

        return forward
    return None


def infllmv2_attention(q, *args, **kwargs):
    return (_implementation(q) or operator).infllmv2_attention(q, *args, **kwargs)


def infllmv2_decode(q, *args, **kwargs):
    return (_implementation(q) or operator).infllmv2_decode(q, *args, **kwargs)


def stage1(q, *args, **kwargs):
    return (_implementation(q) or generic).stage1(q, *args, **kwargs)


def select_blocks(block_score, *args, **kwargs):
    return (_implementation(block_score) or generic).select_blocks(block_score, *args, **kwargs)


def sparse_attention(q, *args, **kwargs):
    return (_implementation(q) or generic).sparse_attention(q, *args, **kwargs)


def _dense_packed(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    if _force_generic():
        from flag_attn.infllmv2.operator import _dense_packed as portable

        return portable(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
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
