# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Hopper inference interfaces for InfLLM-V2."""

from __future__ import annotations

import torch
import triton

from flag_attn.runtime import torch_device_fn

from . import forward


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
        return forward.inference_attention_forward(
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
        result = forward.inference_attention_forward(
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
            return_softmax_lse=return_softmax_lse,
            return_attn_probs=return_attn_probs,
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


def blockmask_to_uint64(blockmask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack a boolean block mask and return its original width."""
    return forward.convert_block_mask(blockmask, blockmask.shape[-1], mode="pack"), blockmask.shape[-1]


def uint64_to_bool(uint64_array: torch.Tensor, last_dim_size: int) -> torch.Tensor:
    """Unpack mask words, trimming padding at the last block."""
    return forward.convert_block_mask(uint64_array, last_dim_size, mode="unpack")


def topk_to_uint64(
    topk_idx: torch.Tensor,
    max_seqlen_k: int,
    block_size: int,
    memory_buffer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Pack TopK indices into new storage. OpenBMB accepts but ignores memory_buffer."""
    length = triton.cdiv(max_seqlen_k, block_size)
    return forward.convert_block_mask(topk_idx, length, mode="topk"), length


def max_pooling_1d(
    input: torch.Tensor,
    cache_len: int,
    local_blocks: int,
    init_blocks: int,
    block_size: int = 64,
    stride: int = 16,
) -> torch.Tensor:
    """Max-pool compressed attention scores for one sequence."""
    return forward.max_pooling_1d_forward(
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
    return forward.max_pooling_1d_forward(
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
        y = forward.stage1(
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
