# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# MetaX adaptations by FlagOS Contributors are licensed under Apache-2.0.
# Portions derived from flash-linear-attention retain the MIT notice below.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

# Forward dispatch and chunked execution for MetaX gated delta rule.

import logging

import torch

from .layout import contiguous

from ..chunk_delta_h import chunk_gated_delta_rule_fwd_h
from .chunk_fused_tail_vblock import (
    can_use_fused_tail_vblock,
    chunk_gated_delta_rule_fused_tail_vblock,
)
from .chunk_fused_forward import (
    can_use_two_kernel_fused_forward,
    chunk_gdn_two_kernel_fwd,
)
from ..chunk_o import chunk_fwd_o
from .fused_cumsum_kkt_solve_tril import (
    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril,
)
from flag_attn.FLA.utils import SUPPRESS_LEVEL
from .wy_fast import recompute_w_u_fwd

logger = logging.getLogger(__name__)


def _chunk_size_for_sequence(T: int, is_varlen: bool) -> int:
    if is_varlen:
        return 64
    return min(64, max(16, 1 << (T - 1).bit_length()))


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
):
    logger.debug("GEMS CHUNK GATED DELTA RULE FWD")
    gate_dtype = g.dtype
    q_contiguous = q.is_contiguous()
    k_contiguous = k.is_contiguous()
    v_contiguous = v.is_contiguous()
    g_contiguous = g.is_contiguous()
    beta_contiguous = beta.is_contiguous()
    initial_state_contiguous = initial_state is None or initial_state.is_contiguous()
    cu_seqlens_contiguous = cu_seqlens is None or cu_seqlens.is_contiguous()
    if not (
        q_contiguous
        and k_contiguous
        and v_contiguous
        and g_contiguous
        and beta_contiguous
        and initial_state_contiguous
        and cu_seqlens_contiguous
    ):
        if not q_contiguous:
            q = contiguous(q)
        if not k_contiguous:
            k = contiguous(k)
        if not v_contiguous:
            v = contiguous(v)
        if not g_contiguous:
            g = contiguous(g)
        if not beta_contiguous:
            beta = contiguous(beta)
        if not initial_state_contiguous:
            initial_state = contiguous(initial_state)
        if not cu_seqlens_contiguous:
            cu_seqlens = contiguous(cu_seqlens)

    chunk_size = _chunk_size_for_sequence(q.shape[1], cu_seqlens is not None)

    if can_use_two_kernel_fused_forward(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    ):
        g, A = chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
            g=g,
            k=k,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            output_dtype=k.dtype,
        )
        o, final_state = chunk_gdn_two_kernel_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            scale=float(scale),
        )
        return g.to(gate_dtype), o, A, final_state, None, None, None

    g, A = chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
        g=g,
        k=k,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        output_dtype=k.dtype,
    )
    block_v = 128 if v.shape[-1] == 128 else 64
    pipe_stages = 5 if v.shape[-1] >= 256 else (3 if v.shape[-1] == 128 else 2)
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        block_v=block_v,
        pipe_stages=pipe_stages,
    )
    if SUPPRESS_LEVEL < 3 and can_use_fused_tail_vblock(
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    ):
        o, final_state = chunk_gated_delta_rule_fused_tail_vblock(
            q=q,
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            scale=scale,
        )
        return g.to(gate_dtype), o, A, final_state, None, None, None
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    if SUPPRESS_LEVEL < 3:
        return g.to(gate_dtype), o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        return g.to(gate_dtype), o, A, final_state, w, h, v_new
