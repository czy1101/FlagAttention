# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025 FlagGems. All rights reserved.
# Adapted for the MetaX backend from FlagGems.

# Fused gate cumsum, KKT construction, and triangular inversion.

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from flag_attn.FLA.compat import libentry, libtuner
from flag_attn.FLA.index import prepare_chunk_indices
from flag_attn.FLA.utils import is_tma_supported
from flag_attn.FLA.utils import exp, make_tensor_descriptor


FLA_TRIL_PRECISION = os.environ.get("FLAG_ATTN_TRIL_PRECISION", "ieee")
ALLOWED_TRIL_PRECISIONS = {"ieee", "tf32", "tf32x3"}
if FLA_TRIL_PRECISION not in ALLOWED_TRIL_PRECISIONS:
    raise ValueError(
        "FLAG_ATTN_TRIL_PRECISION must be one of "
        f"{sorted(ALLOWED_TRIL_PRECISIONS)}, got {FLA_TRIL_PRECISION}"
    )


@triton.jit
def _quadrant(tile, SIDE: tl.constexpr, ROW: tl.constexpr, COL: tl.constexpr):
    half: tl.constexpr = SIDE // 2
    upper, lower = tl.split(tl.permute(tl.reshape(tile, (2, half, SIDE)), (1, 2, 0)))
    if ROW == 0:
        strip = upper
    else:
        strip = lower
    left, right = tl.split(tl.permute(tl.reshape(strip, (half, 2, half)), (0, 2, 1)))
    if COL == 0:
        return left
    else:
        return right


@triton.jit
def _block16(tile, BT: tl.constexpr, ROW: tl.constexpr, COL: tl.constexpr):
    if ROW >= BT or COL >= BT:
        return tl.full((16, 16), 0, tl.float32)
    elif BT == 16:
        return tile
    elif BT == 32:
        return _quadrant(tile, 32, ROW // 16, COL // 16)
    else:
        tl.static_assert(BT == 64)
        part = _quadrant(tile, 64, ROW // 32, COL // 32)
        return _quadrant(part, 32, ROW % 32 // 16, COL % 32 // 16)


@triton.jit
def _join_inverse_columns(left, right, WIDTH: tl.constexpr):
    pairs = tl.join(left, right)
    return tl.reshape(tl.permute(pairs, (0, 2, 1)), (16, 2 * WIDTH))


@triton.jit
def _store_inverse_rows(base, rows, T, first_row, H: tl.constexpr, BT: tl.constexpr):
    ptr = tl.make_block_ptr(
        base, (T, BT), (H * BT, 1), (first_row, 0), (16, BT), (1, 0)
    )
    tl.store(
        ptr,
        rows.to(ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@triton.jit
def _inverse_diagonal32(lower, PRECISION: tl.constexpr):
    # Apply the two-by-two triangular block inverse formula at each level.
    # Each pair's unit lower inverse has diagonal ones and one negated coefficient.
    ix = tl.arange(0, 32)
    row = ix[:, None]
    col = ix[None, :]
    same_pair = row // 2 == col // 2
    inverse = (row == col).to(tl.float32) - tl.where(same_pair, lower, 0.0)
    for level in tl.static_range(1, 5):
        half = 1 << level
        siblings = row // (2 * half) == col // (2 * half)
        cross = siblings & ((row & half) != 0) & ((col & half) == 0)
        neg_l10 = tl.where(cross, -lower, 0.0)
        # For each pair only the lower-left quadrant is updated: -S11 L10 S00.
        right = tl.dot(neg_l10, inverse, input_precision=PRECISION)
        inverse = inverse + tl.dot(inverse, right, input_precision=PRECISION)
    return inverse


@triton.jit
def _solve_two_blocks32(lower, PRECISION: tl.constexpr):
    s00 = _inverse_diagonal32(_quadrant(lower, 64, 0, 0), PRECISION)
    s11 = _inverse_diagonal32(_quadrant(lower, 64, 1, 1), PRECISION)
    p10 = -_quadrant(lower, 64, 1, 0)
    s10 = tl.dot(s11, tl.dot(p10, s00, input_precision=PRECISION), input_precision=PRECISION)
    # Return the same 16x16 register tiles consumed by the existing store path.
    return (
        _quadrant(s00, 32, 0, 0), _quadrant(s00, 32, 1, 0), _quadrant(s00, 32, 1, 1),
        _quadrant(s10, 32, 0, 0), _quadrant(s10, 32, 0, 1), _quadrant(s11, 32, 0, 0),
        _quadrant(s10, 32, 1, 0), _quadrant(s10, 32, 1, 1), _quadrant(s11, 32, 1, 0),
        _quadrant(s11, 32, 1, 1),
    )


@libentry()
@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@libtuner(
    configs=[
        triton.Config({"BK": BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64, 128]
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=["H", "K", "BT", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel(
    g_in,
    g_out,
    k,
    beta,
    A_inv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_TMA: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    # Keep adjacent heads of one token chunk next to each other in the launch order.
    program = tl.program_id(0)
    i_t, i_h = program // H, program % H
    i_b = tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # ---------- cumsum ----------
    p_g_in = tl.make_block_ptr(
        g_in + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    p_g_out = tl.make_block_ptr(
        g_out + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    b_g = tl.load(p_g_in, boundary_check=(0,)).to(tl.float32)
    b_g = tl.cumsum(b_g, axis=0)
    tl.store(p_g_out, b_g.to(p_g_out.dtype.element_ty), boundary_check=(0,))

    # Form the gated strictly lower-triangular matrix for this chunk.
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_beta = tl.make_block_ptr(
        beta + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
    )
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k + (bos * Hg + i_h // (H // Hg)) * K,
            (T, K),
            (Hg * K, 1),
            (i_t * BT, i_k * BK),
            (BT, BK),
            (1, 0),
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_kb = b_k * b_beta[:, None]
        b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))
    b_g_diff = b_g[:, None] - b_g[None, :]
    b_A = b_A * exp(b_g_diff)
    m_A_kkt = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A_kkt, b_A, 0)

    A_inv_base = A_inv + (bos * H + i_h) * BT
    if BT == 64:
        (
            b_Ai_11, b_Ai_21, b_Ai_22, b_Ai_31, b_Ai_32, b_Ai_33,
            b_Ai_41, b_Ai_42, b_Ai_43, b_Ai_44,
        ) = _solve_two_blocks32(b_A, DOT_PRECISION)
    else:
        # Read the solve blocks directly from the FP32 KKT tile.
        o_i = tl.arange(0, 16)
        m_A = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_A_11 = _block16(b_A, BT, 0, 0)
        b_A_22 = _block16(b_A, BT, 16, 16)
        b_A_33 = _block16(b_A, BT, 32, 32)
        b_A_44 = _block16(b_A, BT, 48, 48)

        b_Ai_11 = -tl.where(m_A, b_A_11, 0)
        b_Ai_22 = -tl.where(m_A, b_A_22, 0)
        b_Ai_33 = -tl.where(m_A, b_A_33, 0)
        b_Ai_44 = -tl.where(m_A, b_A_44, 0)

        for i in range(2, min(16, T - i_t * BT)):
            b_a_11 = tl.sum(tl.where((o_i == i)[:, None], -b_A_11, 0.0), 0)
            b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
            b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
        for i in range(16 + 2, min(32, T - i_t * BT)):
            b_a_22 = tl.sum(tl.where((o_i == i - 16)[:, None], -b_A_22, 0.0), 0)
            b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
            b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
        for i in range(32 + 2, min(48, T - i_t * BT)):
            b_a_33 = tl.sum(tl.where((o_i == i - 32)[:, None], -b_A_33, 0.0), 0)
            b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
            b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
        for i in range(48 + 2, min(64, T - i_t * BT)):
            b_a_44 = tl.sum(tl.where((o_i == i - 48)[:, None], -b_A_44, 0.0), 0)
            b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
            b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
        b_Ai_11 += m_I
        b_Ai_22 += m_I
        b_Ai_33 += m_I
        b_Ai_44 += m_I

        b_A_21 = _block16(b_A, BT, 16, 0)
        b_A_31 = _block16(b_A, BT, 32, 0)
        b_A_32 = _block16(b_A, BT, 32, 16)
        b_A_41 = _block16(b_A, BT, 48, 0)
        b_A_42 = _block16(b_A, BT, 48, 16)
        b_A_43 = _block16(b_A, BT, 48, 32)

        b_Ai_21 = -tl.dot(
            tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
            b_Ai_11,
            input_precision=DOT_PRECISION,
        )
        b_Ai_32 = -tl.dot(
            tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION),
            b_Ai_22,
            input_precision=DOT_PRECISION,
        )
        b_Ai_43 = -tl.dot(
            tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION),
            b_Ai_33,
            input_precision=DOT_PRECISION,
        )
        b_Ai_31 = -tl.dot(
            b_Ai_33,
            tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_42 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_41 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )

    if not USE_TMA:
        # Write each complete row once, including the zeros above the diagonal.
        if BT == 16:
            row0 = b_Ai_11
        else:
            zero = tl.full((16, 16), 0, tl.float32)
            row0 = _join_inverse_columns(b_Ai_11, zero, 16)
            row1 = _join_inverse_columns(b_Ai_21, b_Ai_22, 16)
            if BT == 64:
                zeros = tl.full((16, 32), 0, tl.float32)
                row0 = _join_inverse_columns(row0, zeros, 32)
                row1 = _join_inverse_columns(row1, zeros, 32)
                row2 = _join_inverse_columns(
                    _join_inverse_columns(b_Ai_31, b_Ai_32, 16),
                    _join_inverse_columns(b_Ai_33, zero, 16),
                    32,
                )
                row3 = _join_inverse_columns(
                    _join_inverse_columns(b_Ai_41, b_Ai_42, 16),
                    _join_inverse_columns(b_Ai_43, b_Ai_44, 16),
                    32,
                )

        first_row = i_t * BT
        _store_inverse_rows(A_inv_base, row0, T, first_row, H, BT)
        if BT >= 32:
            _store_inverse_rows(A_inv_base, row1, T, first_row + 16, H, BT)
        if BT == 64:
            _store_inverse_rows(A_inv_base, row2, T, first_row + 32, H, BT)
            _store_inverse_rows(A_inv_base, row3, T, first_row + 48, H, BT)
    else:
        desc_o = make_tensor_descriptor(A_inv_base, [T, BT], [H * BT, 1], [16, 16])
        desc_o.store(
            [i_t * BT + 0, 0],
            b_Ai_11.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 16, 16],
            b_Ai_22.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 32],
            b_Ai_33.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 48],
            b_Ai_44.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 16, 0],
            b_Ai_21.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 0],
            b_Ai_31.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 32, 16],
            b_Ai_32.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 0],
            b_Ai_41.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 16],
            b_Ai_42.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )
        desc_o.store(
            [i_t * BT + 48, 32],
            b_Ai_43.to(desc_o.dtype, fp_downcast_rounding="rtne"),
        )


def chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril(
    g: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused kernel: cumsum(g) + KKT(L) + solve_tril(L -> inv). Returns (g_out, A_inv).
    w_u stays a separate kernel (e.g. recompute_w_u_fwd) for HGMMA."""
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    BT = chunk_size
    output_dtype = output_dtype or k.dtype
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # Preserve cumulative log-decay precision across the staged kernels.
    # Rounding a long/strong decay to FP16/BF16 corrupts exp(g_i - g_j).
    g_out = torch.empty_like(g, dtype=torch.float32)
    use_tma = is_tma_supported and BT == 64
    # The descriptor path writes only the lower subblocks.
    allocate_inverse = torch.zeros if use_tma else torch.empty
    A_inv = allocate_inverse((B, T, H, BT), device=g.device, dtype=output_dtype)

    def grid(meta):
        return (NT * H, 1 if cu_seqlens is not None else B)

    chunk_gated_delta_rule_fused_cumsum_kkt_solve_tril_kernel[grid](
        g_in=g,
        g_out=g_out,
        k=k,
        beta=beta,
        A_inv=A_inv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        IS_VARLEN=cu_seqlens is not None,
        USE_TMA=use_tma,
        DOT_PRECISION=FLA_TRIL_PRECISION,
    )
    return g_out, A_inv
