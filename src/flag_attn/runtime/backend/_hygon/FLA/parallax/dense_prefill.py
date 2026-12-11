# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _dense_prefill_tile(
    q, r, k, v, offsets, rows, cols, scale_log2, maximum, denominator,
    correction_sum, pv, BLOCK: tl.constexpr, D: tl.constexpr, CAUSAL: tl.constexpr,
):
    key = tl.load(k + offsets)
    qk = tl.dot(q, tl.trans(key), out_dtype=tl.float32) * scale_log2
    rk = tl.dot(r, tl.trans(key), out_dtype=tl.float32)
    if CAUSAL:
        qk = tl.where(rows[:, None] >= cols[None, :], qk, -float("inf"))
    new_maximum = tl.maximum(maximum, tl.max(qk, axis=1, keep_dims=True))
    safe_maximum = tl.where(new_maximum == -float("inf"), 0.0, new_maximum)
    alpha = tl.math.exp2(maximum - safe_maximum)
    p = tl.math.exp2(qk - safe_maximum)
    pr = p * rk
    denominator = alpha * denominator + tl.sum(p, axis=1, keep_dims=True)
    correction_sum = alpha * correction_sum + tl.sum(pr, axis=1, keep_dims=True)
    alpha_rows = tl.reshape(tl.permute(tl.join(alpha, alpha), (0, 2, 1)), (2 * BLOCK, 1))

    # Keep the V tile out of the QK/RK live range and reuse it for both PV terms.
    value = tl.load(v + offsets)
    weights = tl.reshape(tl.permute(tl.join(p, pr), (0, 2, 1)), (2 * BLOCK, BLOCK))
    pv = tl.dot(weights.to(value.dtype), value, out_dtype=tl.float32, acc=alpha_rows * pv)
    return new_maximum, denominator, correction_sum, pv


@triton.jit(do_not_specialize=["T"])
def parallax_dense_prefill(
    q, r, k, v, out, scale, T,
    B: tl.constexpr, H: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
    NT: tl.constexpr, BLOCK: tl.constexpr, KV_GROUPS: tl.constexpr = 0,
):
    """Forward-only causal prefill for contiguous, fully tiled input."""
    G: tl.constexpr = HQ // H
    pid = tl.program_id(0)
    # Long prefixes first, keeping all query heads for each KV head adjacent.
    if KV_GROUPS == 0:
        tile = NT - 1 - pid // (B * HQ)
        batch_head = (pid % (B * HQ)) // G
    else:
        # Bound the number of distinct KV heads competing for L2 during the long prefix.
        group_id = pid // (NT * G * KV_GROUPS)
        local = pid % (NT * G * KV_GROUPS)
        tile = NT - 1 - local // (G * KV_GROUPS)
        batch_head = group_id * KV_GROUPS + (local % (G * KV_GROUPS)) // G
    batch = batch_head // H
    head = batch_head % H
    query_head = head * G + pid % G
    origin = tile * BLOCK
    rows = origin + tl.arange(0, BLOCK)
    features = tl.arange(0, D)
    offsets = ((batch * T + rows[:, None]) * HQ + query_head) * D + features[None, :]
    kv_base = (batch * T * H + head) * D + features[None, :]

    qv = tl.load(q + offsets)
    rv = tl.load(r + offsets)
    maximum = tl.full((BLOCK, 1), -float("inf"), tl.float32)
    denominator = tl.zeros((BLOCK, 1), tl.float32)
    correction_sum = tl.zeros((BLOCK, 1), tl.float32)
    pv = tl.zeros((2 * BLOCK, D), tl.float32)
    scale_log2 = scale * 1.4426950216
    for col_tile in range(tile):
        cols = col_tile * BLOCK + tl.arange(0, BLOCK)
        kv_offsets = kv_base + cols[:, None] * (H * D)
        maximum, denominator, correction_sum, pv = _dense_prefill_tile(
            qv, rv, k, v, kv_offsets, rows, cols, scale_log2, maximum, denominator,
            correction_sum, pv, BLOCK, D, False,
        )
    cols = origin + tl.arange(0, BLOCK)
    kv_offsets = kv_base + cols[:, None] * (H * D)
    maximum, denominator, correction_sum, pv = _dense_prefill_tile(
        qv, rv, k, v, kv_offsets, rows, cols, scale_log2, maximum, denominator,
        correction_sum, pv, BLOCK, D, True,
    )
    pv_base, pv_correction = tl.split(tl.permute(tl.reshape(pv, (BLOCK, 2, D)), (0, 2, 1)))
    inverse = 1.0 / denominator
    base = pv_base * inverse
    result = base + correction_sum * inverse * base - pv_correction * inverse
    tl.store(out + offsets, result.to(out.dtype.element_ty))
