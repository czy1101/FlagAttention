# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def _short_tile(q, r, k, v, out, scale, T, head, origin, feature_start,
                D: tl.constexpr, H: tl.constexpr, Q: tl.constexpr,
                S: tl.constexpr, V: tl.constexpr):
    rows = origin + tl.arange(0, Q)
    cols = tl.arange(0, S)
    q_features = tl.arange(0, 128)
    v_features = feature_start + tl.arange(0, V)
    batch, h = head // H, head % H
    q_base = ((batch * T + rows[:, None]) * H + h) * D
    kv_base = ((batch * T + cols[:, None]) * H + h) * D
    key_rows = cols[:, None] < tl.minimum(T, origin + Q)
    row_mask = rows[:, None] < T
    features = q_features[None, :] < D
    qv = tl.load(q + q_base + q_features[None, :], row_mask & features, 0)
    rv = tl.load(r + q_base + q_features[None, :], row_mask & features, 0)
    key = tl.load(k + kv_base + q_features[None, :], key_rows & features, 0)
    qk = tl.dot(qv, tl.trans(key), out_dtype=tl.float32)
    rk = tl.dot(rv, tl.trans(key), out_dtype=tl.float32)
    qk *= scale * 1.4426950216
    logits = tl.where((rows[:, None] >= cols[None, :]) & (cols[None, :] < T), qk, -float("inf"))
    weights = tl.math.exp2(logits - tl.max(logits, axis=1, keep_dims=True))
    corrected = weights * rk
    inv = 1.0 / tl.sum(weights, 1, keep_dims=True)
    correction = tl.sum(corrected, 1, keep_dims=True)

    values = tl.load(v + kv_base + v_features[None, :], key_rows & (v_features[None, :] < D), 0)
    packed = tl.reshape(tl.permute(tl.join(weights, corrected), (0, 2, 1)), (2 * Q, S))
    pv = tl.dot(packed.to(values.dtype), values, out_dtype=tl.float32)
    a, b = tl.split(tl.permute(tl.reshape(pv, (Q, 2, V)), (0, 2, 1)))
    base = a * inv
    result = base + correction * inv * base - b * inv
    tl.store(out + q_base + v_features[None, :], result.to(out.dtype.element_ty),
             row_mask & (v_features[None, :] < D))


@triton.jit(do_not_specialize=["T"])
def parallax_short_prefill_t111(q, r, k, v, out, scale, T, D: tl.constexpr, H: tl.constexpr,
                                 Q: tl.constexpr, V: tl.constexpr):
    """Evaluate the causal prefix in one pass and partition the output channels."""
    split: tl.constexpr = tl.cdiv(D, V)
    origin = (tl.program_id(0) // split) * Q
    head = tl.program_id(1)
    feature_start = (tl.program_id(0) % split) * V
    if origin + Q <= 64:
        _short_tile(q, r, k, v, out, scale, T, head, origin, feature_start, D, H, Q, 64, V)
    else:
        _short_tile(q, r, k, v, out, scale, T, head, origin, feature_start, D, H, Q, 128, V)
