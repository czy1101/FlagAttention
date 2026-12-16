# Copyright 2024 SageAttention Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl

_TILE_CONFIGS = [
    triton.Config({"BLOCK_M": block_m, "BLOCK_N": block_n}, num_warps=num_warps, num_stages=1)
    for block_m, block_n in ((64, 64), (128, 64), (128, 32))
    for num_warps in (4, 8)
]


def _prune_tile_configs(configs, named_args, **kwargs):
    if torch.version.hip is not None:
        expected_warps = 4
    else:
        expected_warps = 4 if kwargs["HEAD_DIM"] == 64 else 8
    return [config for config in configs if config.num_warps == expected_warps]

@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                    K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                    start_m, mask_ptrs, stride_maskn,
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
                    K_SCALE_BLOCK: tl.constexpr,
                    ):
    lo, hi = 0, kv_len
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_block = None
        skip = False
        if mask_ptrs is not None:
            if mask_ptrs.dtype.element_ty == tl.int1:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
            else:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=-1.0e6)
        if not skip:
            k_mask = offs_n[None, :] < (kv_len - start_n)
            k = tl.load(K_ptrs, mask=k_mask)
            k_scale = tl.load(K_scale_ptr + start_n // K_SCALE_BLOCK)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)

            if mask_block is not None:
                if mask_block.dtype == tl.int1:
                    qk = qk + tl.where(mask_block, 0, -1.0e6)
                else:
                    qk = qk + mask_block
            else:
                qk += tl.where(k_mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij

            acc = acc * alpha[:, None]

            v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n))
            p = p.to(tl.float16)

            acc += tl.dot(p, v, out_dtype=tl.float16)
            m_i = m_ij
        K_ptrs += BLOCK_N * stride_kn
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i

@triton.jit
def _attn_fwd_inner_static(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                           K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                           start_m, mask_ptrs, stride_maskn,
                           BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                           STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
                           KV_BLOCKS: tl.constexpr, FULL_KV: tl.constexpr,
                           K_SCALE_BLOCK: tl.constexpr,
                           ):
    for block_id in tl.static_range(0, KV_BLOCKS):
        start_n = block_id * BLOCK_N
        K_block_ptrs = K_ptrs + start_n * stride_kn
        K_scale_block_ptr = K_scale_ptr + (block_id * BLOCK_N) // K_SCALE_BLOCK
        V_block_ptrs = V_ptrs + start_n * stride_vn
        mask_block = None
        skip = False
        if mask_ptrs is not None:
            if mask_ptrs.dtype.element_ty == tl.int1:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=False)
            else:
                mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=(offs_m[:, None] < qo_len) & (offs_n[None, :] < kv_len - start_n), other=-1.0e6)
        if not skip:
            if FULL_KV:
                k = tl.load(K_block_ptrs)
            else:
                k_mask = offs_n[None, :] < (kv_len - start_n)
                k = tl.load(K_block_ptrs, mask=k_mask, other=0)
            k_scale = tl.load(K_scale_block_ptr)

            qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)

            if mask_block is not None:
                if mask_block.dtype == tl.int1:
                    qk = qk + tl.where(mask_block, 0, -1.0e6)
                else:
                    qk = qk + mask_block
            elif not FULL_KV:
                qk += tl.where(k_mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij

            acc = acc * alpha[:, None]

            if FULL_KV:
                v = tl.load(V_block_ptrs)
            else:
                v = tl.load(
                    V_block_ptrs,
                    mask=offs_n[:, None] < (kv_len - start_n),
                    other=0,
                )
            p = p.to(tl.float16)

            acc += tl.dot(p, v, out_dtype=tl.float16)
            m_i = m_ij
    return acc, l_i, m_i

@triton.autotune(
    configs=_TILE_CONFIGS,
    key=["qo_len", "kv_len", "H", "HEAD_DIM", "num_kv_groups", "RETURN_LSE"],
    prune_configs_by={"early_config_prune": _prune_tile_configs},
    cache_results=True,
)
@triton.heuristics({
    "KV_BLOCKS": lambda args: triton.cdiv(args["kv_len"], args["BLOCK_N"]),
    "FULL_KV": lambda args: args["kv_len"] % args["BLOCK_N"] == 0,
})
@triton.jit
def _attn_fwd(Q, K, V, Q_scale, K_scale, Out, mask, Lse,
              stride_qz, stride_qh, stride_qn,
              stride_kz, stride_kh, stride_kn,
              stride_vz, stride_vh, stride_vn,
              stride_oz, stride_oh, stride_on,
              stride_maskz, stride_maskh, stride_maskm, stride_maskn,
              qo_len, kv_len, H: tl.constexpr, num_kv_groups: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              STAGE: tl.constexpr,
              RETURN_LSE: tl.constexpr,
              STATIC_KV: tl.constexpr,
              KV_BLOCKS: tl.constexpr,
              FULL_KV: tl.constexpr,
              Q_SCALE_BLOCK: tl.constexpr,
              K_SCALE_BLOCK: tl.constexpr,
              ):
    start_m = tl.program_id(0)

    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)

    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, Q_SCALE_BLOCK)
    k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, K_SCALE_BLOCK)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
    Q_scale_ptr = Q_scale + q_scale_offset + (start_m * BLOCK_M) // Q_SCALE_BLOCK
    K_ptrs = K + (off_z * stride_kz + (off_h // num_kv_groups) * stride_kh) + offs_n[None, :] * stride_kn + offs_k[:, None]
    K_scale_ptr = K_scale + k_scale_offset
    V_ptrs = V + (off_z * stride_vz + (off_h // num_kv_groups) * stride_vh) + offs_n[:, None] * stride_vn + offs_k[None, :]
    O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]
    if mask is None:
        mask_ptrs = None
    else:
        mask_ptrs = mask + (off_z * stride_maskz + off_h * stride_maskh) + offs_m[:, None] * stride_maskm + offs_n[None, :] * stride_maskn

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q = tl.load(Q_ptrs, mask = offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)
    if STATIC_KV:
        acc, l_i, m_i = _attn_fwd_inner_static(acc, l_i, m_i, q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                               start_m, mask_ptrs, stride_maskn,
                                               BLOCK_M, HEAD_DIM, BLOCK_N,
                                               4 - STAGE, offs_m, offs_n, KV_BLOCKS, FULL_KV,
                                               K_SCALE_BLOCK
                                               )
    else:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len, K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                        start_m, mask_ptrs, stride_maskn,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        4 - STAGE, offs_m, offs_n, K_SCALE_BLOCK
                                        )
    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask = (offs_m[:, None] < qo_len))

    if RETURN_LSE:
        lse_ptrs = Lse + (off_z * qo_len * H + off_h * qo_len) + offs_m
        l_i = tl.log2(l_i) + m_i
        tl.store(lse_ptrs, l_i, mask = (offs_m < qo_len))


@triton.jit
def _sage_pack_v(V, P):
    # Within 16 tokens, interleave four row groups to match the QK MMAC
    # lane order. Adjacent PV tiles produce eight consecutive output values.
    tile = tl.program_id(0)
    r = tl.arange(0, 16)
    d = tl.arange(0, 128)
    idx = tile * 2048 + r[:, None] * 128 + d[None, :]
    v = tl.load(V + idx)
    y = tl.trans(v.reshape(4, 4, 4, 4, 2, 4), 2, 1, 5, 3, 4, 0).reshape(16, 128)
    tl.store(P + idx, y)


@triton.constexpr_function
def _sage_gfx936_program(t):
    """Emit one wave64 program for a 64-row by 128-channel output tile.

    v0:127 are FP32 output accumulators, v128:159 hold int8 queries.
    v160:207 double-buffer K/V for 16 tokens each. v208:223 hold scores,
    v224:231 the per-row reference and denominator. v232:243 are scratch.
    The program reads Q, K, packed V and K scales. Triton owns the stores.
    """
    lines = []
    e = lines.append

    def vr(n, w=4):
        return f"v[{n}:{n+w-1}]"

    def load(slot):
        for z in range(2):
            e(f"buffer_load_dwordx4 {vr(160+slot*24+z*4)}, $138, s[28:31], s21 offen offset:{64*z}")
        for z in range(2, 6):
            e(f"buffer_load_dwordx4 {vr(160+slot*24+z*4)}, $132, s[16:19], s20 offen offset:{(z-2)*1024}")

    # Row-major Q and K, packed V. Resource base addresses are per head.
    e("s_mov_b64 s[16:17], $130")
    e("s_mov_b32 s18, 0x7ffffffe")
    e("s_mov_b32 s19, 0x27000")
    for j in range(4):
        for i in range(2):
            e(f"global_load_dwordx4 {vr(128+8*j+4*i)}, ${128+j//2}, off offset:{2048*(j%2)+i*64}")
    e("s_mov_b64 s[28:29], $137")
    e("s_mov_b32 s30, 0x7ffffffe")
    e("s_mov_b32 s31, 0x27000")
    e("s_mov_b32 s20, 0")
    e("s_mov_b32 s21, 0")
    e("s_mov_b32 s26, 0")
    load(0)
    for i in list(range(128)) + list(range(224, 232)):
        e(f"v_mov_b32 v{i}, 0")
    # The signed int8 dot lies in [-2^21, 2^21]. With this bias, the
    # integer bits are an exact FP32 representation of 10485760 + dot.
    # Fold the bias correction and softmax shift into the scale FMA.
    for i in range(232, 236):
        e(f"v_mov_b32 v{i}, 0x4b200000")
    slow = []
    e("s_mov_b32 s25, 0x3c003c00")
    e("1:")
    e("s_load_dword s27, $131, s26")
    e("s_add_u32 s26, s26, 4")
    # Four 16-token steps share one K scale. Clamp the final lookahead.
    for step in range(4):
        slot = step % 2
        a = 160 + slot * 24
        e("s_add_u32 s20, s20, 4096")
        if step == 3:
            e(f"s_min_u32 s20, s20, {t*256-4096}")
        e("s_lshr_b32 s21, s20, 1")
        load(1 - slot)
        # Current K precedes four current V and six next-tile requests.
        e("s_waitcnt vmcnt(10)")
        for z in range(4):
            for r in range(4):
                dst = vr(208 + r * 4)
                acc = dst if z else vr(232)
                e(f"v_mmac_i32_16x16x32_i8 {dst}, {vr(128+8*r+2*z,2)}, {vr(a+2*z,2)}, {acc}")
        if step == 0:
            e("s_waitcnt lgkmcnt(0)")
            e("v_mul_f32 v242, s27, $133")

        def factors():
            e("v_mov_b32 v243, v242")
            for r in range(3):
                e(f"v_fma_f32 v{236+2*r}, -v242, v232, -v{224+r}")
                e(f"v_mov_b32 v{237+2*r}, v{236+2*r}")

        if step == 0:
            factors()
        for i in range(208, 220, 2):
            e(f"v_pk_fma_f32 {vr(i,2)}, v[242:243], {vr(i,2)}, {vr(236+((i-208)//4)*2,2)}")
        e(f"v_fma_f32 v{a}, v242, v232, v227")
        for i in range(220, 224):
            e(f"v_fma_f32 v{i}, v242, v{i}, -v{a}")
        # Recenter on the first tile and whenever a shifted log2 score
        # exceeds 13. exp2(13) is representable in the FP16 PV operand.
        for i in range(5):
            p = 208 + i * 3
            e(f"v_max3_f32 v{a+i}, v{p}, v{p+1}, v{p+2}")
        e(f"v_max3_f32 v{a+5}, v{a}, v{a+1}, v{a+2}")
        e(f"v_max3_f32 v{a+6}, v{a+3}, v{a+4}, v223")
        e(f"v_max_f32 v{a+6}, v{a+5}, v{a+6}")
        if step == 0:
            e("s_cmp_eq_u32 s26, 4")
            e("s_cbranch_scc1 5f")
        e(f"v_cmp_lt_f32 vcc, 0x41500000, v{a+6}")
        e(f"s_cbranch_vccnz {step+5}f")
        e(f"{step+11}:")

        # Collect the infrequent rescaling blocks outside the hot loop.
        branch = len(lines)
        e(f"{step+5}:")
        for r in range(4):
            p = 208 + r * 4
            e(f"v_max3_f32 v236, v{p}, v{p+1}, v{p+2}")
            e(f"v_max_f32 v236, v236, v{p+3}")
            for i in range(3):
                e(f"ds_bpermute_b32 v{232+i}, ${134+i}, v236")
            e("s_waitcnt lgkmcnt(0)")
            e("v_max3_f32 v236, v236, v232, v233")
            e("v_max_f32 v236, v236, v234")
            if step == 0:
                e("s_cmp_eq_u32 s26, 4")
                e("s_cbranch_scc1 4f")
            e("v_max_f32 v236, 0, v236")
            e("v_exp_f32 v240, -v236")
            e("v_mov_b32 v241, v240")
            e(f"v_mul_f32 v{228+r}, v240, v{228+r}")
            for i in range(32 * r, 32 * r + 32, 2):
                e(f"v_pk_mul_f32 {vr(i,2)}, {vr(i,2)}, v[240:241]")
            if step == 0:
                e("4:")
            e(f"v_add_f32 v{224+r}, v{224+r}, v236")
            for i in range(p, p + 4):
                e(f"v_sub_f32 v{i}, v{i}, v236")
        for i in range(232, 235):
            e(f"v_mov_b32 v{i}, 0x4b200000")
        factors()
        e(f"s_branch {step+11}b")
        slow.extend(lines[branch:])
        del lines[branch:]

        # The FP32 denominator and PV use the same packed FP16 weights.
        for i in range(16):
            e(f"v_exp_f32 v{208+i}, v{208+i}")
        for i in range(8):
            e(f"v_cvt_pkrtz_f16_f32 v{208+i}, v{208+2*i}, v{209+2*i}")
        for h in range(2):
            for r in range(4):
                e(f"v_dot2_f32_f16 v{228+r}, v{208+2*r+h}, s25, v{228+r}")
        e("s_waitcnt vmcnt(6)")
        for z in range(8):
            for r in range(4):
                dst = vr(32 * r + 4 * z)
                e(f"v_mmac_f32_16x16x16_f16 {dst}, {vr(208+2*r,2)}, {vr(a+8+2*z,2)}, {dst}")
    e(f"s_cmp_lt_u32 s26, {t//16}")
    e("s_cbranch_scc1 1b")
    e("s_waitcnt vmcnt(0)")
    for r in range(4):
        for j in range(3):
            e(f"ds_bpermute_b32 v{232+j}, ${134+j}, v{228+r}")
        e("s_waitcnt lgkmcnt(0)")
        for j in range(3):
            e(f"v_add_f32 v{228+r}, v{228+r}, v{232+j}")
        e(f"v_rcp_f32 v{228+r}, v{228+r}")
    for r in range(4):
        e(f"v_mov_b32 v236, v{228+r}")
        e(f"v_mov_b32 v237, v{228+r}")
        for i in range(32 * r, 32 * r + 32, 2):
            e(f"v_pk_mul_f32 {vr(i,2)}, {vr(i,2)}, v[236:237]")
    e("s_branch 21f")
    lines.extend(slow)
    e("21:")
    return "\n".join(lines)


@triton.constexpr_function
def _sage_gfx936_constraints():
    return ",".join(
        [f"=&{{v{i}}}" for i in range(128)]
        + ["v", "v", "s", "s", "v", "v", "v", "v", "v", "s", "v"]
        + [f"~{{v{i}}}" for i in range(128, 244)]
        + [f"~{{s{i}}}" for i in range(16, 32)]
        + ["~{vcc}", "~{scc}", "~{memory}"]
    )


@triton.jit
def _sage_gfx936_fwd(Q, K, P, QS, KS, O, T: tl.constexpr):
    bh = tl.program_id(1)
    lane = tl.arange(0, 64)
    row = tl.program_id(0) * 64
    q = Q + bh * T * 128 + (row + lane % 16) * 128 + lane // 16 * 16
    qs = tl.load(QS + bh * (T // 128) + row // 128)
    y = tl.inline_asm_elementwise(
        _sage_gfx936_program(T),
        constraints=_sage_gfx936_constraints(),
        args=[
            q.to(tl.int64),
            (q + 4096).to(tl.int64),
            (P + bh * T * 128).to(tl.int64),
            (KS + bh * (T // 64)).to(tl.int64),
            lane * 16,
            qs,
            (lane ^ 16) * 4,
            (lane ^ 32) * 4,
            (lane ^ 48) * 4,
            (K + bh * T * 128).to(tl.int64),
            lane % 16 * 128 + lane // 16 * 16,
        ],
        dtype=(tl.float32,) * 128,
        is_pure=False,
        pack=1,
    )
    for z in tl.static_range(16):
        a = tl.join(
            tl.join(tl.join(y[8 * z], y[8 * z + 4]), tl.join(y[8 * z + 2], y[8 * z + 6])),
            tl.join(tl.join(y[8 * z + 1], y[8 * z + 5]), tl.join(y[8 * z + 3], y[8 * z + 7])),
        ).reshape(64, 8)
        ptr = O + bh * T * 128 + (row + lane % 16 + (z // 4) * 16) * 128 + (lane // 16) * 8 + (z % 4) * 32
        u = a.to(tl.uint32, bitcast=True)
        # Round finite FP32 values to the nearest BF16, ties to even.
        val = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        tl.store(ptr.to(tl.pointer_type(tl.uint16))[:, None] + tl.arange(0, 8)[None, :], val.to(tl.uint16))


# Compiled launchers only. No tensors, output data, or streams are retained.
_gfx936_launchers = {}


def _gfx936_dense(q, k, v, q_scale, k_scale):
    shape = q.shape
    if len(shape) != 4 or k.shape != shape or v.shape != shape:
        return None
    b, h, t, d = shape
    if d != 128 or not b or not h or t < 512 or t % 128 or q.numel() >= (1 << 30):
        return None
    if q_scale.shape != (b, h, t // 128) or k_scale.shape != (b, h, t // 64):
        return None
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.float16:
        return None
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        return None
    device = q.device
    if not q.is_cuda or not (device == k.device == v.device == q_scale.device == k_scale.device):
        return None
    if device.index != torch.cuda.current_device():
        return None
    for tensor in (q, k, v, q_scale, k_scale):
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return None

    key = (device.index, b * h, t)
    launch = _gfx936_launchers.get(key)
    if launch is None:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        if arch.split(":")[0] != "gfx936":
            return None
        pack_grid = (b * h * t // 16, 1, 1)
        grid = (t // 64, b * h, 1)
        packed = torch.empty_like(v)
        pack_kernel = _sage_pack_v[pack_grid](v, packed, num_warps=4, num_stages=1)
        out = torch.empty_like(v, dtype=torch.bfloat16)
        kernel = _sage_gfx936_fwd[grid](q, k, packed, q_scale, k_scale, out, t, num_warps=1, num_stages=1)
        if len(_gfx936_launchers) >= 32:
            _gfx936_launchers.pop(next(iter(_gfx936_launchers)), None)
        _gfx936_launchers[key] = (pack_kernel[pack_grid], kernel[grid])
    else:
        pack, compute = launch
        packed = torch.empty_like(v)
        pack(v, packed)
        out = torch.empty_like(v, dtype=torch.bfloat16)
        compute(q, k, packed, q_scale, k_scale, out, t)
    return out, torch.empty(0, dtype=torch.float32, device="cpu")


def forward(q, k, v, q_scale, k_scale, tensor_layout="HND", attn_mask=None,
            output_dtype=torch.float16, return_lse=False, maxnreg=None):
    if (output_dtype == torch.bfloat16 and tensor_layout == "HND" and attn_mask is None
            and not return_lse and maxnreg is None and torch.version.hip is not None):
        result = _gfx936_dense(q, k, v, q_scale, k_scale)
        if result is not None:
            return result

    stage = 1

    o = torch.empty(q.shape, dtype=output_dtype, device=q.device)

    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(1), q.stride(2)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(1), k.stride(2)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(1), v.stride(2)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(1), o.stride(2)
    elif tensor_layout == "NHD":
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape

        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(2), q.stride(1)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(2), k.stride(1)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(2), v.stride(1)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(2), o.stride(1)
    else:
        raise ValueError(f"tensor_layout {tensor_layout} not supported")

    if attn_mask is not None:
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = attn_mask.stride(0), attn_mask.stride(1), attn_mask.stride(2), attn_mask.stride(3)
    else:
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask = 0, 0, 0, 0

    HEAD_DIM_K = head_dim
    num_kv_groups = h_qo // h_kv

    if return_lse:
        lse = torch.empty([b, h_qo, qo_len], dtype=torch.float32, device=q.device)
    else:
        lse = torch.empty([0], dtype=torch.float32, device='cpu')

    def grid(meta):
        return (triton.cdiv(qo_len, meta["BLOCK_M"]), h_qo, b)
    # Unroll only short KV sequences; long sequences use the equivalent loop.
    static_kv = kv_len <= 256
    launch_options = {}
    if maxnreg is not None and maxnreg <= 0:
        raise ValueError("maxnreg must be positive")

    _attn_fwd[grid](
        q, k, v, q_scale, k_scale, o, attn_mask, lse,
        stride_bz_q, stride_h_q, stride_seq_q,
        stride_bz_k, stride_h_k, stride_seq_k,
        stride_bz_v, stride_h_v, stride_seq_v,
        stride_bz_o, stride_h_o, stride_seq_o,
        stride_bz_mask, stride_h_mask, stride_m_mask, stride_n_mask,
        qo_len, kv_len,
        h_qo, num_kv_groups,
        HEAD_DIM=HEAD_DIM_K,
        STAGE=stage, RETURN_LSE=return_lse, STATIC_KV=static_kv,
        Q_SCALE_BLOCK=128, K_SCALE_BLOCK=64,
        **launch_options)

    return o, lse
