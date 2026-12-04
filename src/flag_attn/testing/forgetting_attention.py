# Copyright 2026 FlagOS Contributors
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

import importlib
from functools import lru_cache

import torch
import torch.nn.functional as F

from flag_attn.testing import backend as test_backend

# Preserve case order: benchmark reports use the S001..S090 IDs.
_CASE_FIELDS = ("B", "M", "N", "HQ", "H", "D", "dtype", "scale")
_CASE_CONFIGS = [
    # Ragged shapes and GQA.
    (1, 63, 63, 1, 1, 64, "float16", 1.0),
    (3, 111, 111, 2, 2, 100, "float16", 1.0),
    (3, 1024, 1024, 8, 2, 60, "float16", 0.1),
    (3, 1024, 1024, 8, 2, 128, "float16", 0.1),
    (4, 2048, 2048, 8, 2, 64, "float16", 0.1),
    *[(4, n, n, 32, 32, 64, "bfloat16", 1.3)
      for n in (1024, 2048, 2432, 3008, 3072, 4096, 4160, 6144, 8192, 2368, 8256)],
    *[(b, 4096, 4096, h, h, d, "bfloat16", 1.3) for b, h, d in (
        (1, 1, 64), (1, 8, 64), (1, 32, 64), (2, 8, 64), (4, 8, 64),
        (8, 8, 64), (4, 32, 32), (4, 32, 128), (2, 32, 64), (8, 32, 64),
        (4, 16, 64), (4, 64, 64), (2, 16, 64), (2, 64, 64),
    )],
    # Sequence tile boundaries.
    *[(2, n, n, 8, 8, 64, "bfloat16", 1.3) for n in (
        1, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025,
        2047, 2048, 2049, 4095, 4097, 8191, 8192, 8193,
    )],
    *[(2, 1025, 1025, 8, 8, d, dtype, 1.3) for dtype, dims in (
        ("float16", (16, 32, 64, 128)), ("bfloat16", (16, 32, 128)),
    ) for d in dims],
    *[(b, 2048, 2048, h, h, 64, "bfloat16", 1.3)
      for b, h in ((1, 1), (1, 8), (1, 32), (8, 8), (2, 64), (8, 32))],
    # Queries align to the last M KV positions.
    *[(b, m, n, h, h, 64, "bfloat16", 1.3) for b, m, n, h in (
        (2, 1, 63, 8), (2, 63, 111, 8), (4, 1020, 2098, 2),
        (4, 1024, 2048, 2), (2, 2048, 4096, 8), (2, 4096, 8192, 8),
    )],
    (4, 2048, 2048, 8, 8, 64, "bfloat16", 1.3),
    (2, 257, 257, 8, 8, 64, "bfloat16", 1.3),
    (1, 63, 63, 1, 1, 64, "bfloat16", 1.3),
    (2, 257, 257, 8, 8, 64, "float16", 1.3),
    (2, 1024, 1024, 8, 8, 128, "bfloat16", 1.3),
    (2, 512, 1024, 8, 8, 64, "bfloat16", 1.3),
    *[(4, n, n, 32, 32, 64, "bfloat16", 1.3) for n in range(2496, 2945, 64)],
    *[(4, n, n, 32, 32, 64, "bfloat16", 1.3)
      for n in (2559, 2561, 2623, 2625, 2687, 2689)],
    (4, 1020, 2098, 2, 2, 64, "float16", 1.3),
    (4, 1024, 2048, 2, 2, 128, "float16", 1.3),
    (4, 4096, 4096, 32, 32, 64, "float16", 1.3),
]
CASES = []
for _index, _row in enumerate(_CASE_CONFIGS, 1):
    _case = dict(zip(_CASE_FIELDS, _row))
    _case["id"] = f"S{_index:03d}"
    _case["reference_kind"] = (
        "native" if _case["D"] in (16, 32, 64, 128) and _case["HQ"] == _case["H"] else "adapted"
    )
    CASES.append(_case)
del _index, _row, _case
DEFAULT_IDS = ("S001", "S003", "S011", "S024", "S031", "S034", "S064")
DEFAULT_CASES = [case for case in CASES if case["id"] in DEFAULT_IDS]

def case_id(case):
    return f'{case["id"]}-{case["dtype"]}-{case["reference_kind"]}'


def make_inputs(case, seed=0):
    generator = torch.Generator(device=test_backend.device).manual_seed(seed)
    b, m, n, hq, hkv, d = (case[k] for k in ("B", "M", "N", "HQ", "H", "D"))
    dtype = getattr(torch, case["dtype"])
    q = torch.randn((b, m, hq, d), device=test_backend.device, dtype=dtype, generator=generator)
    k = torch.randn((b, n, hkv, d), device=test_backend.device, dtype=dtype, generator=generator)
    v = torch.randn((b, n, hkv, d), device=test_backend.device, dtype=dtype, generator=generator)
    gate = F.logsigmoid(torch.empty((b, n, hq), device=test_backend.device, dtype=torch.float32)
                       .uniform_(0.0, 10.0, generator=generator))
    return q, k, v, gate


@lru_cache(maxsize=1)
def optimized_entry():
    return importlib.import_module("flag_attn").parallel_forgetting_attn


@lru_cache(maxsize=1)
def official_entry():
    return importlib.import_module("flag_attn.forgetting.naive").forgetting_attention


def call_optimized(inputs, case, threshold=-10.0, scale=None):
    return optimized_entry()(*inputs, head_first=False, seq_start=None,
                             sm_scale=case["scale"] if scale is None else scale,
                             adaptive_threshold=threshold)


def call_official(inputs, case, threshold=-10.0, scale=None):
    q, k, v, gate = inputs
    # Include padding, GQA expansion, and output cropping in reference timing.
    d = case["D"]
    padded = 1 << (d - 1).bit_length()
    if d != padded:
        q, k, v = (F.pad(t, (0, padded - d)) for t in (q, k, v))
    groups = case["HQ"] // case["H"]
    if groups != 1:
        k, v = (t.repeat_interleave(groups, dim=2) for t in (k, v))
    out = official_entry()(q, k, v, gate, head_first=False, seq_start=None,
                           sm_scale=case["scale"] if scale is None else scale,
                           adaptive_threshold=threshold)
    return out if d == padded else out[..., :d].contiguous()


@torch.inference_mode()
def mathematical_reference(inputs, case, query_chunk=64):
    """Unpruned reference with FP32 reductions and bounded score memory."""
    q, k, v, gate = inputs
    b, m, hq, d = q.shape
    n, hk = k.shape[1:3]
    prefix = gate.transpose(1, 2).float().cumsum(-1)
    out = torch.empty_like(q)
    keys = torch.arange(n, device=q.device)
    for head in range(hq):
        kh = head // (hq // hk)
        kt = k[:, :, kh].float().transpose(1, 2)
        vt = v[:, :, kh].float()
        for start in range(0, m, query_chunk):
            end = min(start + query_chunk, m)
            pos = n - m + torch.arange(start, end, device=q.device)
            if m == 1:
                # Round Q*K to the input dtype before FP32 reduction, as in the vector kernel.
                products = (q[:, :1, head].float() * k[:, :, kh].float()).to(q.dtype)
                scores = products.float().sum(-1)[:, None, :] * case["scale"]
            else:
                scores = torch.matmul(q[:, start:end, head].float(), kt) * case["scale"]
            scores += prefix[:, head, pos, None] - prefix[:, head, None, :]
            scores.masked_fill_(keys[None, None, :] > pos[None, :, None], -float("inf"))
            out[:, start:end, head] = torch.matmul(scores.softmax(-1), vt).to(q.dtype)
    return out


def assert_bitwise(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all().item(), "non-finite optimized output"
    assert torch.isfinite(expected).all().item(), "non-finite reference output"
    assert torch.equal(actual.contiguous().view(torch.int16),
                       expected.contiguous().view(torch.int16)), (
        f"outputs differ; max_abs={(actual.float() - expected.float()).abs().max().item()}"
    )
