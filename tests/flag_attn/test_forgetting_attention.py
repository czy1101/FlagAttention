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

import gc
import weakref

import pytest
import torch
import torch.nn.functional as F

from flag_attn.forgetting.parallel import TLE_AVAILABLE
from flag_attn.testing import backend as test_backend
from flag_attn.testing.forgetting_attention import (
    CASES,
    DEFAULT_CASES,
    assert_bitwise,
    call_official,
    call_optimized,
    case_id,
    make_inputs,
    mathematical_reference,
    optimized_entry,
)


@pytest.mark.parametrize("case", CASES, ids=case_id)
@pytest.mark.parametrize("seed", [0, 1])
@torch.inference_mode()
@pytest.mark.skipif(test_backend.is_nvidia(), reason="NVIDIA uses the official Triton reference")
def test_forgetting_attention_matches_math(case, seed):
    inputs = make_inputs(case, seed)
    q, k, v, gate = inputs
    bounded = (
        (0.5 * F.normalize(q.float(), dim=-1)).to(q.dtype),
        (0.5 * F.normalize(k.float(), dim=-1)).to(k.dtype),
        v.clamp(-1, 1),
        -0.25 - gate.abs(),
    )
    comparisons = (
        (inputs, case, -1e9),
        (bounded, dict(case, scale=0.125), -10.0),
    )
    for test_inputs, test_case, threshold in comparisons:
        expected = mathematical_reference(test_inputs, test_case)
        for _ in range(2):
            actual = call_optimized(test_inputs, test_case, threshold=threshold)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            assert torch.isfinite(actual).all().item()
            assert torch.isfinite(expected).all().item()
            torch.testing.assert_close(
                actual, expected, atol=0.02, rtol=0.02,
                msg=lambda msg: f"threshold={threshold}: {msg}",
            )


CUDA_SM90 = test_backend.is_available() and test_backend.cuda_capability() == (9, 0)
pytestmark = [
    pytest.mark.parallel_forgetting_attn,
    pytest.mark.skipif(not test_backend.supports_operator("parallel_forgetting_attn"), reason="selected Forgetting Attention implementation is unavailable"),

]


@pytest.mark.parametrize("case", CASES, ids=case_id)
@pytest.mark.parametrize("seed", [0, 1])
@torch.inference_mode()
@pytest.mark.skipif(not test_backend.is_nvidia(), reason="official Triton reference requires NVIDIA")
def test_forgetting_attention_matches_official(case, seed):
    inputs = make_inputs(case, seed)
    expected = call_official(inputs, case)
    cold = call_optimized(inputs, case)
    warm = call_optimized(inputs, case)
    assert_bitwise(cold, expected)
    assert_bitwise(warm, expected)


@pytest.mark.parametrize("case", DEFAULT_CASES, ids=case_id)
@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="prefix preparation requires SM90/TLE")
def test_forgetting_attention_prefix_and_boundaries(case):
    from flag_attn.forgetting.parallel import prepare, h100_config
    inputs = make_inputs(case)
    b, m, n, h, hk, d = (case[k] for k in ("B", "M", "N", "HQ", "H", "D"))
    prep = h100_config(b, m, n, h, hk, d)[2]
    prefix, starts, _, _, bn = prepare(*inputs, False, None, case["scale"], -10.0, prep, True)
    expected_prefix = torch.cumsum(inputs[3].transpose(1, 2), -1, dtype=torch.float32)
    assert torch.equal(prefix, expected_prefix)
    qm = 1 if m == 1 else 128
    qpos = n - m + torch.arange(0, m, qm, device=test_backend.device)
    kpos = torch.arange(bn - 1, n + bn - 1, bn, device=test_backend.device).clamp_max(n - 1)
    anchors = expected_prefix[..., qpos]
    ends = expected_prefix[..., kpos]
    expected_starts = ((anchors[..., :, None] - ends[..., None, :]) < -10.0).sum(-1) * bn
    assert torch.equal(starts, expected_starts)


def _reuse_case(dtype="bfloat16"):
    return dict(B=2, M=65, N=129, HQ=4, H=4, D=64, scale=0.125,
                dtype=dtype, reference_kind="native", id="reuse")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="generic ACP implementation contract requires SM90/TLE")
def test_forgetting_attention_launch_reuse(dtype):
    case = _reuse_case(dtype)
    inputs = make_inputs(case, 37)
    for threshold, scale in [(-10.0, 1), (-5.0, 1.0), (-10.0, 0.125), (0.0, 0.125)]:
        assert_bitwise(call_optimized(inputs, case, threshold, scale),
                       call_official(inputs, case, threshold, scale))
    fresh = tuple(t.clone() for t in inputs)
    assert_bitwise(call_optimized(fresh, case), call_official(fresh, case))
    fresh[0].mul_(0.5)
    fresh[2].neg_()
    fresh[3].mul_(1.125)
    assert_bitwise(call_optimized(fresh, case), call_official(fresh, case))


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="generic ACP implementation contract requires SM90/TLE")
def test_forgetting_attention_gate_alignment(offset):
    case = _reuse_case()
    q, k, v, gate = make_inputs(case, 5)
    storage = torch.empty(gate.numel() + offset, device=test_backend.device, dtype=gate.dtype)
    shifted = storage[offset:].view_as(gate)
    shifted.copy_(gate)
    inputs = (q, k, v, shifted)
    assert_bitwise(call_optimized(inputs, case), call_official(inputs, case))


@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="generic ACP implementation contract requires SM90/TLE")
def test_forgetting_attention_nondefault_stream_and_lifetime():
    case = _reuse_case()
    for _ in range(2):
        stream = test_backend.device_fn.Stream()
        with test_backend.device_fn.stream(stream):
            inputs = make_inputs(case, 8)
            expected = call_official(inputs, case)
            out = call_optimized(inputs, case)
            assert_bitwise(out, expected)
        stream.synchronize()
        refs = [weakref.ref(t) for t in (*inputs, out)]
        del inputs, expected, out
        gc.collect()
        assert all(ref() is None for ref in refs), "launch plan retains caller tensors"


@pytest.mark.parametrize("problem", ["head_first", "seq_start", "threshold_none", "threshold_positive",
                                    "threshold_nan", "scale_inf", "gate_dtype", "q_dtype", "noncontiguous"])
@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="generic ACP implementation contract requires SM90/TLE")
def test_forgetting_attention_rejects_unsupported(problem):
    case = _reuse_case()
    q, k, v, gate = make_inputs(case)
    kwargs = dict(head_first=False, seq_start=None, sm_scale=0.125, adaptive_threshold=-10.0)
    if problem == "head_first":
        kwargs["head_first"] = True
    elif problem == "seq_start":
        kwargs["seq_start"] = torch.zeros(2, device=test_backend.device, dtype=torch.int32)
    elif problem == "threshold_none":
        kwargs["adaptive_threshold"] = None
    elif problem == "threshold_positive":
        kwargs["adaptive_threshold"] = 1.0
    elif problem == "threshold_nan":
        kwargs["adaptive_threshold"] = float("nan")
    elif problem == "scale_inf":
        kwargs["sm_scale"] = float("inf")
    elif problem == "gate_dtype":
        gate = gate.half()
    elif problem == "q_dtype":
        q = q.float()
    else:
        q = torch.empty((*q.shape[:-1], q.shape[-1] * 2), device=test_backend.device, dtype=q.dtype)[..., ::2]
    with pytest.raises((NotImplementedError, ValueError)):
        optimized_entry()(q, k, v, gate, **kwargs)


@pytest.mark.parametrize("id", ["S031", "S034", "S024"])
@torch.inference_mode()
@pytest.mark.skipif(not CUDA_SM90 or not TLE_AVAILABLE, reason="generic ACP implementation contract requires SM90/TLE")
def test_forgetting_attention_explicit_async_and_hot_launch(id):
    from flag_attn.forgetting.parallel import capture
    case = next(c for c in CASES if c["id"] == id)
    inputs = make_inputs(case)
    call_optimized(inputs, case)
    with capture() as records:
        call_optimized(inputs, case)
    test_backend.device_fn.synchronize()
    attention = [r for r in records if "cp.async.bulk.tensor" in r[1].asm["ptx"]]
    assert len(attention) == 1
    _, compiled, _, _, cache_hit = attention[0]
    assert cache_hit
    assert ("wgmma.mma_async" in compiled.asm["ptx"]) == (case["M"] > 1)
