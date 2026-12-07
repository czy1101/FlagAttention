"""Forgetting Attention / ACP correctness tests.

Run: python -m pytest tests/flag_attn/test_forgetting_attention.py -v
Operator marker: parallel_forgetting_attn.
Shared inputs and reference adapters live in flag_attn.testing.forgetting_attention.
"""

import gc
import os
import weakref

import pytest
import torch

from flag_attn import capture_forgetting_attention, prepare_forgetting_attention
from flag_attn.testing import backend as test_backend
from flag_attn.testing.forgetting_attention import (
    CASES,
    DEFAULT_CASES,
    assert_bitwise,
    call_official,
    call_optimized,
    case_id,
    make_inputs,
    optimized_entry,
)
from flag_attn.utils import has_triton_tle

TLE_AVAILABLE = has_triton_tle(3, 6, 0, required_api=("gpu.wgmma", "gpu.copy", "gpu.set_layout"))

CUDA_SM90 = test_backend.is_nvidia() and test_backend.cuda_capability() == (9, 0)
HOPPER_EXPECTED = CUDA_SM90 and TLE_AVAILABLE and os.environ.get("FLAG_ATTN_FORCE_GENERIC", "0") != "1"
pytestmark = [
    pytest.mark.parallel_forgetting_attn,
    pytest.mark.skipif(not test_backend.supports_operator("parallel_forgetting_attn"), reason="selected Forgetting Attention implementation is unavailable"),

]


@pytest.mark.parametrize("case", CASES, ids=case_id)
@pytest.mark.parametrize("seed", [0, 1])
@torch.inference_mode()
def test_forgetting_attention_matches_official(case, seed):
    inputs = make_inputs(case, seed)
    expected = call_official(inputs, case)
    cold = call_optimized(inputs, case)
    warm = call_optimized(inputs, case)
    assert_bitwise(cold, expected)
    assert_bitwise(warm, expected)


@pytest.mark.parametrize("case", DEFAULT_CASES, ids=case_id)
@torch.inference_mode()
def test_forgetting_attention_prefix_and_boundaries(case):
    inputs = make_inputs(case)
    b, m, n, h, hk, d = (case[k] for k in ("B", "M", "N", "HQ", "H", "D"))
    prefix, starts, _, _, bn = prepare_forgetting_attention(*inputs, False, None, case["scale"], -10.0, 1, True)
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
def test_forgetting_attention_gate_alignment(offset):
    case = _reuse_case()
    q, k, v, gate = make_inputs(case, 5)
    storage = torch.empty(gate.numel() + offset, device=test_backend.device, dtype=gate.dtype)
    shifted = storage[offset:].view_as(gate)
    shifted.copy_(gate)
    inputs = (q, k, v, shifted)
    assert_bitwise(call_optimized(inputs, case), call_official(inputs, case))


@torch.inference_mode()
def test_forgetting_attention_nondefault_stream_and_lifetime():
    if not all(hasattr(test_backend.device_fn, name) for name in ("Stream", "stream")):
        pytest.skip("backend does not expose streams")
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
def test_forgetting_attention_rejects_unsupported(problem):
    if not HOPPER_EXPECTED and problem in ("head_first", "seq_start", "threshold_none", "noncontiguous"):
        pytest.skip("this restriction applies only to the Hopper specialization")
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
def test_forgetting_attention_explicit_async_and_hot_launch(id):
    case = next(c for c in CASES if c["id"] == id)
    inputs = make_inputs(case)
    call_optimized(inputs, case)
    with capture_forgetting_attention() as records:
        call_optimized(inputs, case)
    test_backend.device_fn.synchronize()
    if HOPPER_EXPECTED:
        attention = [r for r in records if "cp.async.bulk.tensor" in r[1].asm.get("ptx", "")]
        assert len(attention) == 1
        _, compiled, _, _, cache_hit = attention[0]
        assert cache_hit
        assert ("wgmma.mma_async" in compiled.asm["ptx"]) == (case["M"] > 1)
    else:
        assert any(r[0].__name__ == "_fwd_kernel" for r in records)
