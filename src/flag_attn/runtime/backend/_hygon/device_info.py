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

import warnings
from dataclasses import dataclass
from functools import lru_cache

import torch

torch_device_fn = torch.cuda


@dataclass(frozen=True)
class DeviceInfo:
    device_id: int
    l2_cache_size: int
    sm_count: int
    max_shared_mem: int


@lru_cache(maxsize=None)
def get_device_id(device_index: int | None = None) -> int:
    if device_index is not None:
        return device_index
    try:
        return torch_device_fn.current_device()
    except Exception:
        warnings.warn(
            "[device_info] Failed to get current" " device, fallback to device_id=0."
        )
        return 0


@lru_cache(maxsize=None)
def get_device_properties(device_index: int | None = None):
    device_id = get_device_id(device_index)
    try:
        return torch_device_fn.get_device_properties(device_id)
    except Exception:
        warnings.warn(
            f"[device_info] Failed to get device"
            f" properties for device_id="
            f"{device_id}, fallback to None."
        )
        return None


@lru_cache(maxsize=None)
def get_device_capability(device_index: int | None = None) -> tuple[int, int]:
    device_id = get_device_id(device_index)
    try:
        result = torch_device_fn.get_device_capability(device_id)
        if result is None:
            warnings.warn(
                "[device_info] "
                "torch_device_fn"
                ".get_device_capability"
                " returned None "
                f"for device_id={device_id},"
                " fallback to (0, 0)."
            )
            return (0, 0)
        return result
    except Exception:
        warnings.warn(
            "[device_info] Failed to get device"
            " capability for "
            f"device_id={device_id} "
            "using torch_device_fn,"
            " fallback to (0, 0)."
        )
        return (0, 0)


@lru_cache(maxsize=None)
def get_device_info(device_index: int | None = None) -> DeviceInfo:
    props = get_device_properties(device_index)
    l2_cache_size = None
    sm_count = None
    if props is not None:
        if hasattr(props, "L2_cache_size"):
            l2_cache_size = props.L2_cache_size
        elif hasattr(props, "l2_cache_size"):
            l2_cache_size = props.l2_cache_size
        sm_count = getattr(props, "multi_processor_count", None) or getattr(
            props, "multiProcessorCount", None
        )
    max_shared_mem = None
    if props is not None:
        max_shared_mem = (
            getattr(props, "max_shared_mem", None)
            or getattr(props, "shared_memory_per_block_optin", None)
            or getattr(props, "shared_memory_per_block", None)
        )
    if max_shared_mem is None:
        try:
            import triton

            triton_props = triton.runtime.driver.active.utils.get_device_properties(
                get_device_id(device_index)
            )
            if hasattr(triton_props, "get"):
                max_shared_mem = triton_props.get("max_shared_mem")
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            pass
    if l2_cache_size is None:
        warnings.warn(
            "[device_info] Failed to get"
            " l2_cache_size, fallback to"
            " 40MB (A100 default)."
        )
        # default L2 cache size to 40MB for A100
        l2_cache_size = 40 * 1024 * 1024
    if sm_count is None:
        warnings.warn(
            "[device_info] Failed to get sm_count," " fallback to 108 (A100 default)."
        )
        # default sm_count to 108 for A100
        sm_count = 108
    if max_shared_mem is None:
        warnings.warn(
            "[device_info] Failed to get max_shared_mem, fallback to 0."
        )
        max_shared_mem = 0
    return DeviceInfo(
        device_id=get_device_id(device_index),
        l2_cache_size=l2_cache_size,
        sm_count=sm_count,
        max_shared_mem=max_shared_mem,
    )


def get_l2_cache_size(device_index: int | None = None) -> int:
    return get_device_info(device_index).l2_cache_size


def get_sm_count(device_index: int | None = None) -> int:
    return get_device_info(device_index).sm_count


def get_max_shared_memory(device_index: int | None = None) -> int:
    return get_device_info(device_index).max_shared_mem
