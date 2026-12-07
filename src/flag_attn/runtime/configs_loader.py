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

from functools import lru_cache
from inspect import signature
from pathlib import Path

import triton
import yaml

from .backend import get_backend_name


def _expand_config_entries(entries, op_name):
    """Expand grouped config entries into flat per-config entry mappings.

    Legacy format: each entry maps META (a dict) plus launch parameters at
    the top level; such entries pass through unchanged. Grouped format: each
    entry maps META (a list of dicts) and launch_configs (a list of dicts);
    it expands in group order, then META order, then launch_configs order,
    and every produced entry gets its own copies of the launch parameters
    and the META dict, so loaded results stay isolated from the YAML data
    and from each other.
    """
    expanded = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{op_name}: config entry #{index} must be a mapping, "
                f"got {entry!r}"
            )
        meta = entry.get("META")
        if isinstance(meta, list):
            launch_configs = entry.get("launch_configs")
            if not isinstance(launch_configs, list) or not launch_configs:
                raise ValueError(
                    f"{op_name}: config entry #{index} with a grouped META "
                    f"list requires a non-empty launch_configs list"
                )
            if not meta:
                raise ValueError(
                    f"{op_name}: config entry #{index} has an empty META "
                    f"group"
                )
            for meta_index, meta_item in enumerate(meta):
                if not isinstance(meta_item, dict):
                    raise ValueError(
                        f"{op_name}: config entry #{index} "
                        f"META[{meta_index}] must be a mapping, "
                        f"got {meta_item!r}"
                    )
                for launch_index, launch in enumerate(launch_configs):
                    if not isinstance(launch, dict):
                        raise ValueError(
                            f"{op_name}: config entry #{index} "
                            f"launch_configs[{launch_index}] must be a "
                            f"mapping, got {launch!r}"
                        )
                    flat = dict(launch)
                    flat["META"] = dict(meta_item)
                    expanded.append(flat)
        elif "launch_configs" in entry:
            raise ValueError(
                f"{op_name}: config entry #{index} uses launch_configs "
                f"without a grouped META list"
            )
        elif meta is None or isinstance(meta, dict):
            expanded.append(entry)
        else:
            raise ValueError(
                f"{op_name}: config entry #{index} META must be a mapping "
                f"or a list of mappings, got {meta!r}"
            )
    return expanded


class TunedConfigLoader:
    def __init__(self, backend: str | None = None):
        backend = backend or get_backend_name()
        config_path = (
            Path(__file__).parent / "backend" / f"_{backend}" / "tune_configs.yaml"
        )
        try:
            with config_path.open() as config_file:
                self._configs = yaml.safe_load(config_file) or {}
        except FileNotFoundError:
            self._configs = {}
        self._config_parameters = signature(triton.Config).parameters

    @lru_cache(maxsize=None)
    def get_tuned_config(self, op_name: str) -> list[triton.Config]:
        result = []
        entries = _expand_config_entries(
            self._configs.get(op_name, []), op_name
        )
        for entry in entries:
            kwargs = {}
            for name in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
                if name in entry and name in self._config_parameters:
                    kwargs[name] = entry[name]
            result.append(triton.Config(entry.get("META", {}), **kwargs))
        return result
