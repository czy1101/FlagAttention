# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Public exports for MetaX gated delta rule.

from .api import chunk_gated_delta_rule
from .chunk import chunk_gated_delta_rule_fwd

__all__ = ["chunk_gated_delta_rule", "chunk_gated_delta_rule_fwd"]
