"""Shared-KV Looped Attention component for DarkMatter blocks.

Executes ``num_loops`` attention passes inside a single attention slot: Pass 1
computes and caches full-context causal K/V, and Passes ``2..R`` attend over
Pass-1's shared global KV plus a ``local_window_size`` sliding window with
pass-specific learned query/norm offsets.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from klab.components import Component


class SharedKVAttentionParams(BaseModel):
    """Settings under ``attention.params`` for ``kind: darkmatter_shared_kv``."""

    model_config = ConfigDict(extra="forbid")

    num_loops: int = Field(default=3, strict=True, ge=1, le=16)
    local_window_size: int = Field(default=64, strict=True, ge=4, le=4096)
    implementation: Literal["sdpa", "flex", "reference"] = "sdpa"


def build(model, attention, params: SharedKVAttentionParams):
    from torch import nn

    from klab.config.darkmatter import TrunkLoopConfig
    from klab.model.attention.dense import DenseAttention
    from klab.model.darkmatter import SharedKVLoopAdapter

    class SharedKVAttentionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = DenseAttention(
                hidden_dim=model.hidden_dim,
                num_heads=model.num_heads,
                max_seq_len=model.max_seq_len,
                rope_base=attention.rope_base,
                num_kv_heads=model.num_kv_heads,
                implementation=params.implementation,
            )
            self.adapter = SharedKVLoopAdapter(
                hidden_dim=model.hidden_dim,
                num_heads=model.num_heads,
                num_kv_heads=model.num_kv_heads,
                cfg=TrunkLoopConfig(
                    num_loops=params.num_loops,
                    local_window_size=params.local_window_size,
                ),
            )
            self.num_loops = params.num_loops

        def forward(self, x):
            shared_kv = None
            h = x
            total_delta = None
            for r in range(self.num_loops):
                delta, shared_kv = self.adapter.forward_pass(
                    self.base, h, loop_index=r, shared_kv=shared_kv
                )
                total_delta = delta if total_delta is None else (total_delta + delta)
                h = h + delta
            assert total_delta is not None
            return total_delta

    return SharedKVAttentionBlock()


COMPONENT = Component(
    "attention", "darkmatter_shared_kv", build, params=SharedKVAttentionParams
)
