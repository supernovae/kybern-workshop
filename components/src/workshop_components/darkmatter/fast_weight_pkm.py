"""Implicit Rank-r PKM Fast-Weight Operator Synthesizer component.

Synthesizes input-retrieved low-rank operator factors ``(U, V)`` of rank ``r``
plus scalar abstain gate ``g_abstain = sigmoid(w_g^T q^(r) + b_g)``, contracting
strictly via ``(B, S, D) -> (B, S, r) -> (B, S, D)`` without ever materializing
a ``(B, S, D, D)`` tensor.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from klab.components import Component


class FastWeightPKMParams(BaseModel):
    """Settings under ``model.ffn_params`` for ``ffn: darkmatter_fast_pkm``."""

    model_config = ConfigDict(extra="forbid")

    num_heads: int = Field(default=2, strict=True, gt=0)
    key_dim: int = Field(default=64, strict=True, gt=0)
    num_subkeys: int = Field(default=2048, strict=True, gt=0)
    top_m: int = Field(default=32, strict=True, gt=0)
    top_k: int = Field(default=32, strict=True, gt=0)
    tucker_rank: int = Field(default=4, strict=True, gt=0)
    value_dim: int = Field(default=1920, strict=True, gt=0)
    operator_rank: int = Field(default=16, strict=True, ge=1, le=128)
    shared_pool_group: str | None = None
    sparse_lr_multiplier: float = Field(default=5.0, ge=0.0)
    adagrad_eps: float = Field(default=1e-8, gt=0.0)
    adagrad_init: float = Field(default=1e-6, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> FastWeightPKMParams:
        if self.top_m > self.num_subkeys:
            raise ValueError("top_m cannot exceed num_subkeys")
        if self.top_k > self.top_m * self.top_m:
            raise ValueError("top_k cannot exceed top_m * top_m")
        if self.value_dim < 2 * self.operator_rank:
            raise ValueError("value_dim must be >= 2 * operator_rank")
        for field_name in ("sparse_lr_multiplier", "adagrad_eps", "adagrad_init"):
            if not math.isfinite(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be finite")
        return self


def build(model, attention, params: FastWeightPKMParams):
    del attention
    from klab.model.ultramem_v2 import UltraMemV2FFN
    from klab.ultramem_v2 import UltraMemV2Params, current_ultramem_shard

    ultramem_params = UltraMemV2Params(
        num_heads=params.num_heads,
        key_dim=params.key_dim,
        num_subkeys=params.num_subkeys,
        top_m=params.top_m,
        top_k=params.top_k,
        tucker_rank=params.tucker_rank,
        value_dim=params.value_dim,
        operator_mode="fast_weight",
        operator_rank=params.operator_rank,
        abstain_gate=True,
        shared_pool_group=params.shared_pool_group,
        sparse_lr_multiplier=params.sparse_lr_multiplier,
        adagrad_eps=params.adagrad_eps,
        adagrad_init=params.adagrad_init,
    )
    num_loops = (
        int(model.trunk_loop.num_loops)
        if getattr(model, "trunk_loop", None) is not None
        else 1
    )
    rank, world_size, shared_inputs = current_ultramem_shard()
    return UltraMemV2FFN(
        hidden_dim=model.hidden_dim,
        ffn_dim=model.ffn_dim,
        rms_norm_eps=model.rms_norm_eps,
        params=ultramem_params,
        rank=rank,
        world_size=world_size,
        shared_inputs=shared_inputs,
        num_loops=num_loops,
    )


COMPONENT = Component("ffn", "darkmatter_fast_pkm", build, params=FastWeightPKMParams)
