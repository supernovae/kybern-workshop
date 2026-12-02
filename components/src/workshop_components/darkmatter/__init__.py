"""Modular DarkMatter hybrid components for Kybern Model Lab.

Torch is imported lazily inside ``build`` and runtime helpers so ``klab config
validate`` can inspect every Workshop declaration without loading PyTorch.
"""

from __future__ import annotations

from workshop_components.darkmatter.fast_weight_pkm import (
    COMPONENT as FAST_WEIGHT_PKM_COMPONENT,
)
from workshop_components.darkmatter.fast_weight_pkm import FastWeightPKMParams
from workshop_components.darkmatter.shared_kv_attention import (
    COMPONENT as SHARED_KV_ATTENTION_COMPONENT,
)
from workshop_components.darkmatter.shared_kv_attention import SharedKVAttentionParams

__all__ = [
    "FAST_WEIGHT_PKM_COMPONENT",
    "SHARED_KV_ATTENTION_COMPONENT",
    "FastWeightPKMParams",
    "SharedKVAttentionParams",
]
