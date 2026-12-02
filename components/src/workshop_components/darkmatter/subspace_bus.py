"""Subspace-partitioned residual bus & memory ablation context helpers."""

from __future__ import annotations

from klab.config.darkmatter import SubspaceBusConfig


def build_subspace_mixer(hidden_dim: int, cfg: SubspaceBusConfig, eps: float = 1e-6):
    from klab.model.darkmatter import SubspaceBusMixer

    return SubspaceBusMixer(hidden_dim, cfg, rms_norm_eps=eps)


def memory_ablation_context(
    model, *, zero_pkm: bool = False, zero_engram: bool = False
):
    from klab.model.darkmatter import darkmatter_memory_context

    return darkmatter_memory_context(model, zero_pkm=zero_pkm, zero_engram=zero_engram)


__all__ = [
    "SubspaceBusConfig",
    "build_subspace_mixer",
    "memory_ablation_context",
]
