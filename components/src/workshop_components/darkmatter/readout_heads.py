"""Narrow-trunk readout bottleneck bypass helpers (CPLM Pointer-Copy & Latent JEPA)."""

from __future__ import annotations

from klab.config.darkmatter import LatentJEPAHeadConfig, PointerCopyHeadConfig


def build_pointer_head(
    hidden_dim: int, vocab_size: int, cfg: PointerCopyHeadConfig, eps: float = 1e-6
):
    from klab.model.darkmatter import CPLMPointerHead

    return CPLMPointerHead(hidden_dim, vocab_size, cfg, rms_norm_eps=eps)


def build_jepa_head(hidden_dim: int, cfg: LatentJEPAHeadConfig, eps: float = 1e-6):
    from klab.model.darkmatter import LatentJEPAHead

    return LatentJEPAHead(hidden_dim, cfg, rms_norm_eps=eps)


__all__ = [
    "LatentJEPAHeadConfig",
    "PointerCopyHeadConfig",
    "build_jepa_head",
    "build_pointer_head",
]
