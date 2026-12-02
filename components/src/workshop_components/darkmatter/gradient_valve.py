"""GradientValve compartmentalization & offline surprise sidecar helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from klab.config.darkmatter import GradientRoutingConfig


def build_routing_sidecar(
    prepared_root: Path,
    *,
    ref_checkpoint: Path | None = None,
    ngram_weight: float = 0.5,
    batch_size: int = 4,
    seq_len: int | None = None,
    max_nats: float = 12.0,
) -> dict[str, Any]:
    from klab.data.routing_sidecar import build_routing_sidecar as _build

    return _build(
        prepared_root,
        ref_checkpoint=ref_checkpoint,
        ngram_weight=ngram_weight,
        batch_size=batch_size,
        seq_len=seq_len,
        max_nats=max_nats,
    )


def apply_valve(x, scale):
    from klab.model.darkmatter import apply_gradient_valve

    return apply_gradient_valve(x, scale)


__all__ = [
    "GradientRoutingConfig",
    "apply_valve",
    "build_routing_sidecar",
]
