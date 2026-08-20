from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class SpotEditConfig:
    threshold: float = 0.4
    initial_steps: int = 4
    reset_steps: tuple[int, ...] = (13, 22, 31)
    dilation_radius: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError(f"SpotEdit threshold must be finite and non-negative; observed {self.threshold}.")
        if self.initial_steps < 0:
            raise ValueError(f"SpotEdit initial_steps must be non-negative; observed {self.initial_steps}.")
        if self.dilation_radius < 0:
            raise ValueError(
                f"SpotEdit dilation_radius must be non-negative; observed {self.dilation_radius}."
            )
        if any(not isinstance(step, int) or step < 0 for step in self.reset_steps):
            raise ValueError(
                f"SpotEdit reset_steps must contain only non-negative integers; observed {self.reset_steps}."
            )


@dataclass(frozen=True)
class SpotEditSetup:
    config: SpotEditConfig
    vae: Any
    source_samples: torch.Tensor
    source_metadata: Mapping[str, Any]

    @classmethod
    def create(cls, config: SpotEditConfig, vae: Any, source: dict) -> "SpotEditSetup":
        if not isinstance(source, dict) or "samples" not in source:
            raise ValueError("SpotEdit first slice requires source LATENT to contain a 'samples' tensor.")
        samples = source["samples"]
        if not isinstance(samples, torch.Tensor):
            raise TypeError(
                "SpotEdit first slice requires source['samples'] to be a torch.Tensor; "
                f"observed {type(samples).__name__}."
            )
        if samples.ndim != 4:
            raise ValueError(
                "SpotEdit first slice requires source samples shaped [B,C,H,W]; "
                f"observed {tuple(samples.shape)}."
            )
        if samples.shape[0] != 1:
            raise ValueError(
                "SpotEdit first slice requires source batch exactly 1; "
                f"observed batch {samples.shape[0]}."
            )
        owned_samples = samples.detach().clone()
        metadata = MappingProxyType(
            {
                "shape": tuple(owned_samples.shape),
                "dtype": owned_samples.dtype,
                "device": owned_samples.device,
            }
        )
        return cls(config=config, vae=vae, source_samples=owned_samples, source_metadata=metadata)


def parse_reset_steps(value: str) -> tuple[int, ...]:
    if not isinstance(value, str):
        raise TypeError(
            "SpotEdit reset_steps must be a comma-separated string; "
            f"observed {type(value).__name__}."
        )
    if not value.strip():
        return ()
    steps = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            raise ValueError(f"SpotEdit reset_steps contains an empty entry: {value!r}.")
        try:
            step = int(item)
        except ValueError as exc:
            raise ValueError(f"SpotEdit reset_steps entry is not an integer: {item!r}.") from exc
        if step < 0:
            raise ValueError(f"SpotEdit reset_steps entries must be non-negative; observed {step}.")
        steps.append(step)
    return tuple(sorted(set(steps)))
