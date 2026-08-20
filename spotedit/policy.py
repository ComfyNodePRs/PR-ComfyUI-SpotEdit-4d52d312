from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

import torch
import torch.nn.functional as F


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

    def requires_full_compute(self, step_index: int, has_previous_x0: bool) -> bool:
        if not isinstance(step_index, int) or step_index < 0:
            raise ValueError(
                "SpotEdit step_index must be a non-negative integer; "
                f"observed {step_index}."
            )
        return (
            not has_previous_x0
            or step_index < self.initial_steps
            or step_index in self.reset_steps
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


def dilate_edited_region(
    reuse_mask: torch.Tensor,
    height: int,
    width: int,
    radius: int,
) -> torch.Tensor:
    if reuse_mask.ndim != 1 or reuse_mask.numel() != height * width:
        raise ValueError(
            "SpotEdit reuse mask must have shape [H*W] for the explicit grid; "
            f"observed {tuple(reuse_mask.shape)} for ({height},{width})."
        )
    if reuse_mask.dtype != torch.bool:
        raise TypeError(
            f"SpotEdit reuse mask must be boolean; observed {reuse_mask.dtype}."
        )
    if radius < 0:
        raise ValueError(f"SpotEdit dilation radius must be non-negative; observed {radius}.")
    if radius == 0:
        return reuse_mask.clone()

    edited = (~reuse_mask).to(dtype=torch.float32).view(1, 1, height, width)
    dilated = F.max_pool2d(
        edited,
        kernel_size=2 * radius + 1,
        stride=1,
        padding=radius,
    )
    return (~dilated.bool()).reshape(-1)


def select_reuse_mask(
    score: torch.Tensor,
    height: int,
    width: int,
    threshold: float,
    dilation_radius: int,
    *,
    min_threshold: float = 1e-4,
    threshold_decay: float = 0.5,
) -> torch.Tensor:
    if not isinstance(score, torch.Tensor):
        raise TypeError(
            f"SpotEdit token score must be a torch.Tensor; observed {type(score).__name__}."
        )
    if not isinstance(height, int) or not isinstance(width, int) or height < 1 or width < 1:
        raise ValueError(
            "SpotEdit token selection requires positive integer (H,W); "
            f"observed ({height},{width})."
        )
    if score.ndim != 2 or score.shape[0] != 1 or score.shape[1] != height * width:
        raise ValueError(
            "SpotEdit token score must have shape [1,H*W] for the explicit grid; "
            f"observed {tuple(score.shape)} for ({height},{width})."
        )
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"SpotEdit threshold must be finite and non-negative; observed {threshold}.")
    if dilation_radius < 0:
        raise ValueError(
            f"SpotEdit dilation radius must be non-negative; observed {dilation_radius}."
        )
    if not math.isfinite(min_threshold) or min_threshold <= 0:
        raise ValueError(
            f"SpotEdit minimum threshold must be finite and positive; observed {min_threshold}."
        )
    if not math.isfinite(threshold_decay) or not 0 < threshold_decay < 1:
        raise ValueError(
            "SpotEdit threshold decay must be finite and between zero and one; "
            f"observed {threshold_decay}."
        )

    def mask_at(current_threshold: float) -> torch.Tensor:
        reuse = score.mean(dim=0) < current_threshold
        return dilate_edited_region(reuse, height, width, dilation_radius)

    reuse = mask_at(threshold)
    current_threshold = threshold
    while bool(reuse.all()) and current_threshold > min_threshold:
        current_threshold *= threshold_decay
        reuse = mask_at(current_threshold)
    if bool(reuse.all()):
        reuse = torch.zeros_like(reuse)
    return reuse
