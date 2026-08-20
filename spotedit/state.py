from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

import torch


@dataclass
class SpotEditRunState:
    source_shape: tuple[int, ...]
    run_id: UUID = field(default_factory=uuid4)
    model_call_count: int = 0
    accepted_callback_count: int = 0
    accepted_step_index: int | None = None
    previous_accepted_x0: torch.Tensor | None = None
    candidate_cache: Any = None
    accepted_cache: Any = None
    run_metadata: dict[str, Any] = field(default_factory=dict)
    cleared: bool = False

    def record_model_call(self) -> None:
        self.model_call_count += 1

    def record_accepted_step(self, step: int, x0: torch.Tensor) -> None:
        self.accepted_callback_count += 1
        self.accepted_step_index = int(step)
        self.previous_accepted_x0 = x0.detach().clone()

    def clear(self) -> None:
        self.previous_accepted_x0 = None
        self.candidate_cache = None
        self.accepted_cache = None
        self.run_metadata.clear()
        self.cleared = True
