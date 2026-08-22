from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4

import torch


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .flux2_native import Flux2KVCache, Flux2SparseKVDelta
    from .vae_lpips import Flux2VAEFeatures


@dataclass(frozen=True)
class SpotEditEvaluationRecord:
    step_index: int
    mode: str
    generated_tokens: int
    active_tokens: int
    reused_tokens: int
    candidate_cache_id: int


@dataclass
class SpotEditRunState:
    source_shape: tuple[int, ...]
    run_id: UUID = field(default_factory=uuid4)
    model_call_count: int = 0
    accepted_callback_count: int = 0
    accepted_step_index: int | None = None
    previous_accepted_x0: torch.Tensor | None = None
    candidate_cache: Flux2KVCache | Flux2SparseKVDelta | None = None
    accepted_cache: Flux2KVCache | None = None
    source_feature_cache_key: tuple[Any, ...] | None = None
    source_feature_cache: Flux2VAEFeatures | None = None
    current_model_input: torch.Tensor | None = None
    current_sigma: torch.Tensor | None = None
    evaluation_history: list[SpotEditEvaluationRecord] = field(default_factory=list)
    accepted_cache_generation: int = 0
    run_metadata: dict[str, Any] = field(default_factory=dict)
    cleared: bool = False

    def record_model_call(self) -> None:
        self.model_call_count += 1

    def record_accepted_step(self, step: int, x0: torch.Tensor) -> None:
        owned_x0 = x0.detach().clone()
        candidate = self.candidate_cache
        if candidate is not None:
            from .flux2_native import (
                Flux2SparseCommitFatal,
                Flux2SparseKVDelta,
                commit_sparse_kv_delta,
            )

            if isinstance(candidate, Flux2SparseKVDelta):
                if self.accepted_cache is None:
                    raise RuntimeError(
                        "SpotEdit cannot promote a sparse K/V delta without an accepted cache."
                    )
                try:
                    commit_sparse_kv_delta(
                        self.accepted_cache,
                        candidate,
                        self.accepted_cache_generation,
                    )
                except Flux2SparseCommitFatal:
                    self.clear()
                    raise
        self.accepted_callback_count += 1
        self.accepted_step_index = int(step)
        self.previous_accepted_x0 = owned_x0
        if candidate is not None:
            if not isinstance(candidate, Flux2SparseKVDelta):
                self.accepted_cache = candidate
            self.candidate_cache = None
            self.accepted_cache_generation += 1
        if self.evaluation_history:
            evaluation = self.evaluation_history[-1]
            if evaluation.step_index == int(step):
                logger.info(
                    "SpotEdit step %d: %s E=%d/%d reuse=%d",
                    evaluation.step_index,
                    evaluation.mode,
                    evaluation.active_tokens,
                    evaluation.generated_tokens,
                    evaluation.reused_tokens,
                )

    def begin_model_evaluation(self) -> None:
        self.candidate_cache = None

    def set_candidate_cache(self, cache: Flux2KVCache | Flux2SparseKVDelta) -> None:
        if self.cleared:
            raise RuntimeError("SpotEdit cannot retain a K/V cache on a cleared run state.")
        self.candidate_cache = cache

    def record_evaluation(
        self,
        step_index: int,
        mode: str,
        generated_tokens: int,
        active_tokens: int,
    ) -> None:
        if self.candidate_cache is None:
            raise RuntimeError("SpotEdit cannot record an evaluation without a complete candidate cache.")
        self.evaluation_history.append(
            SpotEditEvaluationRecord(
                step_index=step_index,
                mode=mode,
                generated_tokens=generated_tokens,
                active_tokens=active_tokens,
                reused_tokens=generated_tokens - active_tokens,
                candidate_cache_id=id(self.candidate_cache),
            )
        )

    def clear_source_feature_cache(self) -> None:
        self.source_feature_cache_key = None
        self.source_feature_cache = None

    def clear(self) -> None:
        self.previous_accepted_x0 = None
        self.candidate_cache = None
        self.accepted_cache = None
        self.current_model_input = None
        self.current_sigma = None
        self.evaluation_history.clear()
        self.clear_source_feature_cache()
        self.run_metadata.clear()
        self.cleared = True
