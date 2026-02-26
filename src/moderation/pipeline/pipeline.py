"""Moderation pipeline — orchestrator.

Ties together preprocessing, model inference, and aggregation into a single
entry point consumed by the API layer.
"""

import asyncio
from dataclasses import dataclass

from moderation.pipeline.aggregator import Thresholds, aggregate
from moderation.pipeline.models import ModelRegistry, default_registry
from moderation.pipeline.preprocessors import Preprocessor, get_preprocessor
from moderation.schemas import (
    CategoryScores,
    ModerationRequest,
    Modality,
    PolicyResult,
)


@dataclass(frozen=True)
class PipelineResult:
    """Output produced by the moderation pipeline."""

    scores: CategoryScores
    policy: PolicyResult


class Pipeline:
    """End-to-end content moderation pipeline.

    Parameters
    ----------
    registry:
        The ``ModelRegistry`` to use.  Falls back to the built-in default
        registry when *None*.
    thresholds:
        Risk-level thresholds passed to the aggregator.
    """

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        thresholds: Thresholds | None = None,
    ) -> None:
        self._registry = registry or default_registry()
        self._thresholds = thresholds or Thresholds()

    async def run(self, request: ModerationRequest) -> PipelineResult:
        """Execute the full moderation pipeline for *request*."""
        # 1. Select preprocessor
        preprocessor: Preprocessor = get_preprocessor(request.modality)

        # 2. Resolve raw content
        content = self._resolve_content(request)

        # 3. Preprocess
        feature_vectors: list[list[int]] = preprocessor.process(content)

        # 4. Run models on each feature vector concurrently
        all_results = await self._predict_all(feature_vectors)

        # 5. Aggregate into risk levels
        risk_levels = aggregate(all_results, self._thresholds)

        # 6. Build result
        return PipelineResult(
            scores=CategoryScores(**all_results),
            policy=PolicyResult(**risk_levels),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_content(request: ModerationRequest) -> str:
        """Return the raw content string (text body or URL)."""
        if request.modality == Modality.TEXT:
            # The validator in ModerationRequest guarantees text is set.
            return request.text  # type: ignore[return-value]
        # For image / video the preprocessor will fetch from the URL.
        return request.url  # type: ignore[return-value]

    async def _predict_all(
        self, feature_vectors: list[list[int]]
    ) -> dict[str, dict[str, float]]:
        """Run all models on every feature vector and average the results.

        For text / image there is a single vector, so the average is a
        no-op.  For video each frame produces its own scores which are
        then averaged per category.
        """
        per_vector_results: list[dict[str, dict[str, float]]] = await asyncio.gather(
            *(self._registry.run_all(fv) for fv in feature_vectors)
        )

        # Merge: average scores across all vectors for each model / category.
        return self._average_results(per_vector_results)

    @staticmethod
    def _average_results(
        results_list: list[dict[str, dict[str, float]]],
    ) -> dict[str, dict[str, float]]:
        """Average per-model category scores across multiple feature vectors."""
        if len(results_list) == 1:
            return results_list[0]

        merged: dict[str, dict[str, float]] = {}
        n = len(results_list)

        for results in results_list:
            for model_name, scores in results.items():
                if model_name not in merged:
                    merged[model_name] = {k: 0.0 for k in scores}
                for category, value in scores.items():
                    merged[model_name][category] += value

        for scores in merged.values():
            for category in scores:
                scores[category] /= n

        return merged
