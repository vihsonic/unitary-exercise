"""AI content models — Registry pattern.

Each harmful-content category (hate speech, violence, sexual) is represented by
a ``ContentModel`` subclass that wraps the underlying prediction function.

To add a new model:
  1. Create a subclass of ``ContentModel``.
  2. Register it via ``ModelRegistry.register()``, or add it to the default
     registry built by ``default_registry()``.
"""

import asyncio
from abc import ABC, abstractmethod

from moderation.helpers import predict_hate_speech, predict_sexual, predict_violence


class ContentModel(ABC):
    """Base class for AI content classification models."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier used as the key in aggregated results."""

    @abstractmethod
    async def predict(self, features: list[int]) -> dict[str, float]:
        """Run inference on a single feature vector and return category scores."""


# ---------------------------------------------------------------------------
# Concrete models
# ---------------------------------------------------------------------------


class HateSpeechModel(ContentModel):
    """Detects toxicity, insults, threats, etc."""

    @property
    def name(self) -> str:
        return "hate_speech"

    async def predict(self, features: list[int]) -> dict[str, float]:
        return await predict_hate_speech(features)


class ViolenceModel(ContentModel):
    """Detects violence, firearms, knives, etc."""

    @property
    def name(self) -> str:
        return "violence"

    async def predict(self, features: list[int]) -> dict[str, float]:
        return await predict_violence(features)


class SexualModel(ContentModel):
    """Detects sexually explicit content."""

    @property
    def name(self) -> str:
        return "sexual"

    async def predict(self, features: list[int]) -> dict[str, float]:
        return await predict_sexual(features)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ModelRegistry:
    """Holds the set of active ``ContentModel`` instances.

    Models are executed concurrently via ``run_all``.
    """

    def __init__(self) -> None:
        self._models: dict[str, ContentModel] = {}

    def register(self, model: ContentModel) -> None:
        """Add a model to the registry."""
        self._models[model.name] = model

    def unregister(self, name: str) -> None:
        """Remove a model by name (no-op if not present)."""
        self._models.pop(name, None)

    @property
    def models(self) -> list[ContentModel]:
        """Return a snapshot of all registered models."""
        return list(self._models.values())

    async def run_all(self, features: list[int]) -> dict[str, dict[str, float]]:
        """Run every registered model concurrently on *features*.

        Returns a mapping of ``{model_name: {category: score, ...}}``.
        """
        results = await asyncio.gather(
            *(model.predict(features) for model in self._models.values())
        )
        return {
            model.name: scores
            for model, scores in zip(self._models.values(), results)
        }


def default_registry() -> ModelRegistry:
    """Create a ``ModelRegistry`` pre-loaded with all built-in models."""
    registry = ModelRegistry()
    registry.register(HateSpeechModel())
    registry.register(ViolenceModel())
    registry.register(SexualModel())
    return registry
