"""Tests for the moderation pipeline orchestrator."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from moderation.pipeline.aggregator import Thresholds
from moderation.pipeline.models import ModelRegistry
from moderation.pipeline.pipeline import Pipeline, PipelineResult
from moderation.schemas import (
    CategoryScores,
    Modality,
    ModerationRequest,
    PolicyResult,
    PredictionType,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIXED_SCORES = {
    "hate_speech": {"toxicity": 0.1, "severe_toxicity": 0.1, "obscene": 0.1,
                    "insult": 0.1, "identity_attack": 0.1, "threat": 0.1},
    "violence": {"violence": 0.5, "firearm": 0.5, "knife": 0.5},
    "sexual": {"sexual_explicit": 0.8, "adult_content": 0.9, "adult_toys": 0.7},
}


def _make_registry(scores: dict[str, dict[str, float]]) -> ModelRegistry:
    """Build a registry with mocked models returning deterministic scores."""
    registry = ModelRegistry()
    for name, model_scores in scores.items():
        model = MagicMock()
        model.name = name
        model.predict = AsyncMock(return_value=model_scores)
        registry.register(model)
    return registry


# ---------------------------------------------------------------------------
# Pipeline.run — text modality
# ---------------------------------------------------------------------------


class TestPipelineText:
    @pytest.fixture
    def pipeline(self) -> Pipeline:
        return Pipeline(registry=_make_registry(FIXED_SCORES))

    async def test_returns_pipeline_result(self, pipeline, text_request):
        result = await pipeline.run(text_request)
        assert isinstance(result, PipelineResult)

    async def test_scores_populated(self, pipeline, text_request):
        result = await pipeline.run(text_request)
        assert isinstance(result.scores, CategoryScores)
        assert set(result.scores.hate_speech.keys()) == {
            "toxicity", "severe_toxicity", "obscene", "insult", "identity_attack", "threat"
        }

    async def test_policy_populated(self, pipeline, text_request):
        result = await pipeline.run(text_request)
        assert isinstance(result.policy, PolicyResult)
        # avg 0.1 -> low, avg 0.5 -> medium, avg 0.8 -> high
        assert result.policy.hate_speech == RiskLevel.LOW
        assert result.policy.violence == RiskLevel.MEDIUM
        assert result.policy.sexual == RiskLevel.HIGH


# ---------------------------------------------------------------------------
# Pipeline.run — image modality (mocked loader)
# ---------------------------------------------------------------------------


class TestPipelineImage:
    @patch("moderation.pipeline.preprocessors.load_image", return_value=[b"\x00"])
    @patch("moderation.pipeline.preprocessors.preprocess_image", return_value=[1] * 16)
    async def test_image_pipeline(self, mock_preprocess, mock_load, image_request):
        pipeline = Pipeline(registry=_make_registry(FIXED_SCORES))
        result = await pipeline.run(image_request)
        assert isinstance(result, PipelineResult)
        mock_load.assert_called_once()


# ---------------------------------------------------------------------------
# Pipeline.run — video modality (multi-frame averaging)
# ---------------------------------------------------------------------------


class TestPipelineVideo:
    @patch(
        "moderation.pipeline.preprocessors.load_video",
        return_value=[b"\x00"] * 3,
    )
    @patch(
        "moderation.pipeline.preprocessors.preprocess_video",
        return_value=[[1] * 16] * 3,
    )
    async def test_video_pipeline_averages_frames(
        self, mock_preprocess, mock_load, video_request
    ):
        pipeline = Pipeline(registry=_make_registry(FIXED_SCORES))
        result = await pipeline.run(video_request)
        assert isinstance(result, PipelineResult)
        # With 3 identical frames, averaged scores should equal the originals
        assert result.scores.hate_speech == pytest.approx(FIXED_SCORES["hate_speech"])


# ---------------------------------------------------------------------------
# Pipeline._average_results
# ---------------------------------------------------------------------------


class TestAverageResults:
    def test_single_result_returned_as_is(self):
        single = [{"model": {"a": 0.5}}]
        assert Pipeline._average_results(single) == {"model": {"a": 0.5}}

    def test_two_results_averaged(self):
        results = [
            {"model": {"a": 0.2, "b": 0.4}},
            {"model": {"a": 0.4, "b": 0.6}},
        ]
        averaged = Pipeline._average_results(results)
        assert averaged["model"]["a"] == pytest.approx(0.3)
        assert averaged["model"]["b"] == pytest.approx(0.5)

    def test_multiple_models_averaged(self):
        results = [
            {"m1": {"x": 0.0}, "m2": {"y": 1.0}},
            {"m1": {"x": 1.0}, "m2": {"y": 0.0}},
        ]
        averaged = Pipeline._average_results(results)
        assert averaged["m1"]["x"] == pytest.approx(0.5)
        assert averaged["m2"]["y"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Pipeline._resolve_content
# ---------------------------------------------------------------------------


class TestResolveContent:
    def test_text_returns_text_field(self, text_request):
        assert Pipeline._resolve_content(text_request) == "Hello world"

    def test_image_returns_url_field(self, image_request):
        assert Pipeline._resolve_content(image_request) == "https://example.com/image.jpg"

    def test_video_returns_url_field(self, video_request):
        assert Pipeline._resolve_content(video_request) == "https://example.com/video.mp4"


# ---------------------------------------------------------------------------
# Custom thresholds
# ---------------------------------------------------------------------------


class TestPipelineCustomThresholds:
    async def test_custom_thresholds_affect_policy(self, text_request):
        # With very high thresholds, everything should be "low"
        custom = Thresholds(low=0.95, high=0.99)
        pipeline = Pipeline(
            registry=_make_registry(FIXED_SCORES),
            thresholds=custom,
        )
        result = await pipeline.run(text_request)
        assert result.policy.hate_speech == RiskLevel.LOW
        assert result.policy.violence == RiskLevel.LOW
        assert result.policy.sexual == RiskLevel.LOW
