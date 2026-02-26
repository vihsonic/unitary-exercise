"""Tests for the AI model wrappers and registry."""

import pytest

from moderation.pipeline.models import (
    ContentModel,
    HateSpeechModel,
    ModelRegistry,
    SexualModel,
    ViolenceModel,
    default_registry,
)


DUMMY_FEATURES = [1] * 16


# ---------------------------------------------------------------------------
# Individual models
# ---------------------------------------------------------------------------


class TestHateSpeechModel:
    def test_name(self):
        assert HateSpeechModel().name == "hate_speech"

    async def test_predict_returns_expected_keys(self):
        scores = await HateSpeechModel().predict(DUMMY_FEATURES)
        expected = {"toxicity", "severe_toxicity", "obscene", "insult", "identity_attack", "threat"}
        assert set(scores.keys()) == expected

    async def test_predict_values_are_floats_between_0_and_1(self):
        scores = await HateSpeechModel().predict(DUMMY_FEATURES)
        for v in scores.values():
            assert isinstance(v, float)
            assert 0.0 <= v <= 1.0


class TestViolenceModel:
    def test_name(self):
        assert ViolenceModel().name == "violence"

    async def test_predict_returns_expected_keys(self):
        scores = await ViolenceModel().predict(DUMMY_FEATURES)
        expected = {"violence", "firearm", "knife"}
        assert set(scores.keys()) == expected

    async def test_predict_values_are_floats_between_0_and_1(self):
        scores = await ViolenceModel().predict(DUMMY_FEATURES)
        for v in scores.values():
            assert isinstance(v, float)
            assert 0.0 <= v <= 1.0


class TestSexualModel:
    def test_name(self):
        assert SexualModel().name == "sexual"

    async def test_predict_returns_expected_keys(self):
        scores = await SexualModel().predict(DUMMY_FEATURES)
        expected = {"sexual_explicit", "adult_content", "adult_toys"}
        assert set(scores.keys()) == expected

    async def test_predict_values_are_floats_between_0_and_1(self):
        scores = await SexualModel().predict(DUMMY_FEATURES)
        for v in scores.values():
            assert isinstance(v, float)
            assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------


class TestModelRegistry:
    def test_register_and_list(self):
        registry = ModelRegistry()
        model = HateSpeechModel()
        registry.register(model)
        assert model in registry.models

    def test_unregister(self):
        registry = ModelRegistry()
        registry.register(HateSpeechModel())
        registry.unregister("hate_speech")
        assert len(registry.models) == 0

    def test_unregister_nonexistent_is_noop(self):
        registry = ModelRegistry()
        registry.unregister("does_not_exist")  # should not raise

    def test_register_replaces_duplicate_name(self):
        registry = ModelRegistry()
        m1 = HateSpeechModel()
        m2 = HateSpeechModel()
        registry.register(m1)
        registry.register(m2)
        assert len(registry.models) == 1
        assert registry.models[0] is m2

    async def test_run_all_returns_all_model_results(self):
        registry = ModelRegistry()
        registry.register(HateSpeechModel())
        registry.register(ViolenceModel())
        results = await registry.run_all(DUMMY_FEATURES)
        assert set(results.keys()) == {"hate_speech", "violence"}

    async def test_run_all_empty_registry(self):
        registry = ModelRegistry()
        results = await registry.run_all(DUMMY_FEATURES)
        assert results == {}


# ---------------------------------------------------------------------------
# default_registry
# ---------------------------------------------------------------------------


class TestDefaultRegistry:
    def test_contains_all_three_models(self):
        registry = default_registry()
        names = {m.name for m in registry.models}
        assert names == {"hate_speech", "violence", "sexual"}

    def test_all_are_content_models(self):
        registry = default_registry()
        for model in registry.models:
            assert isinstance(model, ContentModel)
