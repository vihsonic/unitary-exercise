"""Shared fixtures for the test suite."""

import pytest

from moderation.schemas import (
    Modality,
    ModerationRequest,
    PredictionType,
)


@pytest.fixture
def text_request() -> ModerationRequest:
    return ModerationRequest(
        text="Hello world",
        customer="test",
        modality=Modality.TEXT,
        prediction_type=PredictionType.POLICY,
    )


@pytest.fixture
def image_request() -> ModerationRequest:
    return ModerationRequest(
        url="https://example.com/image.jpg",
        customer="test",
        modality=Modality.IMAGE,
        prediction_type=PredictionType.POLICY,
    )


@pytest.fixture
def video_request() -> ModerationRequest:
    return ModerationRequest(
        url="https://example.com/video.mp4",
        customer="test",
        modality=Modality.VIDEO,
        prediction_type=PredictionType.POLICY,
    )
