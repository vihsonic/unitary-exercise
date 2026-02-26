"""Tests for the preprocessing layer."""

from unittest.mock import patch

import pytest

from moderation.pipeline.preprocessors import (
    ImagePreprocessor,
    Preprocessor,
    TextPreprocessor,
    VideoPreprocessor,
    get_preprocessor,
)
from moderation.schemas import Modality


# ---------------------------------------------------------------------------
# Factory / registry
# ---------------------------------------------------------------------------


class TestGetPreprocessor:
    def test_returns_text_preprocessor(self):
        p = get_preprocessor(Modality.TEXT)
        assert isinstance(p, TextPreprocessor)

    def test_returns_image_preprocessor(self):
        p = get_preprocessor(Modality.IMAGE)
        assert isinstance(p, ImagePreprocessor)

    def test_returns_video_preprocessor(self):
        p = get_preprocessor(Modality.VIDEO)
        assert isinstance(p, VideoPreprocessor)

    def test_raises_for_unknown_modality(self):
        with pytest.raises(ValueError, match="Unsupported modality"):
            get_preprocessor("audio")  # type: ignore[arg-type]

    def test_all_preprocessors_are_subclasses(self):
        for modality in Modality:
            p = get_preprocessor(modality)
            assert isinstance(p, Preprocessor)


# ---------------------------------------------------------------------------
# TextPreprocessor
# ---------------------------------------------------------------------------


class TestTextPreprocessor:
    def test_returns_list_of_one_vector(self):
        result = TextPreprocessor().process("hello")
        assert isinstance(result, list)
        assert len(result) == 1

    def test_vector_has_expected_length(self):
        result = TextPreprocessor().process("hello")
        assert len(result[0]) == 16

    def test_vector_contains_integers(self):
        result = TextPreprocessor().process("hello")
        assert all(isinstance(v, int) for v in result[0])


# ---------------------------------------------------------------------------
# ImagePreprocessor
# ---------------------------------------------------------------------------


class TestImagePreprocessor:
    @patch("moderation.pipeline.preprocessors.load_image", return_value=[b"\x00"])
    @patch("moderation.pipeline.preprocessors.preprocess_image", return_value=[1] * 16)
    def test_returns_list_of_one_vector(self, mock_preprocess, mock_load):
        result = ImagePreprocessor().process("/fake/path.jpg")
        assert len(result) == 1
        assert result[0] == [1] * 16
        mock_load.assert_called_once_with("/fake/path.jpg")
        mock_preprocess.assert_called_once_with([b"\x00"])

    @patch("moderation.pipeline.preprocessors.load_image", return_value=[b"\x00"])
    @patch("moderation.pipeline.preprocessors.preprocess_image", return_value=[42] * 16)
    def test_vector_has_expected_length(self, mock_preprocess, mock_load):
        result = ImagePreprocessor().process("/fake/path.jpg")
        assert len(result[0]) == 16


# ---------------------------------------------------------------------------
# VideoPreprocessor
# ---------------------------------------------------------------------------


class TestVideoPreprocessor:
    @patch(
        "moderation.pipeline.preprocessors.load_video",
        return_value=[b"\x00"] * 10,
    )
    @patch(
        "moderation.pipeline.preprocessors.preprocess_video",
        return_value=[[1] * 16] * 10,
    )
    def test_returns_one_vector_per_frame(self, mock_preprocess, mock_load):
        result = VideoPreprocessor().process("/fake/video.mp4")
        assert len(result) == 10
        mock_load.assert_called_once_with("/fake/video.mp4")
        mock_preprocess.assert_called_once_with([b"\x00"] * 10)

    @patch(
        "moderation.pipeline.preprocessors.load_video",
        return_value=[b"\x00"] * 5,
    )
    @patch(
        "moderation.pipeline.preprocessors.preprocess_video",
        return_value=[[2] * 16] * 5,
    )
    def test_each_vector_has_expected_length(self, mock_preprocess, mock_load):
        result = VideoPreprocessor().process("/fake/video.mp4")
        for vec in result:
            assert len(vec) == 16
