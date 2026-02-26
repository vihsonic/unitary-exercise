"""Content preprocessors — Strategy pattern.

Each modality (text, image, video) has its own ``Preprocessor`` subclass that
knows how to turn raw content into the numerical feature vectors consumed by
the AI models.

To add a new modality:
  1. Create a subclass of ``Preprocessor``.
  2. Register it in ``_REGISTRY`` with the matching ``Modality`` key.
"""

from abc import ABC, abstractmethod

from moderation.helpers import (
    load_image,
    load_video,
    preprocess_image,
    preprocess_text,
    preprocess_video,
)
from moderation.schemas import Modality


class Preprocessor(ABC):
    """Base class for content preprocessors."""

    @abstractmethod
    def process(self, input_data: str) -> list[list[int]]:
        """Convert raw content into a list of feature vectors.

        Returns a ``list[list[int]]`` so that the interface is uniform
        across modalities.  Text and image return a single-element list;
        video returns one vector per frame.
        """


class TextPreprocessor(Preprocessor):
    """Convert raw text into feature vectors."""

    def process(self, input_data: str) -> list[list[int]]:
        features = preprocess_text(input_data)
        return [features]


class ImagePreprocessor(Preprocessor):
    """Fetch an image from *url* and convert to feature vectors."""

    def process(self, input_data: str) -> list[list[int]]:
        image_bytes = load_image(input_data)
        features = preprocess_image(image_bytes)
        return [features]


class VideoPreprocessor(Preprocessor):
    """Fetch a video from *url* and convert each frame to feature vectors."""

    def process(self, input_data: str) -> list[list[int]]:
        frames = load_video(input_data)
        return preprocess_video(frames)


# ---------------------------------------------------------------------------
# Registry & factory
# ---------------------------------------------------------------------------

_REGISTRY: dict[Modality, type[Preprocessor]] = {
    Modality.TEXT: TextPreprocessor,
    Modality.IMAGE: ImagePreprocessor,
    Modality.VIDEO: VideoPreprocessor,
}


def get_preprocessor(modality: Modality) -> Preprocessor:
    """Return the appropriate ``Preprocessor`` for the given modality.

    Raises ``ValueError`` if the modality is not registered.
    """
    cls = _REGISTRY.get(modality)
    if cls is None:
        raise ValueError(f"Unsupported modality: {modality!r}")
    return cls()
