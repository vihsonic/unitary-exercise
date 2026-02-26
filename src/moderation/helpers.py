"""Mock helper functions simulating real preprocessing and ML model predictions.

These functions are stand-ins for actual implementations. In production they
would be replaced with real data loading, feature extraction, and model
inference calls.
"""

import random
from pathlib import Path


# ---------------------------------------------------------------------------
# Loading functions
# ---------------------------------------------------------------------------


def load_image(path: str | Path) -> list[bytes]:
    """Load an image file and return its bytes."""
    with open(path, "rb") as f:
        image_bytes = f.read()
    return [image_bytes]


def load_video(path: str | Path) -> list[bytes]:
    """Load a video file and return frames as a list of bytes."""
    img_bytes = load_image(path)
    return img_bytes * 10  # Simulate 10 frames


# ---------------------------------------------------------------------------
# Pre-processing functions
# ---------------------------------------------------------------------------


def preprocess_text(input_data: str) -> list[int]:
    """Convert text to numerical format."""
    return [random.randint(1, 100)] * 16


def preprocess_image(input_data: list[bytes]) -> list[int]:
    """Convert image bytes to numerical format."""
    return [random.randint(1, 100)] * 16


def preprocess_video(input_data: list[bytes]) -> list[list[int]]:
    """Convert video frames to numerical format."""
    return [[random.randint(1, 100)] * 16] * len(input_data)


# ---------------------------------------------------------------------------
# Prediction functions (async)
# ---------------------------------------------------------------------------


async def predict_hate_speech(input_data: list[int]) -> dict[str, float]:
    """Run hate speech model and return category scores."""
    return {
        "toxicity": random.random(),
        "severe_toxicity": random.random(),
        "obscene": random.random(),
        "insult": random.random(),
        "identity_attack": random.random(),
        "threat": random.random(),
    }


async def predict_sexual(input_data: list[int]) -> dict[str, float]:
    """Run sexual content model and return category scores."""
    return {
        "sexual_explicit": random.random(),
        "adult_content": random.random(),
        "adult_toys": random.random(),
    }


async def predict_violence(input_data: list[int]) -> dict[str, float]:
    """Run violence model and return category scores."""
    return {
        "violence": random.random(),
        "firearm": random.random(),
        "knife": random.random(),
    }
