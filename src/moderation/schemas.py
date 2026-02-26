"""Pydantic schemas for the content moderation API."""

from enum import StrEnum

from pydantic import BaseModel, model_validator


class Modality(StrEnum):
    """Supported content modalities."""

    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"


class PredictionType(StrEnum):
    """Supported prediction types."""

    POLICY = "policy"


class RiskLevel(StrEnum):
    """Risk classification levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class JobStatus(StrEnum):
    """Status of a moderation job."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class ModerationRequest(BaseModel):
    """Incoming moderation request.

    - For text modality: ``text`` is required.
    - For image / video modality: ``url`` is required.
    """

    text: str | None = None
    url: str | None = None
    customer: str
    modality: Modality
    prediction_type: PredictionType

    @model_validator(mode="after")
    def validate_content_field(self) -> "ModerationRequest":
        if self.modality == Modality.TEXT and not self.text:
            raise ValueError("'text' is required when modality is 'text'")
        if self.modality in (Modality.IMAGE, Modality.VIDEO) and not self.url:
            raise ValueError("'url' is required when modality is 'image' or 'video'")
        return self


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


class CategoryScores(BaseModel):
    """Raw per-model prediction scores."""

    hate_speech: dict[str, float]
    sexual: dict[str, float]
    violence: dict[str, float]


class PolicyResult(BaseModel):
    """Aggregated risk levels per category."""

    hate_speech: RiskLevel
    sexual: RiskLevel
    violence: RiskLevel


class ModerationResponse(BaseModel):
    """Response returned by the moderation endpoint."""

    job_id: str
    status: JobStatus
    customer: str
    modality: Modality
    prediction_type: PredictionType
    scores: CategoryScores | None = None
    policy: PolicyResult | None = None
    error: str | None = None
